//! A64 multicolor encoder (`libavcodec/a64multienc.c`, FFmpeg release/9.1).
//!
//! Literal port of the C64 multicolor charset encoders `a64multi` and
//! `a64multi5`, together with the two support libraries they use:
//!
//! * `libavutil/lfg.c` + `lfg.h`: the lagged-Fibonacci PRNG seeded with 1.
//!   `av_lfg_init()` derives its state from MD5; `rustmpeg_util::hashes::AvMd5`
//!   is the same standard MD5 FFmpeg uses, so the state is bit-identical.
//! * `libavcodec/elbg.c` + `elbg.h`: the codebook generator that turns the
//!   per-frame "meta charset" (32000 luma samples per frame) into 256
//!   character bitmaps of 32 samples each, plus the per-block character map.
//!
//! # Facts checked against release/9.1 (they contradict parts of the task
//! brief, which describes *other* a64 code)
//!
//! * **Input format is `AV_PIX_FMT_GRAY8`, not `pal8`.** `a64multienc.c` ends
//!   with `CODEC_PIXFMTS(AV_PIX_FMT_GRAY8)`; `ffmpeg -h encoder=a64multi`
//!   prints "Supported pixel formats: gray". When the ffmpeg CLI is given
//!   `-pix_fmt pal8` it negotiates against that list and converts the source
//!   *directly to gray*, so pal8 frames never reach the encoder. Fixtures in
//!   `tests/a64multi_enc/` record the gray8 frame the encoder actually got.
//! * **No load-address header in the packet.** Unlike C64-style encoders that
//!   prepend a 2-byte load address plus a small header, `a64multienc.c`
//!   (the only a64 codec in the 9.1 tree) emits the charset and the screen /
//!   colram maps only. The multicolor "header" is the 32-byte
//!   `AVCodecContext.extradata` set up by `a64multi_encode_init()` and patched
//!   on every emitted packet; it is not part of the packet. See
//!   [`A64MultiEncoder::extradata`].
//! * **No interlace or border-color options.** In 9.1 `INTERLACED` and
//!   `CROP_SCREENS` are compile-time `#define`s (both 1) and the encoder has no
//!   AVOptions at all. `-global_quality` (CLI `-q:v N`) is the only knob: it
//!   sets the charset lifetime to `N` frames (`4` when unset).
//! * The encoder is *delayed*: a frame that arrives while a batch of
//!   `mc_lifetime` frames is already buffered triggers emission of that batch
//!   and is itself dropped. This is upstream behaviour and is ported as-is.
//!
//! # Porting limits
//!
//! * `AVERROR(ENOMEM)` return paths cannot be represented: Rust's allocator
//!   aborts instead of returning an error. ELBG's `AVERROR(ERANGE)` check is
//!   ported literally.
//! * `AVFrame.linesize[0]` must be non-negative (ffmpeg's software frames
//!   always are); a flipped/bottom-up frame is not modelled.
//! * `AVPacket.time_base` does not exist in C; this port copies the input
//!   frame's time base, and `AV_PKT_FLAG_KEY` mirrors the generic encode layer
//!   (see the codec descriptor's `AV_CODEC_PROP_INTRA_ONLY`).

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_A64_MULTI, AV_CODEC_ID_A64_MULTI5};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_NONE};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVFrame, AVPacket, AVRational, pkt_flag};

/// `DITHERSTEPS` in `a64multienc.c`.
const DITHERSTEPS: i32 = 8;
/// `CHARSET_CHARS` in `a64multienc.c`.
const CHARSET_CHARS: usize = 256;
/// `INTERLACED` in `a64multienc.c` (a `#define`, not an option).
const INTERLACED: bool = true;
/// `C64XRES` / `C64YRES`.
const C64XRES: i32 = 320;
const C64YRES: i32 = 200;
/// `FF_QP2LAMBDA`.
const FF_QP2LAMBDA: i32 = 118;
/// `AVERROR(EINVAL)` = -22, returned by the generic open/frame checks.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ERANGE)` = -34, returned by ELBG when the temp buffer is too big.
const AVERROR_ERANGE: i32 = -34;

/// `mc_colors[5]` from `a64multienc.c` (gray gradient).
const MC_COLORS: [u8; 5] = [0x0, 0xb, 0xc, 0xf, 0x1];

/// `a64_palette[16][3]` from `a64colors.h` (C64 palette in RGB).
const A64_PALETTE: [[u8; 3]; 16] = [
    [0x00, 0x00, 0x00],
    [0xff, 0xff, 0xff],
    [0x68, 0x37, 0x2b],
    [0x70, 0xa4, 0xb2],
    [0x6f, 0x3d, 0x86],
    [0x58, 0x8d, 0x43],
    [0x35, 0x28, 0x79],
    [0xb8, 0xc7, 0x6f],
    [0x6f, 0x4f, 0x25],
    [0x43, 0x39, 0x00],
    [0x9a, 0x67, 0x59],
    [0x44, 0x44, 0x44],
    [0x6c, 0x6c, 0x6c],
    [0x9a, 0xd2, 0x84],
    [0x6c, 0x5e, 0xb5],
    [0x95, 0x95, 0x95],
];

/// `multi_dither_patterns[9][4][4]` from `a64tables.h`.
const MULTI_DITHER_PATTERNS: [[[u8; 4]; 4]; 9] = [
    [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    [[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 1, 0, 1]],
    [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]],
    [[1, 1, 1, 0], [0, 1, 0, 1], [1, 0, 1, 1], [0, 1, 0, 1]],
    [[0, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 0]],
    [[0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 1]],
    [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
];

/// `interlaced_dither_patterns[9][8][4]` from `a64tables.h`.
const INTERLACED_DITHER_PATTERNS: [[[u8; 4]; 8]; 9] = [
    [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ],
    [
        [1, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ],
    [
        [1, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 1, 0, 1],
    ],
    [
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 1, 0, 1],
        [0, 0, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 1, 0, 1],
        [0, 0, 0, 0],
    ],
    [
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ],
    [
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 1, 1, 1],
        [1, 0, 1, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 1, 1, 1],
        [1, 0, 1, 0],
    ],
    [
        [1, 0, 1, 0],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 0, 1],
    ],
    [
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 0, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 0, 1],
    ],
    [
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
    ],
];

// ---------------------------------------------------------------------------
// libavutil/lfg.c / lfg.h
// ---------------------------------------------------------------------------

/// `AVLFG` (lfg.h): 64-word state plus write index.
#[derive(Debug, Clone)]
struct AvLfg {
    state: [u32; 64],
    index: i32,
}

impl AvLfg {
    /// `av_lfg_init(c, seed)`: state derived from MD5.
    fn init(seed: u32) -> Self {
        let mut lfg = Self {
            state: [0; 64],
            index: 0,
        };
        let mut tmp = [0u8; 16];
        let mut i = 8usize;
        while i < 64 {
            // AV_WL32(tmp, seed); tmp[4] = i; (the rest of tmp keeps the
            // previous digest bytes - the C call is in-place).
            tmp[..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let digest = AvMd5::digest(&tmp);
            tmp.copy_from_slice(&digest);
            for k in 0..4 {
                let o = 4 * k;
                lfg.state[i + k] = u32::from_le_bytes([tmp[o], tmp[o + 1], tmp[o + 2], tmp[o + 3]]);
            }
            i += 4;
        }
        lfg.index = 0;
        lfg
    }

    /// `av_lfg_get()`: additive lagged Fibonacci over the 64-word ring.
    fn get(&mut self) -> u32 {
        let i = self.index;
        let a = self.state[(i.wrapping_sub(24) & 63) as usize]
            .wrapping_add(self.state[(i.wrapping_sub(55) & 63) as usize]);
        self.state[(i & 63) as usize] = a;
        self.index = i.wrapping_add(1);
        a
    }
}

// ---------------------------------------------------------------------------
// libavcodec/elbg.c (codebook generator)
// ---------------------------------------------------------------------------

/// `DELTA_ERR_MAX`.
const DELTA_ERR_MAX: f64 = 0.1;
/// `BIG_PRIME`.
const BIG_PRIME: i64 = 433_494_437;

/// `distance_limited(a, b, dim, limit)`: squared distance, saturating at
/// `limit` as soon as it cannot stay strictly below it.
fn distance_limited(a: &[i32], b: &[i32], dim: usize, limit: i32) -> i32 {
    let mut dist: i32 = 0;
    for i in 0..dim {
        // C: int64_t distance = a[i] - b[i]; distance *= distance;
        let d = i64::from(a[i].wrapping_sub(b[i]));
        let distance = d * d;
        if i64::from(dist) >= i64::from(limit) - distance {
            return limit;
        }
        dist += distance as i32;
    }
    dist
}

/// `ROUNDED_DIV(a, b)` from `libavutil/common.h` (b > 0).
fn rounded_div(a: i32, b: i32) -> i32 {
    if a >= 0 {
        a.wrapping_add(b >> 1) / b
    } else {
        a.wrapping_sub(b >> 1) / b
    }
}

/// `vect_division` when `res == vect` (the C callers pass the same pointer):
/// only `div > 1` changes anything.
fn vect_division_inplace(v: &mut [i32], div: i32, dim: usize) {
    if div > 1 {
        for x in v.iter_mut().take(dim) {
            *x = rounded_div(*x, div);
        }
    }
}

/// `vect_division(res, vect, div, dim)` when `res != vect`.
fn vect_division(dst: &mut [i32], src: &[i32], div: i32, dim: usize) {
    if div > 1 {
        for i in 0..dim {
            dst[i] = rounded_div(src[i], div);
        }
    } else {
        dst[..dim].copy_from_slice(&src[..dim]);
    }
}

/// Working buffers of `ELBGContext`. The C context keeps them allocated
/// between calls; every call re-initialises them before use, so local
/// buffers are behaviourally identical (only memory reuse differs).
struct ElbgWork {
    dim: usize,
    num_cb: usize,
    error: i64,
    utility: Vec<i32>,
    utility_inc: Vec<i32>,
    size_part: Vec<i32>,
    /// Head of each codebook entry's linked list of points (`cell *cells[]`).
    cell_head: Vec<i32>,
    /// `next` link of point `i`'s cell. `cell_buffer` entries are handed out
    /// one per point in increasing point order, so the cell id of a point is
    /// the point index itself.
    cell_next: Vec<i32>,
}

impl ElbgWork {
    fn new(dim: usize, num_cb: usize, numpoints: usize) -> Self {
        Self {
            dim,
            num_cb,
            error: 0,
            utility: vec![0; num_cb],
            utility_inc: vec![0; num_cb],
            size_part: vec![0; num_cb],
            cell_head: vec![-1; num_cb],
            cell_next: vec![-1; numpoints],
        }
    }

    /// `eval_error_cell`.
    fn eval_error_cell(&self, points: &[i32], centroid: &[i32], cell_idx: usize) -> i32 {
        let dim = self.dim;
        let mut error: i32 = 0;
        let mut c = self.cell_head[cell_idx];
        while c >= 0 {
            let p = c as usize;
            let distance =
                distance_limited(centroid, &points[p * dim..(p + 1) * dim], dim, i32::MAX);
            if error >= i32::MAX - distance {
                return i32::MAX;
            }
            error += distance;
            c = self.cell_next[p];
        }
        error
    }

    /// `get_closest_codebook`.
    fn get_closest_codebook(&self, codebook: &[i32], index: usize) -> usize {
        let dim = self.dim;
        let mut pick = 0usize;
        let mut diff_min = i32::MAX;
        for i in 0..self.num_cb {
            if i != index {
                let diff = distance_limited(
                    &codebook[i * dim..(i + 1) * dim],
                    &codebook[index * dim..(index + 1) * dim],
                    dim,
                    diff_min,
                );
                if diff < diff_min {
                    pick = i;
                    diff_min = diff;
                }
            }
        }
        pick
    }

    /// `get_high_utility_cell`.
    fn get_high_utility_cell(&mut self, rand_state: &mut AvLfg) -> usize {
        let mut i = 0usize;
        let last = self.utility_inc[self.num_cb - 1];
        let r: u64 = if last < i32::MAX {
            // C: av_lfg_get() % (unsigned int)utility_inc + 1
            u64::from(rand_state.get()) % u64::from(last as u32) + 1
        } else {
            // C: r = av_lfg_get(); r = (av_lfg_get() + (r<<32)) %
            //     utility_inc + 1
            let r0 = rand_state.get();
            (u64::from(rand_state.get()) + (u64::from(r0) << 32)) % u64::from(last as u32) + 1
        };
        while u64::from(self.utility_inc[i] as u32) < r {
            i += 1;
        }
        debug_assert!(self.cell_head[i] >= 0);
        i
    }

    /// `simple_lbg`: split one cell into two centroids with the 2-means
    /// algorithm. `centroid` is the 2*dim pair (C: `newcentroid[0..2]`).
    fn simple_lbg(
        &mut self,
        points: &[i32],
        centroid: &mut [i32],
        newutility: &mut [i32],
        cell_idx: usize,
    ) -> i32 {
        let dim = self.dim;
        let mut numpoints = [0i32; 2];
        let mut nc0 = vec![0i32; dim];
        let mut nc1 = vec![0i32; dim];
        newutility[0] = 0;
        newutility[1] = 0;

        let mut temp = self.cell_head[cell_idx];
        while temp >= 0 {
            let p = temp as usize;
            let off = p * dim;
            let idx = usize::from(
                distance_limited(&centroid[0..dim], &points[off..off + dim], dim, i32::MAX)
                    >= distance_limited(
                        &centroid[dim..2 * dim],
                        &points[off..off + dim],
                        dim,
                        i32::MAX,
                    ),
            );
            numpoints[idx] += 1;
            let nc: &mut [i32] = if idx == 0 { &mut nc0 } else { &mut nc1 };
            for j in 0..dim {
                nc[j] += points[off + j];
            }
            temp = self.cell_next[p];
        }

        vect_division(&mut centroid[0..dim], &nc0, numpoints[0], dim);
        vect_division(&mut centroid[dim..2 * dim], &nc1, numpoints[1], dim);

        let mut temp = self.cell_head[cell_idx];
        while temp >= 0 {
            let p = temp as usize;
            let off = p * dim;
            let dist = [
                distance_limited(&centroid[0..dim], &points[off..off + dim], dim, i32::MAX),
                distance_limited(
                    &centroid[dim..2 * dim],
                    &points[off..off + dim],
                    dim,
                    i32::MAX,
                ),
            ];
            let idx = usize::from(dist[0] > dist[1]);
            if newutility[idx] >= i32::MAX - dist[idx] {
                newutility[idx] = i32::MAX;
            } else {
                newutility[idx] += dist[idx];
            }
            temp = self.cell_next[p];
        }

        if newutility[0] >= i32::MAX - newutility[1] {
            i32::MAX
        } else {
            newutility[0] + newutility[1]
        }
    }

    /// `get_new_centroids`: min/1/3 and min/2/3 points of a cell's bounding
    /// box.
    fn get_new_centroids(&self, points: &[i32], huc: usize, ni: &mut [i32], np: &mut [i32]) {
        let dim = self.dim;
        let mut min = vec![i32::MAX; dim];
        let mut max = vec![0i32; dim];
        let mut temp = self.cell_head[huc];
        while temp >= 0 {
            let p = temp as usize;
            for i in 0..dim {
                let v = points[p * dim + i];
                min[i] = min[i].min(v);
                max[i] = max[i].max(v);
            }
            temp = self.cell_next[p];
        }
        for i in 0..dim {
            ni[i] = min[i] + (max[i] - min[i]) / 3;
            np[i] = min[i] + (2 * (max[i] - min[i])) / 3;
        }
    }

    /// `shift_codebook`: merge the low-utility cell into its closest cell and
    /// split the high-utility cell between the low cell and itself.
    fn shift_codebook(&mut self, points: &[i32], indexes: &[usize; 3], newcentroid: &[i32]) {
        let dim = self.dim;
        // Append cells[indexes[0]] to the end of cells[indexes[2]].
        if self.cell_head[indexes[2]] < 0 {
            self.cell_head[indexes[2]] = self.cell_head[indexes[0]];
        } else {
            let mut tail = self.cell_head[indexes[2]];
            while self.cell_next[tail as usize] >= 0 {
                tail = self.cell_next[tail as usize];
            }
            self.cell_next[tail as usize] = self.cell_head[indexes[0]];
        }
        self.cell_head[indexes[0]] = -1;

        let mut tempdata = self.cell_head[indexes[1]];
        self.cell_head[indexes[1]] = -1;
        while tempdata >= 0 {
            let p = tempdata as usize;
            let tempcell2 = self.cell_next[p];
            let idx = usize::from(
                distance_limited(
                    &points[p * dim..(p + 1) * dim],
                    &newcentroid[0..dim],
                    dim,
                    i32::MAX,
                ) > distance_limited(
                    &points[p * dim..(p + 1) * dim],
                    &newcentroid[dim..2 * dim],
                    dim,
                    i32::MAX,
                ),
            );
            self.cell_next[p] = self.cell_head[indexes[idx]];
            self.cell_head[indexes[idx]] = tempdata;
            tempdata = tempcell2;
        }
    }

    /// `evaluate_utility_inc`.
    fn evaluate_utility_inc(&mut self) {
        let mut inc: i64 = 0;
        for i in 0..self.num_cb {
            if (self.num_cb as i64) * i64::from(self.utility[i]) > self.error {
                inc += i64::from(self.utility[i]);
            }
            self.utility_inc[i] = inc.min(i64::from(i32::MAX)) as i32;
        }
    }

    /// `update_utility_and_n_cb`.
    fn update_utility_and_n_cb(&mut self, nearest: &mut [i32], idx: usize, newutility: i32) {
        self.utility[idx] = newutility;
        let mut c = self.cell_head[idx];
        while c >= 0 {
            let p = c as usize;
            nearest[p] = idx as i32;
            c = self.cell_next[p];
        }
    }

    /// `try_shift_candidate`.
    fn try_shift_candidate(&mut self, points: &[i32], idx: &[usize; 3], nearest: &mut [i32]) {
        let dim = self.dim;
        let mut olderror: i64 = 0;
        for &i in idx {
            olderror += i64::from(self.utility[i]);
        }
        let mut nc = vec![0i32; 3 * dim];
        let mut cont = 0i32;
        for k in 0..2 {
            let mut temp = self.cell_head[idx[2 * k]];
            while temp >= 0 {
                let p = temp as usize;
                cont += 1;
                for j in 0..dim {
                    nc[2 * dim + j] += points[p * dim + j];
                }
                temp = self.cell_next[p];
            }
        }
        vect_division_inplace(&mut nc[2 * dim..3 * dim], cont, dim);
        {
            let (ni, rest) = nc.split_at_mut(dim);
            let (np, _) = rest.split_at_mut(dim);
            self.get_new_centroids(points, idx[1], ni, np);
        }

        let mut newutility = [0i32; 3];
        newutility[2] = self.eval_error_cell(points, &nc[2 * dim..], idx[0]);
        let tmp = self.eval_error_cell(points, &nc[2 * dim..], idx[2]);
        newutility[2] = if tmp >= i32::MAX - newutility[2] {
            i32::MAX
        } else {
            newutility[2] + tmp
        };
        let mut newerror = i64::from(newutility[2]);

        let tmp = self.simple_lbg(points, &mut nc[..2 * dim], &mut newutility[..2], idx[1]);
        if i64::from(tmp) >= i64::from(i32::MAX) - newerror {
            newerror = i64::from(i32::MAX);
        } else {
            newerror += i64::from(tmp);
        }

        if olderror > newerror {
            self.shift_codebook(points, idx, &nc[..2 * dim]);
            self.error += newerror - olderror;
            for j in 0..3 {
                self.update_utility_and_n_cb(nearest, idx[j], newutility[j]);
            }
            self.evaluate_utility_inc();
        }
    }

    /// `do_shiftings`.
    fn do_shiftings(
        &mut self,
        points: &[i32],
        codebook: &[i32],
        nearest: &mut [i32],
        rand_state: &mut AvLfg,
    ) {
        self.evaluate_utility_inc();
        for idx0 in 0..self.num_cb {
            if (self.num_cb as i64) * i64::from(self.utility[idx0]) < self.error {
                if self.utility_inc[self.num_cb - 1] == 0 {
                    return;
                }
                let idx1 = self.get_high_utility_cell(rand_state);
                let idx2 = self.get_closest_codebook(codebook, idx0);
                if idx1 != idx0 && idx1 != idx2 {
                    self.try_shift_candidate(points, &[idx0, idx1, idx2], nearest);
                }
            }
        }
    }

    /// `do_elbg`: the main LBG/ELBG loop.
    fn do_elbg(
        &mut self,
        points: &[i32],
        numpoints: usize,
        codebook: &mut [i32],
        max_steps: i32,
        nearest: &mut [i32],
        rand_state: &mut AvLfg,
    ) {
        let dim = self.dim;
        let num_cb = self.num_cb;
        let mut steps = 0i32;
        let mut best_idx = 0usize;
        self.error = i64::MAX;
        loop {
            let last_error = self.error;
            steps += 1;
            self.utility.fill(0);
            self.cell_head.fill(-1);
            self.error = 0;
            for i in 0..numpoints {
                let po = i * dim;
                let mut best_dist = distance_limited(
                    &points[po..po + dim],
                    &codebook[best_idx * dim..(best_idx + 1) * dim],
                    dim,
                    i32::MAX,
                );
                for k in 0..num_cb {
                    let dist = distance_limited(
                        &points[po..po + dim],
                        &codebook[k * dim..(k + 1) * dim],
                        dim,
                        best_dist,
                    );
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = k;
                    }
                }
                nearest[i] = best_idx as i32;
                self.error += i64::from(best_dist);
                let u = self.utility[best_idx];
                self.utility[best_idx] = if u >= i32::MAX - best_dist {
                    i32::MAX
                } else {
                    u + best_dist
                };
                self.cell_next[i] = self.cell_head[best_idx];
                self.cell_head[best_idx] = i as i32;
            }

            self.do_shiftings(points, codebook, nearest, rand_state);

            self.size_part.fill(0);
            codebook.fill(0);
            for i in 0..numpoints {
                let n = nearest[i] as usize;
                self.size_part[n] += 1;
                let po = i * dim;
                for j in 0..dim {
                    codebook[n * dim + j] += points[po + j];
                }
            }
            for i in 0..num_cb {
                vect_division_inplace(
                    &mut codebook[i * dim..(i + 1) * dim],
                    self.size_part[i],
                    dim,
                );
            }

            // C: } while(((last_error - elbg->error) > DELTA_ERR_MAX*elbg->error) &&
            //           (steps < max_steps));
            if !(((last_error - self.error) as f64) > DELTA_ERR_MAX * (self.error as f64)
                && steps < max_steps)
            {
                break;
            }
        }
    }

    /// `init_elbg`: seed the codebook from the points, recursing on a
    /// subsample when there are more than `24 * num_cb` points.
    fn init_elbg(
        &mut self,
        points: &[i32],
        temp_points: &mut [i32],
        numpoints: usize,
        codebook: &mut [i32],
        max_steps: i32,
        nearest: &mut [i32],
        rand_state: &mut AvLfg,
    ) {
        let dim = self.dim;
        if numpoints > 24 * self.num_cb {
            let m = numpoints / 8;
            for i in 0..m {
                let k = ((i as i64 * BIG_PRIME) % numpoints as i64) as usize;
                temp_points[i * dim..(i + 1) * dim]
                    .copy_from_slice(&points[k * dim..(k + 1) * dim]);
            }
            let (head, tail) = temp_points.split_at_mut(m * dim);
            self.init_elbg(head, tail, m, codebook, 2 * max_steps, nearest, rand_state);
            self.do_elbg(head, m, codebook, 2 * max_steps, nearest, rand_state);
        } else {
            for i in 0..self.num_cb {
                let k = ((i as i64 * BIG_PRIME) % numpoints as i64) as usize;
                codebook[i * dim..(i + 1) * dim].copy_from_slice(&points[k * dim..(k + 1) * dim]);
            }
        }
    }
}

/// `avpriv_elbg_do`: codebook generation entry point. Returns
/// `AVERROR(ERANGE)` exactly where the C buffer-size check fails; allocation
/// failure (`AVERROR(ENOMEM)`) cannot be reported by Rust's allocator.
#[allow(clippy::too_many_arguments)]
fn elbg_do(
    points: &[i32],
    dim: usize,
    numpoints: usize,
    codebook: &mut [i32],
    num_cb: usize,
    max_steps: i32,
    closest_cb: &mut [i32],
    rand_state: &mut AvLfg,
) -> Result<(), i32> {
    let mut work = ElbgWork::new(dim, num_cb, numpoints);
    let mut temp_points = if numpoints > 24 * num_cb {
        // ALLOCATE_IF_NECESSARY(temp_points, prod) with
        // prod = dim * (uint64_t)(numpoints / 7).
        let prod = dim as u64 * (numpoints as u64 / 7);
        if prod > i32::MAX as u64 {
            return Err(AVERROR_ERANGE);
        }
        vec![0i32; prod as usize]
    } else {
        Vec::new()
    };
    work.init_elbg(
        points,
        &mut temp_points,
        numpoints,
        codebook,
        max_steps,
        closest_cb,
        rand_state,
    );
    work.do_elbg(
        points, numpoints, codebook, max_steps, closest_cb, rand_state,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// libavcodec/a64multienc.c
// ---------------------------------------------------------------------------

/// A64 multicolor encoder (`a64multi` / `a64multi5`).
#[derive(Debug)]
pub struct A64MultiEncoder {
    // A64Context fields.
    randctx: AvLfg,
    mc_lifetime: i32,
    mc_use_5col: bool,
    mc_frame_counter: u32,
    mc_meta_charset: Vec<i32>,
    mc_charmap: Vec<i32>,
    mc_best_cb: Vec<i32>,
    mc_luma_vals: [i32; 5],
    mc_colram: Vec<u8>,
    mc_pal_size: i32,
    next_pts: i64,

    // AVCodecContext fields used by the encoder.
    width: i32,
    height: i32,
    codec_id: i32,
    codec_tag: u32,
    global_quality: i32,
    extradata: Vec<u8>,
    time_base: AVRational,

    // Rust trait plumbing.
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for A64MultiEncoder {
    fn default() -> Self {
        Self {
            randctx: AvLfg {
                state: [0; 64],
                index: 0,
            },
            mc_lifetime: 4,
            mc_use_5col: false,
            mc_frame_counter: 0,
            mc_meta_charset: Vec::new(),
            mc_charmap: Vec::new(),
            mc_best_cb: Vec::new(),
            mc_luma_vals: [0; 5],
            mc_colram: Vec::new(),
            mc_pal_size: 4,
            next_pts: AV_NOPTS_VALUE,
            width: 0,
            height: 0,
            codec_id: AV_CODEC_ID_A64_MULTI,
            codec_tag: 0,
            global_quality: -1,
            extradata: Vec::new(),
            time_base: AVRational::new(0, 1),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl A64MultiEncoder {
    /// `a64multi` encoder (4 colours).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `a64multi5` encoder (4 colours + colram).
    #[must_use]
    pub fn new_5col() -> Self {
        Self {
            codec_id: AV_CODEC_ID_A64_MULTI5,
            mc_use_5col: true,
            mc_pal_size: 5,
            ..Self::default()
        }
    }

    /// Set `AVCodecContext.global_quality` (CLI `-q:v`). Values `< 1` select
    /// the default charset lifetime of 4 frames; otherwise the lifetime is
    /// `global_quality / FF_QP2LAMBDA` (118).
    #[must_use]
    pub fn with_global_quality(mut self, q: i32) -> Self {
        self.global_quality = q;
        self
    }

    /// Runtime variant of [`Self::with_global_quality`]; takes effect at
    /// `open()`.
    pub fn set_global_quality(&mut self, q: i32) {
        self.global_quality = q;
    }

    /// The 32-byte `AVCodecContext.extradata` maintained by the encoder:
    /// big-endian `lifetime`, `frame_counter`, `charset_size` and
    /// `screen_size + colram_size` at offsets 0/4/8/12, `INTERLACED` at
    /// offset 16. This is the multicolor "header" - there is no header in the
    /// packet itself.
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    /// `AVCodecContext.codec_tag` (`"a64m"` by default).
    #[must_use]
    pub fn codec_tag(&self) -> u32 {
        self.codec_tag
    }

    /// Current charset lifetime in frames (`mc_lifetime`).
    #[must_use]
    pub fn lifetime(&self) -> i32 {
        self.mc_lifetime
    }

    /// `render_charset`: turn the 256 best codebook vectors into the C64
    /// charset (two 8-byte planes) plus the colram map.
    ///
    /// (`to_meta_with_crop` lives further down as a free function so that the
    /// meta buffer can be borrowed mutably while the geometry is read from
    /// `self`.)
    fn render_charset(
        best_cb: &mut [i32],
        luma_vals: &[i32; 5],
        pal_size: i32,
        use_5col: bool,
        charset: &mut [u8],
        colrammap: &mut [u8],
    ) {
        let mut index1 = [0u8; 256];
        let mut index2 = [0u8; 256];
        let mut dither = [0u8; 256];

        let mut i = 0usize;
        for a in 0..256usize {
            if i < (pal_size - 1) as usize && a == luma_vals[i + 1] as usize {
                let distance = luma_vals[i + 1] - luma_vals[i];
                for b in 0..=distance {
                    dither[(luma_vals[i] + b) as usize] = (b * (DITHERSTEPS - 1) / distance) as u8;
                }
                i += 1;
            }
            if i >= (pal_size - 1) as usize {
                dither[a] = 0;
            }
            index1[a] = i as u8;
            index2[a] = (i + 1).min((pal_size - 1) as usize) as u8;
        }

        let mut charpos = 0usize;
        while charpos < CHARSET_CHARS {
            let mut lowdiff: i32 = 0;
            let mut highdiff: i32 = 0;
            for y in 0..8usize {
                let mut row1: u8 = 0;
                let mut row2: u8 = 0;
                for x in 0..4usize {
                    let pix = best_cb[charpos * 32 + y * 4 + x] as u8;
                    if index1[pix as usize] >= 3 {
                        highdiff += i32::from(pix) - luma_vals[3];
                    }
                    if index1[pix as usize] < 1 {
                        lowdiff += luma_vals[1] - i32::from(pix);
                    }
                    row1 <<= 2;
                    if INTERLACED {
                        row2 <<= 2;
                        if INTERLACED_DITHER_PATTERNS[dither[pix as usize] as usize][(y & 3) * 2]
                            [x & 3]
                            != 0
                        {
                            row1 |= 3u8.wrapping_sub(index2[pix as usize] & 3);
                        } else {
                            row1 |= 3u8.wrapping_sub(index1[pix as usize] & 3);
                        }
                        if INTERLACED_DITHER_PATTERNS[dither[pix as usize] as usize]
                            [(y & 3) * 2 + 1][x & 3]
                            != 0
                        {
                            row2 |= 3u8.wrapping_sub(index2[pix as usize] & 3);
                        } else {
                            row2 |= 3u8.wrapping_sub(index1[pix as usize] & 3);
                        }
                    } else if MULTI_DITHER_PATTERNS[dither[pix as usize] as usize][y & 3][x & 3]
                        != 0
                    {
                        row1 |= 3u8.wrapping_sub(index2[pix as usize] & 3);
                    } else {
                        row1 |= 3u8.wrapping_sub(index1[pix as usize] & 3);
                    }
                }
                charset[charpos * 8 + y] = row1;
                if INTERLACED {
                    charset[0x800 + charpos * 8 + y] = row2;
                }
            }
            if highdiff > 0 && lowdiff > 0 && use_5col {
                let cb = &mut best_cb[charpos * 32..charpos * 32 + 32];
                if lowdiff > highdiff {
                    for v in cb {
                        *v = (*v).min(luma_vals[3]);
                    }
                } else {
                    for v in cb {
                        *v = (*v).max(luma_vals[1]);
                    }
                }
                // charpos-- : redo the adjusted character.
            } else {
                colrammap[charpos] = u8::from(highdiff > 0);
                charpos += 1;
            }
        }
    }

    /// `a64multi_encode_frame`: returns the emitted packet, if any.
    fn encode_frame(&mut self, p: Option<&AVFrame>) -> Result<Option<AVPacket>, i32> {
        let charset_size = 0x800 * (usize::from(INTERLACED) + 1);
        let colram_size = 0x100 * usize::from(self.mc_use_5col);
        // CROP_SCREENS is 1 in 9.1.
        let b_height = (self.height.min(C64YRES) >> 3) as usize;
        let b_width = (self.width.min(C64XRES) >> 3) as usize;
        let screen_size = b_width * b_height;

        match p {
            None => {
                if self.mc_lifetime == 0 {
                    return Ok(None);
                }
                if self.mc_frame_counter == 0 {
                    self.mc_lifetime = 0;
                } else {
                    self.mc_lifetime = self.mc_frame_counter as i32;
                }
            }
            Some(frame) => {
                self.time_base = frame.time_base;
                if self.mc_frame_counter < self.mc_lifetime as u32 {
                    let off = 32000 * self.mc_frame_counter as usize;
                    to_meta_with_crop(
                        self.width,
                        self.height,
                        frame,
                        &mut self.mc_meta_charset[off..off + 32000],
                    );
                    self.mc_frame_counter += 1;
                    if self.next_pts == AV_NOPTS_VALUE {
                        self.next_pts = frame.pts;
                    }
                    return Ok(None);
                }
            }
        }

        if self.mc_frame_counter == self.mc_lifetime as u32 {
            let mut req_size = 0usize;
            let mut pktbuf = Vec::new();
            if self.mc_lifetime != 0 {
                let alloc_size =
                    charset_size + self.mc_lifetime as usize * (screen_size + colram_size);
                pktbuf = vec![0u8; alloc_size];

                let numpoints = 1000 * self.mc_lifetime as usize;
                elbg_do(
                    &self.mc_meta_charset[..numpoints * 32],
                    32,
                    numpoints,
                    &mut self.mc_best_cb,
                    CHARSET_CHARS,
                    50,
                    &mut self.mc_charmap,
                    &mut self.randctx,
                )?;

                let (charset, _) = pktbuf.split_at_mut(charset_size);
                Self::render_charset(
                    &mut self.mc_best_cb,
                    &self.mc_luma_vals,
                    self.mc_pal_size,
                    self.mc_use_5col,
                    charset,
                    &mut self.mc_colram,
                );
                req_size += charset_size;
            }

            let mut bufpos = req_size;
            let mut charmap_off = 0usize;
            for _frame in 0..self.mc_lifetime as usize {
                for y in 0..b_height {
                    for x in 0..b_width {
                        pktbuf[bufpos + y * b_width + x] =
                            self.mc_charmap[charmap_off + y * b_width + x] as u8;
                    }
                }
                bufpos += screen_size;
                req_size += screen_size;
                if self.mc_use_5col {
                    a64_compress_colram(
                        &mut pktbuf[bufpos..bufpos + colram_size],
                        &self.mc_charmap[charmap_off..charmap_off + 1000],
                        &self.mc_colram,
                    );
                    bufpos += colram_size;
                    req_size += colram_size;
                }
                charmap_off += 1000;
            }

            self.extradata[4..8].copy_from_slice(&self.mc_frame_counter.to_be_bytes());
            self.extradata[8..12].copy_from_slice(&(charset_size as u32).to_be_bytes());
            self.extradata[12..16]
                .copy_from_slice(&((screen_size + colram_size) as u32).to_be_bytes());

            self.mc_frame_counter = 0;

            let mut pkt = AVPacket::new(&pktbuf[..req_size]);
            pkt.pts = self.next_pts;
            pkt.dts = self.next_pts;
            pkt.time_base = self.time_base;
            // The C encoder sets no flag; the generic encode layer sets
            // AV_PKT_FLAG_KEY for codecs whose descriptor is
            // AV_CODEC_PROP_INTRA_ONLY (a64_multi and a64_multi5 both are).
            pkt.flags = pkt_flag::KEY;
            self.next_pts = AV_NOPTS_VALUE;
            // av_assert0(pkt->size == req_size) holds by construction.
            if req_size != 0 {
                return Ok(Some(pkt));
            }
        }
        Ok(None)
    }
}

/// `a64_compress_colram`.
fn a64_compress_colram(buf: &mut [u8], charmap: &[i32], colram: &[u8]) {
    for a in 0..256usize {
        let mut temp = colram[charmap[a] as usize];
        temp |= colram[charmap[a + 0x100] as usize] << 1;
        temp |= colram[charmap[a + 0x200] as usize] << 2;
        if a < 0xe8 {
            temp |= colram[charmap[a + 0x300] as usize] << 3;
        }
        buf[a] = temp << 2;
    }
}

/// `to_meta_with_crop`: copy the input frame into the 32000-entry meta
/// charset of one frame, averaging horizontal pixel pairs. Out-of-picture
/// entries are left untouched (calloc'd zeros on the first frame).
fn to_meta_with_crop(width: i32, height: i32, p: &AVFrame, dest: &mut [i32]) {
    let height = height.min(C64YRES);
    let width = width.min(C64XRES);
    let src = p.plane(0);
    let linesize = p.linesize[0] as usize;
    let mut di = 0usize;
    let mut blocky = 0;
    while blocky < C64YRES {
        let mut blockx = 0;
        while blockx < C64XRES {
            let mut y = blocky;
            while y < blocky + 8 && y < C64YRES {
                let mut x = blockx;
                while x < blockx + 8 && x < C64XRES {
                    if x < width && y < height {
                        let row = y as usize * linesize;
                        let luma = if x + 1 < width {
                            (i32::from(src[row + x as usize])
                                + i32::from(src[row + x as usize + 1]))
                                / 2
                        } else {
                            i32::from(src[row + x as usize])
                        };
                        dest[di] = luma;
                    }
                    di += 1;
                    x += 2;
                }
                y += 1;
            }
            blockx += 8;
        }
        blocky += 8;
    }
}

impl Encoder for A64MultiEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_A64_MULTI && par.codec_id != AV_CODEC_ID_A64_MULTI5 {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        // encode_preinit_video(): unsupported pixel format / missing size.
        if par.format != AV_PIX_FMT_GRAY8 && par.format != AV_PIX_FMT_NONE {
            return Err(AVERROR_EINVAL);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }

        self.codec_id = par.codec_id;
        self.width = par.width;
        self.height = par.height;

        self.randctx = AvLfg::init(1);
        self.mc_lifetime = if self.global_quality < 1 {
            4
        } else {
            self.global_quality / FF_QP2LAMBDA
        };
        self.mc_frame_counter = 0;
        self.mc_use_5col = par.codec_id == AV_CODEC_ID_A64_MULTI5;
        self.mc_pal_size = 4 + i32::from(self.mc_use_5col);

        for a in 0..self.mc_pal_size as usize {
            let pal = A64_PALETTE[MC_COLORS[a] as usize];
            self.mc_luma_vals[a] = (f64::from(pal[0]) * 0.30
                + f64::from(pal[1]) * 0.59
                + f64::from(pal[2]) * 0.11) as i32;
        }

        let lifetime = self.mc_lifetime as usize;
        self.mc_meta_charset = vec![0; lifetime * 32000];
        self.mc_best_cb = vec![0; CHARSET_CHARS * 32];
        self.mc_charmap = vec![0; lifetime * 1000];
        self.mc_colram = vec![0; CHARSET_CHARS];

        self.extradata = vec![0; 32];
        self.extradata[0..4].copy_from_slice(&(self.mc_lifetime as u32).to_be_bytes());
        self.extradata[16..20].copy_from_slice(&u32::from(INTERLACED).to_be_bytes());

        self.codec_tag = if par.codec_tag != 0 {
            par.codec_tag
        } else {
            u32::from_le_bytes(*b"a64m")
        };
        self.next_pts = AV_NOPTS_VALUE;

        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        if let Some(f) = frame {
            // ff_encode: frame parameters must match the encoder context.
            if f.format != AV_PIX_FMT_GRAY8 || f.width != self.width || f.height != self.height {
                return Err(AVERROR_EINVAL);
            }
        }
        if let Some(pkt) = self.encode_frame(frame)? {
            self.queue.push_back(pkt);
        }
        if frame.is_none() {
            self.flushed = true;
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_A64_MULTI5 {
            "a64multi5"
        } else {
            "a64multi"
        }
    }
}
