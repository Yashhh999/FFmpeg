//! Microsoft Video-1 encoder — literal port of `libavcodec/msvideo1enc.c`
//! (FFmpeg release/9.1), together with the support code it calls:
//!
//! * `libavutil/lfg.c` + `lfg.h`: lagged-Fibonacci PRNG seeded with 1
//!   (`av_lfg_init()` derives its state from MD5; `rustmpeg_util::hashes`
//!   provides the same standard MD5).
//! * `libavcodec/elbg.c` + `elbg.h`: the codebook generator used to pick the
//!   fill colour, the 2-colour codebook and the four 2x2 sub-block
//!   codebooks. (The same code is ported privately in `a64multi_enc.rs`;
//!   both ports keep their own copy so the modules stay independent.)
//!
//! `CODEC_PIXFMTS(AV_PIX_FMT_RGB555)` — the encoder consumes 16-bit RGB555
//! frames only, even though the ffmpeg CLI happily accepts `-pix_fmt pal8`
//! and converts the input to RGB555 before the encoder sees it.
//!
//! Wire format per 4x4 block (bottom-up block order, all words LE):
//! * skip run: `0x8400 | count` (count blocks are skipped, including the
//!   one carrying the code);
//! * fill: `0x8000 | RGB555(avg)`;
//! * 2 colours: flags word, then two RGB555 words;
//! * 8 colours: flags word, then eight RGB555 words (the first has bit 15
//!   set, which is how the decoder distinguishes the mode).
//!
//! The packet ends with `00 00`. `AV_PKT_FLAG_KEY` is set when the frame
//! coded no skips (or when `keyint >= keyint_min` on entry).
//!
//! There are no AVOptions in 9.1 (`ff_msvideo1_encoder` has no `.p.priv_class`).

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSVIDEO1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555;
use rustmpeg_util::{pkt_flag, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ERANGE)`.
const AVERROR_ERANGE: i32 = -34;
/// `enum MSV1Mode`.
const MODE_SKIP: i32 = 0;
const MODE_FILL: i32 = 1;
const MODE_2COL: i32 = 2;
const MODE_8COL: i32 = 3;

/// `SKIP_PREFIX`.
const SKIP_PREFIX: u16 = 0x8400;
/// `SKIPS_MAX`.
const SKIPS_MAX: i32 = 0x03FF;
/// `quality` local in `encode_frame` (hardcoded, not an option).
const QUALITY: i32 = 24;

/// `remap[16]`.
const REMAP: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// `MKRGB555(in, off)`.
#[inline]
fn mkrgb555(v: &[i32], off: usize) -> u16 {
    (u16::from(v[off] as u8) << 10)
        | (u16::from(v[off + 1] as u8) << 5)
        | u16::from(v[off + 2] as u8)
}

/// `bytestream_put_le16`.
#[inline]
fn put_le16(dst: &mut Vec<u8>, v: u16) {
    dst.extend_from_slice(&v.to_le_bytes());
}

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
            // AV_WL32(tmp, seed); tmp[4] = i; the rest of tmp keeps the
            // previous digest bytes (the C call is in-place).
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
                vect_division_inplace(&mut codebook[i * dim..(i + 1) * dim], self.size_part[i], dim);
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
                temp_points[i * dim..(i + 1) * dim].copy_from_slice(&points[k * dim..(k + 1) * dim]);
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
    work.do_elbg(points, numpoints, codebook, max_steps, closest_cb, rand_state);
    Ok(())
}

// ---------------------------------------------------------------------------
// MS Video-1 encoder
// ---------------------------------------------------------------------------

/// MS Video-1 encoder (`ff_msvideo1_encoder`).
#[derive(Debug)]
pub struct Msvideo1Encoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `Msvideo1EncContext.rnd`.
    rnd: AvLfg,
    /// `Msvideo1EncContext.prev`: RGB24 triplets of the previous frame.
    prev: Vec<u8>,
    /// `Msvideo1EncContext.keyint`.
    keyint: i32,
    /// `avctx->keyint_min` (no AVCodecParameters field; exposed here).
    pub keyint_min: i32,
    /// `avctx->bits_per_coded_sample`, set to 16 by `encode_init`.
    pub bits_per_coded_sample: i32,

    block: [i32; 16 * 3],
    block2: [i32; 16 * 3],
    codebook: [i32; 8 * 3],
    codebook2: [i32; 8 * 3],
    output: [i32; 16 * 3],
    output2: [i32; 16 * 3],
    avg: [i32; 3],
}

impl Default for Msvideo1Encoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            rnd: AvLfg::init(1),
            prev: Vec::new(),
            keyint: 0,
            keyint_min: 0,
            bits_per_coded_sample: 0,
            block: [0; 16 * 3],
            block2: [0; 16 * 3],
            codebook: [0; 8 * 3],
            codebook2: [0; 8 * 3],
            output: [0; 16 * 3],
            output2: [0; 16 * 3],
            avg: [0; 3],
        }
    }
}

impl Msvideo1Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encoder with an explicit `avctx->keyint_min` (default 0: the first
    /// frame is always a keyframe).
    #[must_use]
    pub fn with_keyint_min(keyint_min: i32) -> Self {
        Self {
            keyint_min,
            ..Self::default()
        }
    }

    /// `encode_frame`: returns the packet.
    fn encode_frame(&mut self, pict: &AVFrame) -> Result<AVPacket, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let linesize = pict.linesize[0];
        if linesize <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let linesize = linesize as usize;
        let plane = pict.plane(0);
        // Reads rows 0..height-1, columns 0..width-1 (bottom-up start).
        let need = (height - 1) * linesize + width * 2;
        if plane.len() < need {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.prev.is_empty() {
            // av_malloc(width * 3 * (height + 3)): uninitialised in C; every
            // byte that is ever read is written by the first keyframe.
            self.prev = vec![0u8; width * 3 * (height + 3)];
        }

        let mut keyframe = false;
        let mut no_skips = true;
        let mut dst: Vec<u8> = Vec::new();
        let mut skips: i32 = 0;

        if self.keyint >= self.keyint_min {
            keyframe = true;
        }

        let mut by = 0usize;
        while by < height {
            let mut x = 0usize;
            while x < width {
                let mut bestmode = MODE_SKIP;
                let mut bestscore = i32::MAX;
                let mut flags: u32 = 0;
                let mut score: i32;

                // Load the block: j = 0 is the bottom row of the block.
                for j in 0..4usize {
                    let row = height - 1 - by - j;
                    for i in 0..4usize {
                        let off = row * linesize + (x + i) * 2;
                        let val = u16::from_ne_bytes([plane[off], plane[off + 1]]);
                        for k in 0..3usize {
                            let v = i32::from((val >> (10 - k * 5)) & 0x1F);
                            self.block[(i + j * 4) * 3 + k] = v;
                            self.block2[REMAP[i + j * 4] * 3 + k] = v;
                        }
                    }
                }

                if !keyframe {
                    bestscore = 0;
                    for j in 0..4usize {
                        let prow = height - 1 - by - j;
                        for i in 0..12usize {
                            let t = i32::from(
                                self.prev[prow * 3 * width + x * 3 + i],
                            ) - self.block[i + j * 4 * 3];
                            bestscore += t * t;
                        }
                    }
                    bestscore /= QUALITY;
                }

                // try to find optimal value to fill whole 4x4 block
                score = 0;
                elbg_do(
                    &self.block,
                    3,
                    16,
                    &mut self.avg,
                    1,
                    1,
                    &mut self.output,
                    &mut self.rnd,
                )?;
                if self.avg[0] == 1 {
                    // red component = 1 will be written as skip code
                    self.avg[0] = 0;
                }
                for j in 0..4usize {
                    for i in 0..4usize {
                        for k in 0..3usize {
                            let t = self.avg[k] - self.block[(i + j * 4) * 3 + k];
                            score += t * t;
                        }
                    }
                }
                score /= QUALITY;
                score += 2;
                if score < bestscore {
                    bestscore = score;
                    bestmode = MODE_FILL;
                }

                // search for optimal filling of 2-colour block
                score = 0;
                elbg_do(
                    &self.block,
                    3,
                    16,
                    &mut self.codebook[..6],
                    2,
                    1,
                    &mut self.output,
                    &mut self.rnd,
                )?;
                // last output value should always be 1, swap codebooks if needed
                if self.output[15] == 0 {
                    for i in 0..3 {
                        self.codebook.swap(i, i + 3);
                    }
                    for i in 0..16 {
                        self.output[i] ^= 1;
                    }
                }
                for j in 0..4usize {
                    for i in 0..4usize {
                        for k in 0..3usize {
                            let t = self.codebook[self.output[i + j * 4] as usize * 3 + k]
                                - self.block[i * 3 + k + j * 4 * 3];
                            score += t * t;
                        }
                    }
                }
                score /= QUALITY;
                score += 6;
                if score < bestscore {
                    bestscore = score;
                    bestmode = MODE_2COL;
                }

                // search for optimal filling of 2-colour 2x2 subblocks
                score = 0;
                for i in 0..4usize {
                    elbg_do(
                        &self.block2[i * 4 * 3..],
                        3,
                        4,
                        &mut self.codebook2[i * 2 * 3..i * 2 * 3 + 6],
                        2,
                        1,
                        &mut self.output2[i * 4..i * 4 + 4],
                        &mut self.rnd,
                    )?;
                }
                // last value should be always 1, swap codebooks if needed
                if self.output2[15] == 0 {
                    for i in 0..3 {
                        self.codebook2.swap(i + 18, i + 21);
                    }
                    for i in 12..16 {
                        self.output2[i] ^= 1;
                    }
                }
                for j in 0..4usize {
                    for i in 0..4usize {
                        for k in 0..3usize {
                            let idx = (self.output2[REMAP[i + j * 4]]
                                + (i as i32 & 2)
                                + (j as i32 & 2) * 2) as usize;
                            let t = self.codebook2[idx * 3 + k] - self.block[i * 3 + k + j * 4 * 3];
                            score += t * t;
                        }
                    }
                }
                score /= QUALITY;
                score += 18;
                if score < bestscore {
                    bestmode = MODE_8COL;
                }

                if bestmode == MODE_SKIP {
                    skips += 1;
                    no_skips = false;
                }
                if (bestmode != MODE_SKIP && skips != 0) || skips == SKIPS_MAX {
                    put_le16(&mut dst, (skips as u16) | SKIP_PREFIX);
                    skips = 0;
                }

                match bestmode {
                    MODE_FILL => {
                        put_le16(&mut dst, mkrgb555(&self.avg, 0) | 0x8000);
                        for j in 0..4usize {
                            let prow = height - 1 - by - j;
                            for i in 0..4usize {
                                for k in 0..3usize {
                                    self.prev[prow * 3 * width + x * 3 + i * 3 + k] =
                                        self.avg[k] as u8;
                                }
                            }
                        }
                    }
                    MODE_2COL => {
                        for j in 0..4usize {
                            let prow = height - 1 - by - j;
                            for i in 0..4usize {
                                flags |= ((self.output[i + j * 4] ^ 1) as u32) << (i + j * 4);
                                for k in 0..3usize {
                                    self.prev[prow * 3 * width + x * 3 + i * 3 + k] =
                                        self.codebook[self.output[i + j * 4] as usize * 3 + k]
                                            as u8;
                                }
                            }
                        }
                        put_le16(&mut dst, flags as u16);
                        put_le16(&mut dst, mkrgb555(&self.codebook, 0));
                        put_le16(&mut dst, mkrgb555(&self.codebook, 3));
                    }
                    MODE_8COL => {
                        for j in 0..4usize {
                            let prow = height - 1 - by - j;
                            for i in 0..4usize {
                                let o = self.output2[REMAP[i + j * 4]];
                                flags |= ((o ^ 1) as u32) << (i + j * 4);
                                let idx = (o + (i as i32 & 2) + (j as i32 & 2) * 2) as usize;
                                for k in 0..3usize {
                                    self.prev[prow * 3 * width + x * 3 + i * 3 + k] =
                                        self.codebook2[idx * 3 + k] as u8;
                                }
                            }
                        }
                        put_le16(&mut dst, flags as u16);
                        put_le16(&mut dst, mkrgb555(&self.codebook2, 0) | 0x8000);
                        let mut i = 3usize;
                        while i < 24 {
                            put_le16(&mut dst, mkrgb555(&self.codebook2, i));
                            i += 3;
                        }
                    }
                    _ => {}
                }

                x += 4;
            }
            by += 4;
        }

        if skips != 0 {
            put_le16(&mut dst, (skips as u16) | SKIP_PREFIX);
        }
        // EOF
        dst.push(0);
        dst.push(0);

        if no_skips {
            keyframe = true;
        }
        if keyframe {
            self.keyint = 0;
        } else {
            self.keyint += 1;
        }

        let mut pkt = AVPacket::new(&dst);
        pkt.pts = pict.pts;
        pkt.dts = pict.pts;
        pkt.duration = pict.pkt_duration;
        pkt.time_base = pict.time_base;
        if keyframe {
            pkt.flags |= pkt_flag::KEY;
        }
        Ok(pkt)
    }
}

impl Encoder for Msvideo1Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_PIXFMTS(AV_PIX_FMT_RGB555): generic pre-init check.
        if par.format != AV_PIX_FMT_RGB555 {
            return Err(AVERROR_EINVAL);
        }
        // encode_preinit_video: "dimensions not set".
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        // encode_init: av_image_check_size() failure returns -1.
        // av_image_check_size2: (w + 128) * (uint64_t)(h + 128) <= INT_MAX.
        let w = par.width as u32 as u64;
        let h = par.height as u32 as u64;
        if w.wrapping_add(128).wrapping_mul(h.wrapping_add(128)) > i32::MAX as u64 {
            return Err(-1);
        }
        // encode_init: if ((avctx->width&3) || (avctx->height&3)) return -1;
        if par.width & 3 != 0 || par.height & 3 != 0 {
            return Err(-1);
        }
        self.width = par.width;
        self.height = par.height;
        self.bits_per_coded_sample = 16;
        self.keyint = self.keyint_min;
        self.rnd = AvLfg::init(1);
        self.prev.clear();
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode_frame(f)?;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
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
        AV_CODEC_ID_MSVIDEO1
    }

    fn name(&self) -> &'static str {
        "msvideo1"
    }
}
