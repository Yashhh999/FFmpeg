//! Mirillis FIC decoder — port of `libavcodec/fic.c`.
//!
//! FIC is an intra/P-frame wavelet-ish codec built from 8x8 blocks coded with
//! Exp-Golomb coefficients and a custom integer IDCT. Frames are split into
//! slices; each slice carries its own bitstream. Skip blocks leave the previous
//! frame's pixels untouched (`ff_reget_buffer` semantics), which this port
//! models by starting each frame from a copy of the last output frame.
//!
//! The 32x32 RGBA cursor overlay is drawn exactly like upstream (integer
//! YUV conversion, 4:2:0 chroma subsampling and `(src-dst)*alpha >> 8`
//! blending) unless `skip_cursor` is enabled.

use rustmpeg_bitstream::golomb::get_se_golomb;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FIC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const FIC_HEADER_SIZE: usize = 27;
const CURSOR_OFFSET: usize = 59;
const CURSOR_SIZE: usize = 4096;

const FIC_HEADER: [u8; 7] = [0, 0, 1, b'F', b'I', b'C', b'V'];

/// `ff_zigzag_direct` (libavcodec/mathtables.c).
const ZIGZAG_DIRECT: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const FIC_QMAT_HQ: [u8; 64] = [
    1, 2, 2, 2, 3, 3, 3, 4, 2, 2, 2, 3, 3, 3, 4, 4, 2, 2, 3, 3, 3, 4, 4, 4, 2, 2, 3, 3, 3, 4, 4, 5,
    2, 3, 3, 3, 4, 4, 5, 6, 3, 3, 3, 4, 4, 5, 6, 7, 3, 3, 3, 4, 4, 5, 7, 7, 3, 3, 4, 4, 5, 7, 7, 7,
];

const FIC_QMAT_LQ: [u8; 64] = [
    1, 5, 6, 7, 8, 9, 9, 11, 5, 5, 7, 8, 9, 9, 11, 12, 6, 7, 8, 9, 9, 11, 11, 12, 7, 7, 8, 9, 9,
    11, 12, 13, 7, 8, 9, 9, 10, 11, 13, 16, 8, 9, 9, 10, 11, 13, 16, 19, 8, 9, 9, 11, 12, 15, 18,
    23, 9, 9, 11, 12, 15, 18, 23, 27,
];

fn av_clip_uint8(a: i32) -> u8 {
    if (0..=255).contains(&a) {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

/// One 8-point IDCT pass, exactly as `fic_idct` (all arithmetic is the C
/// `unsigned`/`int` mix; wrapping is intentional).
fn fic_idct(blk: &mut [i16; 64], step: usize, shift: i32, rnd: u32) {
    let b = |i: usize| blk[i * step] as i32;

    let t0 = (27246i32
        .wrapping_mul(b(3))
        .wrapping_add(18405i32.wrapping_mul(b(5)))) as u32;
    let t1 = (27246i32
        .wrapping_mul(b(5))
        .wrapping_sub(18405i32.wrapping_mul(b(3)))) as u32;
    let t2 = (6393i32
        .wrapping_mul(b(7))
        .wrapping_add(32139i32.wrapping_mul(b(1)))) as u32;
    let t3 = (6393i32
        .wrapping_mul(b(1))
        .wrapping_sub(32139i32.wrapping_mul(b(7)))) as u32;
    let t4 = 5793u32.wrapping_mul(((t2.wrapping_add(t0).wrapping_add(0x800) as i32) >> 12) as u32);
    let t5 = 5793u32.wrapping_mul(((t3.wrapping_add(t1).wrapping_add(0x800) as i32) >> 12) as u32);
    let t6 = t2.wrapping_sub(t0);
    let t7 = t3.wrapping_sub(t1);
    let t8 = (17734i32
        .wrapping_mul(b(2))
        .wrapping_sub(42813i32.wrapping_mul(b(6)))) as u32;
    let t9 = (17734i32
        .wrapping_mul(b(6))
        .wrapping_add(42814i32.wrapping_mul(b(2)))) as u32;
    let ta = ((b(0).wrapping_sub(b(4))) as u32)
        .wrapping_mul(32768)
        .wrapping_add(rnd);
    let tb = ((b(0).wrapping_add(b(4))) as u32)
        .wrapping_mul(32768)
        .wrapping_add(rnd);

    let out = [
        (t4.wrapping_add(t9).wrapping_add(tb) as i32) >> shift,
        (t6.wrapping_add(t7).wrapping_add(t8).wrapping_add(ta) as i32) >> shift,
        (t6.wrapping_sub(t7).wrapping_sub(t8).wrapping_add(ta) as i32) >> shift,
        (t5.wrapping_sub(t9).wrapping_add(tb) as i32) >> shift,
        ((!t5).wrapping_add(1).wrapping_sub(t9).wrapping_add(tb) as i32) >> shift,
        ((!(t6.wrapping_sub(t7)))
            .wrapping_add(1)
            .wrapping_sub(t8)
            .wrapping_add(ta) as i32)
            >> shift,
        ((!(t6.wrapping_add(t7)))
            .wrapping_add(1)
            .wrapping_add(t8)
            .wrapping_add(ta) as i32)
            >> shift,
        ((!t4).wrapping_add(1).wrapping_add(t9).wrapping_add(tb) as i32) >> shift,
    ];
    for (i, v) in out.iter().enumerate() {
        blk[i * step] = *v as i16;
    }
}

fn fic_idct_put(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    for i in 0..8 {
        let rnd = if i == 0 {
            (1 << 12) + (1 << 17)
        } else {
            1 << 12
        };
        // Column pass: blk[i + 8*k], step 8.
        fic_idct_col(block, i, rnd);
    }
    for i in 0..8 {
        // Row pass: blk[i*8 + k], step 1.
        fic_idct_row(block, i);
    }
    for j in 0..8 {
        for i in 0..8 {
            if let Some(d) = dst.get_mut(j * stride + i) {
                *d = av_clip_uint8(block[j * 8 + i] as i32);
            }
        }
    }
}

/// `fic_idct(ptr++, 8, 13, ...)`: operates on column `col`.
fn fic_idct_col(blk: &mut [i16; 64], col: usize, rnd: u32) {
    let mut tmp = [0i16; 64];
    for k in 0..8 {
        tmp[k] = blk[k * 8 + col];
    }
    fic_idct(&mut tmp, 1, 13, rnd);
    for k in 0..8 {
        blk[k * 8 + col] = tmp[k];
    }
}

/// `fic_idct(ptr, 1, 20, 0)`: operates on row `row`.
fn fic_idct_row(blk: &mut [i16; 64], row: usize) {
    let mut tmp = [0i16; 64];
    tmp[..8].copy_from_slice(&blk[row * 8..row * 8 + 8]);
    fic_idct(&mut tmp, 1, 20, 0);
    blk[row * 8..row * 8 + 8].copy_from_slice(&tmp[..8]);
}

/// Mirrors `FICThreadContext` slice entry.
#[derive(Clone, Default)]
struct SliceData {
    src_start: usize,
    src_size: usize,
    slice_h: i32,
    y_off: i32,
    p_frame: bool,
    valid: bool,
}

/// Mirrors `FICContext`.
pub struct FicDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    aligned_width: i32,
    aligned_height: i32,
    skip_cursor: bool,
    /// Last decoded frame before the cursor overlay, C `ctx->frame` state
    /// that the next `ff_reget_buffer` copies from.
    pre_frame: Option<Planes>,
    /// Last emitted frame (with cursor), C `ctx->final_frame`.
    post_frame: Option<Planes>,
}

#[derive(Clone)]
struct Planes {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    y_stride: usize,
    c_stride: usize,
    width: i32,
    height: i32,
}

fn alloc_zeroed(n: usize) -> Result<Vec<u8>, i32> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| -12)?;
    v.resize(n, 0);
    Ok(v)
}

impl Planes {
    fn new(width: i32, height: i32, aligned_width: i32, aligned_height: i32) -> Result<Self, i32> {
        let y_stride = aligned_width.max(0) as usize;
        let c_stride = (aligned_width / 2).max(0) as usize;
        let y_h = aligned_height.max(0) as usize;
        let c_h = (aligned_height / 2).max(0) as usize;
        Ok(Self {
            y: alloc_zeroed(y_stride.saturating_mul(y_h))?,
            u: alloc_zeroed(c_stride.saturating_mul(c_h))?,
            v: alloc_zeroed(c_stride.saturating_mul(c_h))?,
            y_stride,
            c_stride,
            width,
            height,
        })
    }

    fn to_frame(&self) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = self.width;
        f.height = self.height;
        f.linesize[0] = self.y_stride as i32;
        f.linesize[1] = self.c_stride as i32;
        f.linesize[2] = self.c_stride as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&self.y));
        f.buf[1] = Some(AVBuffer::from_bytes(&self.u));
        f.buf[2] = Some(AVBuffer::from_bytes(&self.v));
        f
    }
}

impl std::fmt::Debug for FicDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FicDecoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl Default for FicDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            aligned_width: 0,
            aligned_height: 0,
            skip_cursor: false,
            pre_frame: None,
            post_frame: None,
        }
    }
}

fn rb24(b: &[u8], off: usize) -> u32 {
    match b.get(off..off + 3) {
        Some(s) => ((s[0] as u32) << 16) | ((s[1] as u32) << 8) | s[2] as u32,
        None => 0,
    }
}

fn rl16(b: &[u8], off: usize) -> u16 {
    match b.get(off..off + 2) {
        Some(s) => u16::from_le_bytes([s[0], s[1]]),
        None => 0,
    }
}

fn rb32(b: &[u8], off: usize) -> u32 {
    match b.get(off..off + 4) {
        Some(s) => u32::from_be_bytes([s[0], s[1], s[2], s[3]]),
        None => 0,
    }
}

impl FicDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `skip_cursor` codec option (default 0, like upstream).
    pub fn set_skip_cursor(&mut self, skip: bool) {
        self.skip_cursor = skip;
    }

    fn decode_block(
        gb: &mut GetBitContext,
        dst: &mut [u8],
        stride: usize,
        block: &mut [i16; 64],
        qmat: &[u8; 64],
        is_p: &mut bool,
    ) -> Result<(), i32> {
        if gb.bits_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_bits1() != 0 {
            *is_p = true;
            return Ok(());
        }
        block.fill(0);
        let num_coeff = gb.get_bits(7);
        if num_coeff > 64 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..num_coeff as usize {
            let v = get_se_golomb(gb)?;
            if !(-2048..=2048).contains(&v) {
                return Err(AVERROR_INVALIDDATA);
            }
            let z = ZIGZAG_DIRECT[i];
            block[z] = (v.wrapping_mul(i32::from(qmat[z]))) as i16;
        }
        fic_idct_put(dst, stride, block);
        Ok(())
    }

    fn decode_slice(
        &self,
        data: &[u8],
        slice: &mut SliceData,
        planes: &mut Planes,
        qmat: &[u8; 64],
    ) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        let mut block = [0i16; 64];
        for p in 0..3 {
            let (stride, plane): (usize, &mut Vec<u8>) = if p == 0 {
                (planes.y_stride, &mut planes.y)
            } else if p == 1 {
                (planes.c_stride, &mut planes.u)
            } else {
                (planes.c_stride, &mut planes.v)
            };
            let shift = if p == 0 { 0 } else { 1 };
            let y_off = (slice.y_off >> shift).max(0) as usize;
            let mut y = 0usize;
            let slice_h = (slice.slice_h >> shift).max(0) as usize;
            let aw = (self.aligned_width >> shift).max(0) as usize;
            while y < slice_h {
                let mut x = 0usize;
                while x < aw {
                    let row = y_off + y;
                    let off = row.saturating_mul(stride).saturating_add(x);
                    let dst = match plane.get_mut(off..) {
                        Some(d) => d,
                        None => return Err(AVERROR_INVALIDDATA),
                    };
                    Self::decode_block(&mut gb, dst, stride, &mut block, qmat, &mut slice.p_frame)?;
                    x += 8;
                }
                y += 8;
            }
        }
        Ok(())
    }

    fn draw_cursor(planes: &mut Planes, cursor_buf: &[u8], cur_x: i32, cur_y: i32) {
        let mut planes_c: [[u8; 1024]; 4] = [[0; 1024]; 4];
        for i in 0..1024 {
            let p0 = cursor_buf.get(4 * i).copied().unwrap_or(0) as i32;
            let p1 = cursor_buf.get(4 * i + 1).copied().unwrap_or(0) as i32;
            let p2 = cursor_buf.get(4 * i + 2).copied().unwrap_or(0) as i32;
            let p3 = cursor_buf.get(4 * i + 3).copied().unwrap_or(0);
            planes_c[0][i] = ((25 * p0 + 129 * p1 + 66 * p2) / 255 + 16) as u8;
            planes_c[1][i] = ((-38 * p0 + 112 * p1 - 74 * p2) / 255 + 128) as u8;
            planes_c[2][i] = ((-18 * p0 + 112 * p1 - 94 * p2) / 255 + 128) as u8;
            planes_c[3][i] = p3;
        }

        let mut chroma: [[u8; 256]; 3] = [[0; 256]; 3];
        let mut i = 0usize;
        while i < 32 {
            let mut j = 0usize;
            while j < 32 {
                for p in 0..3 {
                    let s = planes_c[p + 1][32 * i + j] as u32
                        + planes_c[p + 1][32 * i + j + 1] as u32
                        + planes_c[p + 1][32 * (i + 1) + j] as u32
                        + planes_c[p + 1][32 * (i + 1) + j + 1] as u32;
                    chroma[p][16 * (i / 2) + j / 2] = (s / 4) as u8;
                }
                j += 2;
            }
            i += 2;
        }

        let cx = cur_x.max(0) as usize;
        let cy = cur_y.max(0) as usize;
        let h = planes.height.max(0) as usize;
        let w = planes.width.max(0) as usize;
        let y_stride = planes.y_stride;
        let c_stride = planes.c_stride;
        let mut y_pos = cy.saturating_mul(y_stride).saturating_add(cx);
        let mut u_pos = (cy / 2).saturating_mul(c_stride).saturating_add(cx / 2 + 1);
        let mut v_pos = (cy / 2).saturating_mul(c_stride).saturating_add(cx / 2 + 1);

        let limit = 32.min(h.saturating_sub(cy));
        let mut i = 0usize;
        while i + 1 < limit {
            let lsize = 32.min(w.saturating_sub(cx));
            let csize = lsize / 2;
            for k in 0..lsize {
                // luma row i
                blend(
                    &mut planes.y,
                    y_pos + k,
                    planes_c[0][i * 32 + k],
                    planes_c[3][i * 32 + k],
                );
                // luma row i+1
                blend(
                    &mut planes.y,
                    y_pos + y_stride + k,
                    planes_c[0][(i + 1) * 32 + k],
                    planes_c[3][(i + 1) * 32 + k],
                );
            }
            for k in 0..csize {
                blend(
                    &mut planes.u,
                    u_pos + k,
                    chroma[0][(i / 2) * 16 + k],
                    chroma[2][(i / 2) * 16 + k],
                );
                blend(
                    &mut planes.v,
                    v_pos + k,
                    chroma[1][(i / 2) * 16 + k],
                    chroma[2][(i / 2) * 16 + k],
                );
            }
            y_pos += y_stride * 2;
            u_pos += c_stride;
            v_pos += c_stride;
            i += 2;
        }
    }

    fn decode_packet(&mut self, src: &[u8]) -> Result<AVFrame, i32> {
        if src.len() < FIC_HEADER_SIZE + 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _header_ok = src.get(..7) == Some(&FIC_HEADER[..]);

        if src[17] != 0 {
            let Some(last) = self.post_frame.as_ref() else {
                return Err(AVERROR_INVALIDDATA);
            };
            return Ok(last.to_frame());
        }

        let nslices = src[13] as usize;
        if nslices == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let qmat: &[u8; 64] = if src[23] != 0 {
            &FIC_QMAT_HQ
        } else {
            &FIC_QMAT_LQ
        };

        let tsize = rb24(src, 24) as usize;
        if tsize > src.len() - FIC_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut skip_cursor = self.skip_cursor;
        if tsize == 0 || rl16(src, 37) == 0 || rl16(src, 39) == 0 {
            skip_cursor = true;
        }
        let cur_x = rl16(src, 33) as i32;
        let cur_y = rl16(src, 35) as i32;
        if !skip_cursor && (cur_x > self.width || cur_y > self.height) {
            skip_cursor = true;
        }
        if !skip_cursor && (rl16(src, 37) != 32 || rl16(src, 39) != 32) {
            skip_cursor = true;
        }
        if !skip_cursor && src.len() < CURSOR_OFFSET + CURSOR_SIZE {
            skip_cursor = true;
        }

        // Slice height for all but the last slice.
        let mut slice_h = 16 * (self.aligned_height >> 4) / nslices as i32;
        if slice_h % 16 != 0 {
            slice_h = ((slice_h - 16) + 15) & !15;
        }

        let sdata = tsize
            .checked_add(FIC_HEADER_SIZE)
            .and_then(|v| v.checked_add(4 * nslices))
            .ok_or(AVERROR_INVALIDDATA)?;
        let msize = src.len() as i64 - nslices as i64 * 4 - tsize as i64 - FIC_HEADER_SIZE as i64;

        if msize <= (self.aligned_width as i64 / 8) * (self.aligned_height as i64 / 8) / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let msize = msize as usize;

        let mut slices = vec![SliceData::default(); nslices];
        for slice in 0..nslices {
            let slice_off = rb32(src, tsize + FIC_HEADER_SIZE + slice * 4) as usize;
            let y_off = slice_h * slice as i32;
            let mut sh = slice_h;
            let slice_size;
            if slice == nslices - 1 {
                slice_size = msize;
                sh = ((self.height - slice_h * (nslices as i32 - 1)) + 15) & !15;
            } else {
                let next = rb32(src, tsize + FIC_HEADER_SIZE + slice * 4 + 4) as usize;
                if next < slice_off {
                    return Err(AVERROR_INVALIDDATA);
                }
                slice_size = next;
            }
            if slice_size < slice_off || slice_size > msize {
                continue;
            }
            let start = sdata.checked_add(slice_off).ok_or(AVERROR_INVALIDDATA)?;
            if start > src.len() {
                continue;
            }
            slices[slice].src_start = start;
            slices[slice].src_size = slice_size - slice_off;
            slices[slice].slice_h = sh;
            slices[slice].y_off = y_off;
            slices[slice].valid = true;
        }

        let mut planes = match self.pre_frame.as_ref() {
            Some(prev) => prev.clone(),
            None => Planes::new(
                self.width,
                self.height,
                self.aligned_width,
                self.aligned_height,
            )?,
        };
        for slice in &mut slices {
            if !slice.valid {
                return Err(AVERROR_INVALIDDATA);
            }
            let data = src
                .get(slice.src_start..slice.src_start + slice.src_size)
                .ok_or(AVERROR_INVALIDDATA)?;
            self.decode_slice(data, slice, &mut planes, qmat)?;
        }

        // C `ctx->frame` (pre-cursor) is what the next packet copies from;
        // `ctx->final_frame` (post-cursor) is what a skip packet re-emits.
        self.pre_frame = Some(planes.clone());
        if !skip_cursor {
            Self::draw_cursor(&mut planes, &src[CURSOR_OFFSET..], cur_x, cur_y);
        }
        self.post_frame = Some(planes.clone());
        Ok(planes.to_frame())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Golden hash produced by compiling upstream's `fic_idct_put` verbatim
    /// with gcc -O0 and hashing 200 pseudo-random blocks with coefficients in
    /// [-4096, 4096] (FNV-1a).
    #[test]
    fn idct_matches_c_reference() {
        let mut seed = 123456789u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let mut hash = 2166136261u32;
        for _ in 0..200 {
            let mut block = [0i16; 64];
            for b in &mut block {
                *b = ((rnd() % 8193) as i32 - 4096) as i16;
            }
            let mut dst = [0u8; 64];
            fic_idct_put(&mut dst, 8, &mut block);
            for d in dst {
                hash ^= u32::from(d);
                hash = hash.wrapping_mul(16777619);
            }
        }
        assert_eq!(hash, 0xc462_a9ef);

        let mut seed = 42u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let mut hash = 2166136261u32;
        for _ in 0..200 {
            let mut block = [0i16; 64];
            for b in &mut block {
                *b = rnd() as i16;
            }
            let mut dst = [0u8; 64];
            fic_idct_put(&mut dst, 8, &mut block);
            for d in dst {
                hash ^= u32::from(d);
                hash = hash.wrapping_mul(16777619);
            }
        }
        assert_eq!(hash, 0x9f7e_4721);
    }
}

fn blend(plane: &mut [u8], pos: usize, src: u8, alpha: u8) {
    if let Some(d) = plane.get_mut(pos) {
        let v = (*d as i32) + ((((src as i32) - (*d as i32)) * (alpha as i32)) >> 8);
        *d = v as u8;
    }
}

impl Decoder for FicDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Guard against absurd dimensions before allocating plane buffers.
        let aw = (i64::from(par.width) + 15) & !15;
        let ah = (i64::from(par.height) + 15) & !15;
        if aw * ah > (1 << 27) {
            return Err(-12);
        }
        self.width = par.width;
        self.height = par.height;
        self.aligned_width = aw as i32;
        self.aligned_height = ah as i32;
        self.pre_frame = None;
        self.post_frame = None;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.decode_packet(pkt.data())?;
                self.queue.push_back(frame);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.pre_frame = None;
        self.post_frame = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FIC
    }

    fn name(&self) -> &'static str {
        "fic"
    }
}
