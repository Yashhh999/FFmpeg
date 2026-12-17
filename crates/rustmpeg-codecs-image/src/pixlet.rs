//! Apple Pixlet decoder - literal port of `libavcodec/pixlet.c`
//! (FFmpeg release/9.1), including the `get_unary` helper from
//! `libavcodec/unary.h`, `ff_clz`/`av_zero_extend` from `libavutil`, and the
//! `bytestream2` read semantics from `libavcodec/bytestream.h`.
//!
//! ## Supported
//! * The packet header parse of `pixlet_decode_frame` (packet size, version,
//!   marker, dimensions, wavelet levels, bit depth).
//! * Low-pass coefficient range decoding (`read_low_coeffs`), high-pass band
//!   headers and coefficient decoding (`read_highpass`, `read_high_coeffs`),
//!   low-pass prediction, the inverse 4-level wavelet reconstruction
//!   (`reconstruction`/`filterfn`) and the luma LUT / chroma offset
//!   post-processing.
//! * Output: `AV_PIX_FMT_YUV420P16` (native endian, LE on x86-64), i.e.
//!   `AV_PIX_FMT_YUV420P16LE` = 45, colour range JPEG (upstream sets
//!   `color_range`; this crate's [`AVFrame`] has no such field).
//!
//! ## Upstream details reproduced
//! * `ctx->w/h` are the dimensions aligned up to 32 (2^(NB_LEVELS+1)); the
//!   frame is allocated at the aligned size while `frame->width/height` carry
//!   the real (unaligned) dimensions, exactly like `ff_set_dimensions` +
//!   `ff_get_buffer` in the C decoder.
//! * `filter[1]` is allocated once per size change and is then reused across
//!   planes and frames; its uninitialised tail feeds the odd-size filter
//!   extension in C. This port zero-initialises it at allocation (see
//!   "Deviations"), which matches the oracle output for the FATE sample.
//! * All integer arithmetic keeps the C types: `int` wraps where C wraps
//!   (`wrapping_*`), 64-bit range-coder state is updated with the same
//!   unsigned/signed conversions as `pixlet.c`.
//!
//! ## Unsupported / not represented
//! * `AV_CODEC_FLAG_GRAY` (decode luma only) is not exposed by this crate's
//!   [`Decoder`] trait; all three planes are always decoded.
//! * `avpriv_request_sample` logging for `version != 1` and out-of-range
//!   depths is not reproduced; `version != 1` only logs upstream (decoding
//!   continues), while depth 7/16 is still rejected with
//!   `AVERROR_INVALIDDATA` exactly like upstream.
//! * `extradata` is accepted in [`AVCodecParameters`] and ignored, because
//!   `pixlet.c` never reads `avctx->extradata` - the in-packet header carries
//!   every parameter.
//!
//! ## Deviations forced by memory safety
//! * Every write goes through a bounds check; malformed input can never write
//!   out of bounds (C would corrupt the heap instead).
//! * `filter[1]` starts zeroed instead of uninitialised (on every
//!   re-allocation). Upstream reads uninitialised entries of that buffer for
//!   bands whose half-size is 1; the FATE reference is nevertheless
//!   deterministic and this port reproduces it bit-exactly for the FATE
//!   sample. For streams that change dimensions mid-stream, upstream's output
//!   could in principle depend on allocator reuse; this port is deterministic.
//! * The `av_image_check_size2` limit of `ff_set_dimensions` is enforced
//!   exactly (it rejects 0-sized and oversized pictures with
//!   `AVERROR(EINVAL)`), using an exact 128-bit product where the C
//!   unsigned-long-long multiply could wrap.

#![allow(clippy::too_many_arguments)]

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PIXLET, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;
use std::sync::Arc;

const NB_LEVELS: usize = 4;

const PIXLET_MAGIC: u32 = 0xDEAD_BEEF;

const H: usize = 0;
const V: usize = 1;

/// `AV_PIX_FMT_YUV420P16LE` (native-endian alias `AV_PIX_FMT_YUV420P16` on
/// this little-endian host), upstream AVPixelFormat enum value.
const AV_PIX_FMT_YUV420P16LE: i32 = 45;

/// `AVERROR(ENOMEM)`: `av_malloc` failure path (ENOMEM == 12 on the
/// platforms FFmpeg targets).
const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(EINVAL)`: returned by `ff_set_dimensions` for invalid sizes.
const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// libavutil helpers (intmath.h / common.h / common.h av_clip*)
// ---------------------------------------------------------------------------

/// `ff_clz(x)` - count leading zeroes of a 32-bit unsigned value (32 for 0,
/// matching the portable `ff_clz_c` implementation).
#[inline]
fn ff_clz(x: u32) -> u32 {
    x.leading_zeros()
}

/// `av_zero_extend(a, p)` = `a & ((1U << p) - 1)`; `p` is 0..=31 in C.
/// Values of `p >= 32` (UB upstream) keep `a` instead of panicking.
#[inline]
fn av_zero_extend(a: u32, p: u32) -> u32 {
    if p >= 32 { a } else { a & ((1u32 << p) - 1) }
}

/// `av_clip_int16(a)` (`av_clip_int16_c`).
#[inline]
fn av_clip_int16(a: i32) -> i16 {
    if a.wrapping_add(0x8000) & !0xFFFF != 0 {
        ((a >> 31) ^ 0x7FFF) as i16
    } else {
        a as i16
    }
}

/// `av_clip_uintp2(a, p)` (`av_clip_uintp2_c`); `p` is 1..=15 here.
#[inline]
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    let mask = (1u32 << p) - 1;
    if (a as u32) & !mask != 0 {
        (((!a) >> 31) as u32) & mask
    } else {
        a as u32
    }
}

/// `get_unary(gb, stop, len)` from `libavcodec/unary.h`.
#[inline]
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> i32 {
    let mut i = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

// ---------------------------------------------------------------------------
// GetByteContext (bytestream.h) - checked read semantics
// ---------------------------------------------------------------------------

/// `GetByteContext`: reads are clamped to the end of the buffer and a read
/// that does not fit returns 0 after moving to the end, exactly like
/// `bytestream2_get_*`.
struct ByteCtx<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCtx<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> i32 {
        // Callers guarantee the packet is at most INT_MAX bytes (AVPacket
        // size is `int` upstream).
        (self.data.len() - self.pos) as i32
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn skip(&mut self, size: usize) {
        // bytestream2_skip: buffer += FFMIN(buffer_end - buffer, size)
        self.pos = self.pos.saturating_add(size).min(self.data.len());
    }

    fn read_bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        let rem = self.data.len() - self.pos;
        if rem < N {
            self.pos = self.data.len();
            return None;
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.data[self.pos..self.pos + N]);
        self.pos += N;
        Some(out)
    }

    fn get_be16(&mut self) -> u16 {
        self.read_bytes::<2>().map_or(0, u16::from_be_bytes)
    }

    fn get_be32(&mut self) -> u32 {
        self.read_bytes::<4>().map_or(0, u32::from_be_bytes)
    }

    fn get_le32(&mut self) -> u32 {
        self.read_bytes::<4>().map_or(0, u32::from_le_bytes)
    }
}

// ---------------------------------------------------------------------------
// Pixel / coefficient plane helpers
// ---------------------------------------------------------------------------

/// Allocate `n` zeroed `i16` samples.
///
/// Mirrors `av_malloc_array(n, sizeof(int16_t))`: sizes above `INT_MAX`
/// bytes fail with `AVERROR(ENOMEM)` (av_malloc's default max allocation),
/// and a real allocation failure also maps to `AVERROR(ENOMEM)` instead of
/// aborting.
fn alloc_i16(n: usize) -> Result<Vec<i16>, i32> {
    if n > i32::MAX as usize / 2 {
        return Err(AVERROR_ENOMEM);
    }
    let mut v: Vec<i16> = Vec::new();
    v.try_reserve_exact(n).map_err(|_| AVERROR_ENOMEM)?;
    v.resize(n, 0);
    Ok(v)
}

/// Allocate `n` zeroed bytes with `av_malloc` size limits.
fn alloc_u8(n: usize) -> Result<Vec<u8>, i32> {
    if n > i32::MAX as usize {
        return Err(AVERROR_ENOMEM);
    }
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(n).map_err(|_| AVERROR_ENOMEM)?;
    v.resize(n, 0);
    Ok(v)
}

/// `SubBand` from `pixlet.c` (all fields `unsigned`).
#[derive(Debug, Clone, Copy, Default)]
struct SubBand {
    width: u32,
    height: u32,
    size: u32,
    x: u32,
    y: u32,
}

/// `PixletContext` (without the bit/byte readers, which are local to each
/// decode call in this port).
#[derive(Debug)]
struct PixletContext {
    levels: i32,
    depth: i32,
    w: i32,
    h: i32,
    filter: [Vec<i16>; 2],
    prediction: Vec<i16>,
    /// `scaling[plane][H/V][level]`, stored as the bit pattern of the C
    /// `int64_t` (the value comes from an unsigned 64-bit division).
    scaling: [[[i64; NB_LEVELS]; 2]; 4],
    lut: Vec<u16>,
    band: [[SubBand; NB_LEVELS * 3 + 1]; 4],
}

impl Default for PixletContext {
    fn default() -> Self {
        Self {
            levels: 0,
            depth: 0,
            w: 0,
            h: 0,
            filter: [Vec::new(), Vec::new()],
            prediction: Vec::new(),
            scaling: [[[0; NB_LEVELS]; 2]; 4],
            lut: vec![0; 65536],
            band: [[SubBand::default(); NB_LEVELS * 3 + 1]; 4],
        }
    }
}

impl PixletContext {
    /// `build_luma_lut` - caches by depth like upstream (`ctx->depth`).
    fn build_luma_lut(&mut self, depth: i32) {
        if self.depth == depth {
            return;
        }
        self.depth = depth;

        let max = (1i32 << depth) - 1;
        for (i, slot) in self.lut.iter_mut().enumerate() {
            // ((int64_t)i * i * 65535LL) / max / max, assigned to uint16_t.
            *slot = (((i as i64) * (i as i64) * 65535) / i64::from(max) / i64::from(max)) as u16;
        }
    }

    /// `init_decoder` - allocate the filter/prediction scratch and fill the
    /// sub-band geometry.
    fn init_decoder(&mut self) -> Result<(), i32> {
        let w = self.w as u32;
        let h = self.h as u32;

        let filter0 = alloc_i16(h as usize)?;
        let filter1 = alloc_i16(w.max(h) as usize + 16)?;
        let prediction = alloc_i16((self.w >> NB_LEVELS) as usize)?;
        self.filter = [filter0, filter1];
        self.prediction = prediction;

        for plane in 0..3usize {
            let shift = u32::from(plane > 0);
            let pw = w >> shift;
            let ph = h >> shift;

            let bw = pw >> NB_LEVELS;
            let bh = ph >> NB_LEVELS;
            self.band[plane][0] = SubBand {
                width: bw,
                height: bh,
                size: bw.wrapping_mul(bh),
                x: 0,
                y: 0,
            };

            for i in 0..NB_LEVELS * 3 {
                // unsigned scale = ctx->levels - (i / 3);
                let scale = (self.levels - (i / 3) as i32) as u32;
                let width = pw >> scale;
                let height = ph >> scale;
                let i1 = i + 1;
                self.band[plane][i1] = SubBand {
                    width,
                    height,
                    size: width.wrapping_mul(height),
                    x: width.wrapping_mul(u32::from(i1 % 3 != 2)),
                    y: height.wrapping_mul(u32::from(i1 % 3 != 1)),
                };
            }
        }
        Ok(())
    }

    /// `reconstruction` - inverse wavelet, `NB_LEVELS` lifting levels.
    /// `scaling_h`/`scaling_v` are the per-level scale arrays of one plane.
    fn reconstruction(
        &mut self,
        dest: &mut [i16],
        width: u32,
        height: u32,
        stride: usize,
        scaling_h: &[i64; NB_LEVELS],
        scaling_v: &[i64; NB_LEVELS],
    ) {
        let mut scaled_width = width >> NB_LEVELS;
        let mut scaled_height = height >> NB_LEVELS;

        for i in 0..NB_LEVELS {
            let scale_v = scaling_v[i];
            let scale_h = scaling_h[i];
            scaled_width = scaled_width.wrapping_shl(1);
            scaled_height = scaled_height.wrapping_shl(1);

            // Horizontal filtering of every row.
            {
                let filter1 = &mut self.filter[1];
                let mut row = 0usize;
                for _ in 0..scaled_height {
                    if row >= dest.len() {
                        break;
                    }
                    filterfn(
                        &mut dest[row..],
                        filter1.as_mut_slice(),
                        scaled_width as usize,
                        scale_v,
                    );
                    row += stride;
                }
            }

            // Vertical filtering of every column (transpose through
            // filter[0] as the temporary row).
            {
                let [filter0, filter1] = &mut self.filter;
                for j in 0..scaled_width as usize {
                    let mut idx = j;
                    for k in 0..scaled_height as usize {
                        if idx >= dest.len() || k >= filter0.len() {
                            break;
                        }
                        filter0[k] = dest[idx];
                        idx += stride;
                    }
                    filterfn(
                        filter0.as_mut_slice(),
                        filter1.as_mut_slice(),
                        scaled_height as usize,
                        scale_h,
                    );
                    let mut idx = j;
                    for k in 0..scaled_height as usize {
                        if idx >= dest.len() || k >= filter0.len() {
                            break;
                        }
                        dest[idx] = filter0[k];
                        idx += stride;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Coefficient writers (the `dst[j++]` / `dst += stride` pointer walk)
// ---------------------------------------------------------------------------

/// Walks a plane like the C `int16_t *dst` + `j` pair: writes `width`
/// samples per row, then advances by `stride` samples.
struct CoeffWriter<'a> {
    dst: &'a mut [i16],
    base: i64,
    j: i64,
    width: i64,
    stride: i64,
}

impl<'a> CoeffWriter<'a> {
    fn new(dst: &'a mut [i16], off: i64, width: i64, stride: i64) -> Self {
        Self {
            dst,
            base: off,
            j: 0,
            width,
            stride,
        }
    }

    #[inline]
    fn put(&mut self, v: i16) {
        let idx = self.base + self.j;
        if idx >= 0 {
            if let Some(slot) = self.dst.get_mut(idx as usize) {
                *slot = v;
            }
        }
        self.j += 1;
        if self.j == self.width {
            self.j = 0;
            self.base += self.stride;
        }
    }
}

// ---------------------------------------------------------------------------
// Range coder: read_low_coeffs / read_high_coeffs
// ---------------------------------------------------------------------------

/// `read_low_coeffs` - low-pass coefficients of one plane region.
/// Returns the byte position (`get_bits_count(bc) >> 3`) like upstream.
fn read_low_coeffs(
    bc: &mut GetBitContext,
    dst: &mut [i16],
    dst_off: i64,
    size: i32,
    width: i32,
    stride: i64,
) -> Result<i32, i32> {
    let mut writer = CoeffWriter::new(dst, dst_off, i64::from(width), stride);
    let mut state: i64 = 3;
    let mut escape: i32;
    let mut flag: i32 = 0;
    let mut i: u32 = 0;
    let size_u = size as u32;

    while i < size_u {
        let nbits: u32 = (ff_clz(((state >> 8) + 3) as u32) ^ 0x1F).min(14);

        let cnt1 = get_unary(bc, 0, 8);
        if cnt1 < 8 {
            let value = bc.show_bits(nbits as i32) as i64;
            if value <= 1 {
                bc.skip_bits(nbits as i32 - 1);
                escape = (((1i64 << nbits) - 1) * i64::from(cnt1)) as i32;
            } else {
                bc.skip_bits(nbits as i32);
                escape = (value + ((1i64 << nbits) - 1) * i64::from(cnt1) - 1) as i32;
            }
        } else {
            escape = bc.get_bits(16) as i32;
        }

        let sign: i32 = -((escape + flag) & 1) | 1;
        writer.put(sign.wrapping_mul((escape + flag + 1) >> 1) as i16);
        i += 1;

        state = 120 * (i64::from(escape) + i64::from(flag)) + state - ((120 * state) >> 8);
        flag = 0;

        if (state as u64).wrapping_mul(4) > 0xFF || i >= size_u {
            continue;
        }

        let nbits = (((state + 8) >> 5)
            + if state != 0 {
                i64::from(ff_clz(state as u32))
            } else {
                32
            }
            - 24) as u32;
        let escape = av_zero_extend(16383, nbits);
        let cnt1 = get_unary(bc, 0, 8);

        let rlen: u32;
        if cnt1 > 7 {
            rlen = bc.get_bits(16);
        } else {
            let value = bc.show_bits(nbits as i32);
            if value > 1 {
                bc.skip_bits(nbits as i32);
                rlen = value
                    .wrapping_add(escape.wrapping_mul(cnt1 as u32))
                    .wrapping_sub(1);
            } else {
                bc.skip_bits(nbits as i32 - 1);
                rlen = escape.wrapping_mul(cnt1 as u32);
            }
        }

        if rlen > size_u.wrapping_sub(i) {
            return Err(AVERROR_INVALIDDATA);
        }
        i = i.wrapping_add(rlen);

        for _ in 0..rlen {
            writer.put(0);
        }

        state = 0;
        flag = i32::from(rlen < 0xFFFF);
    }

    bc.align_get_bits();
    Ok(bc.get_bits_count() >> 3)
}

/// `read_high_coeffs` - one high-pass band. Reads from packet offset
/// `src_off`; writes `size` coefficients starting at `dst_off`.
fn read_high_coeffs(
    pkt: &[u8],
    src_off: usize,
    dst: &mut [i16],
    dst_off: i64,
    size: i32,
    c: i32,
    a: i32,
    d: i32,
    width: i32,
    stride: i64,
) -> Result<i32, i32> {
    let src = pkt.get(src_off..).unwrap_or(&[]);
    // init_get_bits8: byte_size > INT_MAX/8 is AVERROR(EINVAL).
    if src.len() > i32::MAX as usize / 8 {
        return Err(AVERROR_EINVAL);
    }
    let mut bc = GetBitContext::init_get_bits(src);

    let nbits: i32 = if a ^ (a >> 31) != 0 {
        let n = 33 - ff_clz((a ^ (a >> 31)) as u32) as i32;
        if n > 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        n
    } else {
        1
    };
    let length: i32 = 25 - nbits;

    let mut writer = CoeffWriter::new(dst, dst_off, i64::from(width), stride);
    let mut state: i64 = 3;
    let mut flag: i32 = 0;
    let mut i: u32 = 0;
    let size_u = size as u32;

    while i < size_u {
        let clz_value: i32 = if ((state >> 8) + 3) & 0xFFFF_FFF != 0 {
            (ff_clz(((state >> 8) + 3) as u32) ^ 0x1F) as i32
        } else {
            -1
        };

        let mut cnt1: u32 = get_unary(&mut bc, 0, length) as u32;
        if cnt1 >= length as u32 {
            cnt1 = bc.get_bits(nbits);
        } else {
            let pfx = clz_value.min(14);
            if pfx < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            cnt1 = cnt1.wrapping_mul((1u32 << pfx) - 1);
            let shbits = bc.show_bits(pfx);
            if shbits <= 1 {
                bc.skip_bits(pfx - 1);
            } else {
                bc.skip_bits(pfx);
                cnt1 = cnt1.wrapping_add(shbits - 1);
            }
        }

        let yflag: i32 = (flag as u32).wrapping_add(cnt1) as i32;
        let mut xflag: i32 = yflag;

        let value: i32;
        if (flag as u32).wrapping_add(cnt1) == 0 {
            value = 0;
        } else {
            xflag &= 1;
            let tmp: i64 = i64::from(c) * ((i64::from(yflag) + 1) >> 1) + i64::from(c >> 1);
            value = (i64::from(xflag) + (tmp ^ -i64::from(xflag))) as i32;
        }

        i += 1;
        writer.put(value as i16);

        let t1 = (d as u64).wrapping_mul(yflag as u64);
        let t2 = ((d as u64).wrapping_mul(state as u64) as i64) >> 8;
        state = (state as u64).wrapping_add(t1).wrapping_sub(t2 as u64) as i64;

        flag = 0;

        if (state as u64) > 0xFF / 4 || i >= size_u {
            continue;
        }

        let pfx = (((state + 8) >> 5)
            + if state != 0 {
                i64::from(ff_clz(state as u32))
            } else {
                32
            }
            - 24) as u32;
        let escape = av_zero_extend(16383, pfx);
        let cnt1 = get_unary(&mut bc, 0, 8) as u32;

        let rlen: u32;
        if cnt1 < 8 {
            if pfx < 1 || pfx > 25 {
                return Err(AVERROR_INVALIDDATA);
            }
            let value = bc.show_bits(pfx as i32);
            if value > 1 {
                bc.skip_bits(pfx as i32);
                rlen = value
                    .wrapping_add(escape.wrapping_mul(cnt1))
                    .wrapping_sub(1);
            } else {
                bc.skip_bits(pfx as i32 - 1);
                rlen = escape.wrapping_mul(cnt1);
            }
        } else {
            let value = if bc.get_bits1() != 0 {
                bc.get_bits(16)
            } else {
                bc.get_bits(8)
            };
            rlen = value.wrapping_add(8u32.wrapping_mul(escape));
        }

        if rlen > 0xFFFF || u64::from(i) + u64::from(rlen) > u64::from(size_u) {
            return Err(AVERROR_INVALIDDATA);
        }
        i = i.wrapping_add(rlen);

        for _ in 0..rlen {
            writer.put(0);
        }

        state = 0;
        flag = i32::from(rlen < 0xFFFF);
    }

    bc.align_get_bits();
    Ok(bc.get_bits_count() >> 3)
}

// ---------------------------------------------------------------------------
// Wavelet filter (pixlet.c filterfn) and low-pass prediction
// ---------------------------------------------------------------------------

/// `filterfn` - one 1-D inverse filter pass over `dest[..size]`, using
/// `tmp` as scratch (needs `size + 16` elements: upstream allocates
/// `max(w, h) + 16`).
fn filterfn(dest: &mut [i16], tmp: &mut [i16], size: usize, scale: i64) {
    let hsize = size >> 1;
    let low0: isize = 4;
    let high0: isize = low0 + hsize as isize + 8;

    // memcpy(low, dest, size) and memcpy(high, dest + hsize, size):
    // `size` is an element count but memcpy takes bytes, so hsize i16
    // samples are copied.
    tmp[low0 as usize..low0 as usize + hsize].copy_from_slice(&dest[..hsize]);
    tmp[high0 as usize..high0 as usize + hsize].copy_from_slice(&dest[hsize..hsize + hsize]);

    // for (i = 4, j = 2; i; i--, j++, ll--, hh++, lh++, hl--)
    for t in 0..4isize {
        tmp[(low0 - 1 - t) as usize] = tmp[(low0 + 1 + t) as usize];
        tmp[(low0 + hsize as isize + t) as usize] = tmp[(low0 + hsize as isize - 1 - t) as usize];
        tmp[(high0 - 1 - t) as usize] = tmp[(high0 + t) as usize];
        tmp[(high0 + hsize as isize + t) as usize] = tmp[(high0 + hsize as isize - 2 - t) as usize];
    }

    for i in 0..hsize {
        let ii = i as isize;
        let value = i64::from(tmp[(low0 + ii + 1) as usize]) * -325_392_907i64
            + i64::from(tmp[(low0 + ii) as usize]) * 3_687_786_320i64
            + i64::from(tmp[(low0 + ii - 1) as usize]) * -325_392_907i64
            + i64::from(tmp[(high0 + ii) as usize]) * 1_518_500_249i64
            + i64::from(tmp[(high0 + ii - 1) as usize]) * 1_518_500_249i64;
        let prod = ((value >> 32) as u64).wrapping_mul(scale as u64) >> 32;
        dest[i * 2] = av_clip_int16(prod as u32 as i32);
    }

    for i in 0..hsize {
        let ii = i as isize;
        let value = i64::from(tmp[(low0 + ii + 2) as usize]) * -65_078_576i64
            + i64::from(tmp[(low0 + ii + 1) as usize]) * 1_583_578_880i64
            + i64::from(tmp[(low0 + ii) as usize]) * 1_583_578_880i64
            + i64::from(tmp[(low0 + ii - 1) as usize]) * -65_078_576i64
            + i64::from(tmp[(high0 + ii + 1) as usize]) * 303_700_064i64
            + i64::from(tmp[(high0 + ii) as usize]) * -3_644_400_640i64
            + i64::from(tmp[(high0 + ii - 1) as usize]) * 303_700_064i64;
        let prod = ((value >> 32) as u64).wrapping_mul(scale as u64) >> 32;
        dest[i * 2 + 1] = av_clip_int16(prod as u32 as i32);
    }
}

/// `lowpass_prediction` - 2-D cumulative sum over the low-pass band.
fn lowpass_prediction(
    dst: &mut [i16],
    pred: &mut [i16],
    width: usize,
    height: usize,
    stride: usize,
) {
    for p in pred.iter_mut().take(width) {
        *p = 0;
    }

    let mut base = 0usize;
    for _ in 0..height {
        let mut val = pred[0].wrapping_add(dst[base]);
        dst[base] = val;
        pred[0] = val;
        for j in 1..width {
            val = pred[j].wrapping_add(dst[base + j]);
            dst[base + j] = val;
            pred[j] = val;
            dst[base + j] = dst[base + j].wrapping_add(dst[base + j - 1]);
        }
        base += stride;
    }
}

// ---------------------------------------------------------------------------
// Post-processing (pixlet.c postprocess_luma / postprocess_chroma)
// ---------------------------------------------------------------------------

/// `postprocess_luma` - 16-bit output via the depth-dependent LUT.
fn postprocess_luma(
    plane: &[i16],
    w: usize,
    h: usize,
    stride: usize,
    depth: i32,
    lut: &[u16],
) -> Result<Vec<u8>, i32> {
    let mut out = alloc_u8(stride * h * 2)?;
    let max = (1i32 << depth) - 1;
    for j in 0..h {
        for i in 0..w {
            let s = plane[j * stride + i];
            let v: u16 = if s <= 0 {
                0
            } else if i32::from(s) > max {
                65535
            } else {
                lut[s as usize]
            };
            let o = (j * stride + i) * 2;
            out[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

/// `postprocess_chroma` - centre and clip to `depth`, then scale to 16 bit.
fn postprocess_chroma(
    plane: &[i16],
    w: usize,
    h: usize,
    stride: usize,
    depth: i32,
) -> Result<Vec<u8>, i32> {
    let mut out = alloc_u8(stride * h * 2)?;
    let add: i32 = 1 << (depth - 1);
    let shift = 16 - depth;
    for j in 0..h {
        for i in 0..w {
            let s = i32::from(plane[j * stride + i]);
            let v = av_clip_uintp2(add + s, depth) << shift;
            let o = (j * stride + i) * 2;
            out[o..o + 2].copy_from_slice(&(v as u16).to_le_bytes());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// Apple Pixlet decoder (`ff_pixlet_decoder`).
#[derive(Debug)]
pub struct PixletDecoder {
    ctx: PixletContext,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PixletDecoder {
    fn default() -> Self {
        Self {
            ctx: PixletContext::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PixletDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_plane(
        &mut self,
        plane: usize,
        pkt: &[u8],
        gb: &mut ByteCtx<'_>,
        planes: &mut [Vec<i16>; 3],
    ) -> Result<(), i32> {
        let shift = u32::from(plane > 0);
        let stride = (self.ctx.w >> shift) as usize;

        for i in (0..self.ctx.levels).rev() {
            let h = gb.get_be32() as i32;
            let v = gb.get_be32() as i32;
            if h == 0 || v == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            // (1000000ULL << 32) / h with h converted to unsigned long long,
            // then stored in int64_t.
            let sh = ((1_000_000u64 << 32) / (i64::from(h) as u64)) as i64;
            let sv = ((1_000_000u64 << 32) / (i64::from(v) as u64)) as i64;
            self.ctx.scaling[plane][H][i as usize] = sh;
            self.ctx.scaling[plane][V][i as usize] = sv;
        }

        gb.skip(4);

        let dst = &mut planes[plane];
        // dst[0] = sign_extend(bytestream2_get_be16(&ctx->gb), 16);
        let first = gb.get_be16();
        if let Some(slot) = dst.first_mut() {
            *slot = first as i16;
        }

        let bit_src = pkt.get(gb.tell()..).unwrap_or(&[]);
        if bit_src.len() > i32::MAX as usize / 8 {
            return Err(AVERROR_EINVAL);
        }
        let mut bc = GetBitContext::init_get_bits(bit_src);

        let bw = self.ctx.band[plane][0].width as i32;
        let bh = self.ctx.band[plane][0].height as i32;

        // Top row.
        let _ = read_low_coeffs(&mut bc, dst, 1, bw - 1, bw - 1, 0)?;
        // Left column.
        let _ = read_low_coeffs(&mut bc, dst, stride as i64, bh - 1, 1, stride as i64)?;
        // Rest.
        let ret = read_low_coeffs(
            &mut bc,
            dst,
            stride as i64 + 1,
            (bw - 1) * (bh - 1),
            bw - 1,
            stride as i64,
        )?;

        gb.skip(ret as usize);
        if gb.bytes_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.read_highpass(pkt, plane, gb, dst)?;

        lowpass_prediction(
            dst,
            &mut self.ctx.prediction,
            bw as usize,
            bh as usize,
            stride,
        );

        let scaling_h = self.ctx.scaling[plane][H];
        let scaling_v = self.ctx.scaling[plane][V];
        self.ctx.reconstruction(
            dst,
            (self.ctx.w >> shift) as u32,
            (self.ctx.h >> shift) as u32,
            stride,
            &scaling_h,
            &scaling_v,
        );
        Ok(())
    }

    fn read_highpass(
        &mut self,
        pkt: &[u8],
        plane: usize,
        gb: &mut ByteCtx<'_>,
        dst: &mut [i16],
    ) -> Result<(), i32> {
        let shift = u32::from(plane > 0);
        let stride = (self.ctx.w >> shift) as i64;

        for i in 0..self.ctx.levels * 3 {
            let a = gb.get_be32() as i32;
            let b = gb.get_be32() as i32;
            let c = gb.get_be32() as i32;
            let d = gb.get_be32() as i32;

            let band = self.ctx.band[plane][i as usize + 1];
            let off = i64::from(band.x) + i64::from(band.y) * stride;
            let size = band.size as i32;
            let magic = gb.get_be32();

            if magic != PIXLET_MAGIC {
                return Err(AVERROR_INVALIDDATA);
            }
            if a == i32::MIN {
                return Err(AVERROR_INVALIDDATA);
            }

            // FFABS(a): a is never INT32_MIN here.
            let aa = if b >= a.wrapping_abs() { b } else { a };
            let ret = read_high_coeffs(
                pkt,
                gb.tell(),
                dst,
                off,
                size,
                c,
                aa,
                d,
                band.width as i32,
                stride,
            )?;
            gb.skip(ret as usize);
        }
        Ok(())
    }

    /// `pixlet_decode_frame`.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        // AVPacket.size is `int` upstream.
        if data.len() > i32::MAX as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = ByteCtx::new(data);

        let pktsize = gb.get_be32();
        // pktsize <= 44 + (NB_LEVELS * 8 + 6) * 3 ||
        // pktsize - 4 > bytestream2_get_bytes_left(&ctx->gb)
        if pktsize <= 44 + ((NB_LEVELS * 8 + 6) * 3) as u32
            || u64::from(pktsize - 4) > gb.bytes_left() as u64
        {
            return Err(AVERROR_INVALIDDATA);
        }

        // version != 1 only calls avpriv_request_sample() upstream.
        let _version = gb.get_le32();

        gb.skip(4);
        if gb.get_be32() != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(4);

        let width = gb.get_be32() as i32;
        let height = gb.get_be32() as i32;

        // width > INT_MAX - (1U << (NB_LEVELS + 1)): the C comparison is
        // unsigned, so values that wrap negative are rejected as well.
        let max_dim = (i32::MAX as u32) - (1 << (NB_LEVELS + 1));
        if (width as u32) > max_dim || (height as u32) > max_dim {
            return Err(AVERROR_INVALIDDATA);
        }

        let w = (width + ((1 << (NB_LEVELS + 1)) - 1)) & !((1 << (NB_LEVELS + 1)) - 1);
        let h = (height + ((1 << (NB_LEVELS + 1)) - 1)) & !((1 << (NB_LEVELS + 1)) - 1);

        let levels = gb.get_be32() as i32;
        self.ctx.levels = levels;
        if levels != NB_LEVELS as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let depth = gb.get_be32();
        if !(8..=15).contains(&depth) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ctx.build_luma_lut(depth as i32);

        // ff_set_dimensions(avctx, w, h)
        if !dimensions_ok(w, h) {
            return Err(AVERROR_EINVAL);
        }

        if self.ctx.w != w || self.ctx.h != h {
            self.ctx.w = w;
            self.ctx.h = h;
            if let Err(e) = self.ctx.init_decoder() {
                self.ctx.filter = [Vec::new(), Vec::new()];
                self.ctx.prediction = Vec::new();
                self.ctx.w = 0;
                self.ctx.h = 0;
                return Err(e);
            }
        }

        gb.skip(8);

        let wu = w as usize;
        let hu = h as usize;
        let mut planes: [Vec<i16>; 3] = [
            alloc_i16(wu * hu)?,
            alloc_i16((wu >> 1) * (hu >> 1))?,
            alloc_i16((wu >> 1) * (hu >> 1))?,
        ];

        for plane in 0..3 {
            self.decode_plane(plane, data, &mut gb, &mut planes)?;
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P16LE;
        frame.width = width;
        frame.height = height;

        for plane in 0..3usize {
            let shift = usize::from(plane > 0);
            let pw = wu >> shift;
            let ph = hu >> shift;
            let bytes = if plane == 0 {
                postprocess_luma(&planes[plane], pw, ph, pw, self.ctx.depth, &self.ctx.lut)?
            } else {
                postprocess_chroma(&planes[plane], pw, ph, pw, self.ctx.depth)?
            };
            frame.buf[plane] = Some(AVBuffer::from_arc(Arc::new(bytes)));
            frame.linesize[plane] = (pw * 2) as i32;
        }

        Ok(frame)
    }
}

/// `av_image_check_size2` as called by `ff_set_dimensions` with
/// `pix_fmt = AV_PIX_FMT_NONE` (stride = 8*w + 128*8).
fn dimensions_ok(w: i32, h: i32) -> bool {
    if w <= 0 || h <= 0 {
        return false;
    }
    // i128 keeps the comparison exact where the C unsigned-long-long
    // product can wrap.
    let stride: i128 = 8 * i128::from(w) + 128 * 8;
    stride < i128::from(i32::MAX) && stride * (i128::from(h) + 128) < i128::from(i32::MAX)
}

impl Decoder for PixletDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // pixlet_init: avctx->pix_fmt = YUV420P16, color_range = JPEG.
        // Extradata is never read by pixlet.c.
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
                let frame = self.decode_frame(pkt.data())?;
                self.queue.push_back(frame);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PIXLET
    }

    fn name(&self) -> &'static str {
        "pixlet"
    }
}

/// Convenience one-shot decode of a single Pixlet packet.
pub fn decode_pixlet(data: &[u8]) -> Result<AVFrame, i32> {
    let mut dec = PixletDecoder::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PIXLET);
    dec.open(&par)?;
    dec.send_packet(Some(&AVPacket::new(data)))?;
    dec.receive_frame()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clz_and_zero_extend() {
        assert_eq!(ff_clz(0), 32);
        assert_eq!(ff_clz(1), 31);
        assert_eq!(ff_clz(0x8000_0000), 0);
        assert_eq!(ff_clz(3), 30);
        assert_eq!(av_zero_extend(16383, 0), 0);
        assert_eq!(av_zero_extend(16383, 4), 15);
        assert_eq!(av_zero_extend(16383, 14), 16383);
        assert_eq!(av_zero_extend(0xFFFF_FFFF, 32), 0xFFFF_FFFF);
    }

    #[test]
    fn clip_helpers() {
        assert_eq!(av_clip_int16(0), 0);
        assert_eq!(av_clip_int16(32767), 32767);
        assert_eq!(av_clip_int16(32768), 32767);
        assert_eq!(av_clip_int16(-32768), -32768);
        assert_eq!(av_clip_int16(-32769), -32768);
        assert_eq!(av_clip_int16(i32::MAX), 32767);
        assert_eq!(av_clip_int16(i32::MIN), -32768);
        assert_eq!(av_clip_uintp2(0, 10), 0);
        assert_eq!(av_clip_uintp2(1023, 10), 1023);
        assert_eq!(av_clip_uintp2(1024, 10), 1023);
        assert_eq!(av_clip_uintp2(-1, 10), 0);
        assert_eq!(av_clip_uintp2(-1024, 10), 0);
    }

    #[test]
    fn unary_reads_prefix_ones() {
        // 0b1011_1000: 1,0,1,1,1,0,0,0
        let data = [0b1011_1000u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(get_unary(&mut gb, 0, 8), 1); // "10"
        assert_eq!(get_unary(&mut gb, 0, 8), 3); // "1110"
        assert_eq!(get_unary(&mut gb, 0, 3), 0); // "0"
    }

    #[test]
    fn filterfn_is_deterministic_and_bounded() {
        let mut dest = vec![100i16, -200, 300, -400, 500, -600, 700, -800];
        let mut tmp = vec![0i16; 8 + 16];
        filterfn(&mut dest, &mut tmp, 8, 1i64 << 32);
        // Same call on a fresh scratch buffer gives the same result.
        let mut dest2 = vec![100i16, -200, 300, -400, 500, -600, 700, -800];
        let mut tmp2 = vec![0i16; 8 + 16];
        filterfn(&mut dest2, &mut tmp2, 8, 1i64 << 32);
        assert_eq!(dest, dest2);
    }

    #[test]
    fn lowpass_prediction_prefix_sum() {
        let mut dst = vec![1i16, 2, 3, 4, 5, 6];
        let mut pred = vec![0i16; 3];
        lowpass_prediction(&mut dst, &mut pred, 3, 2, 3);
        // Row 0: 1, 3, 6; pred = [1, 2, 3].
        // Row 1: 4+1=5, 5+2=7 -> += 5 -> 12, 6+3=9 -> += 12 -> 21.
        assert_eq!(dst, vec![1, 3, 6, 5, 12, 21]);
    }

    #[test]
    fn byte_ctx_checked_reads() {
        let mut gb = ByteCtx::new(&[0x12, 0x34]);
        assert_eq!(gb.get_be16(), 0x1234);
        assert_eq!(gb.bytes_left(), 0);
        // Short read returns 0 and clamps to the end.
        assert_eq!(gb.get_be32(), 0);
        assert_eq!(gb.bytes_left(), 0);
        assert_eq!(gb.tell(), 2);
        let mut gb = ByteCtx::new(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(gb.get_le32(), 0x0403_0201);
        assert_eq!(gb.get_be32(), 0x0506_0708);
    }
}
