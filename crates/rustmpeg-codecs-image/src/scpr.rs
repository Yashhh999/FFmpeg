//! ScreenPressor decoder - literal port of `libavcodec/scpr.c` plus the
//! `decode_run_i`/`decode_run_p` helpers from `scpr.h`.
//!
//! The codec is a context-adaptive range coder over 16x16 blocks with
//! per-context adaptive pixel models. Versions 1 and 2 share the models in
//! this file (they differ only in the range-coder variant: `decode0` vs
//! `decode`), while version 3 has its own model machinery in
//! [`crate::scpr3`] - matching upstream, where `scpr.c` `#include`s
//! `scpr3.c`.
//!
//! Pixel buffers keep the exact C layout (top-down memory, 32-bit pixels,
//! `linesize` in pixels), and the returned frame mirrors upstream's final
//! `data += linesize * (height - 1); linesize *= -1` flip.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SCPR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::frame_flag::KEY as AV_FRAME_FLAG_KEY;
use rustmpeg_util::{
    av_memcpy_backptr, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVBuffer, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;

use crate::scpr3::{
    decompress_i3, decompress_p3, FillModel3, MVModel3, OpModel3, PixelModel3,
    RunModel3, SxyModel3,
};

/// `TOP` (scpr.c).
pub(crate) const TOP: u32 = 0x0100_0000;
/// `BOT` (scpr.c).
pub(crate) const BOT: u32 = 0x0001_0000;

/// `STRIDE_ALIGN` of the oracle build (AVX-512 capable x86-64).
const STRIDE_ALIGN: usize = 64;

/// `AV_PIX_FMT_RGB0` (libavutil/pixfmt.h).
pub const AV_PIX_FMT_RGB0: i32 = 119;
/// `AV_PIX_FMT_BGR0`.
pub const AV_PIX_FMT_BGR0: i32 = 121;

/// `GetByteContext` with bytestream2 semantics: checked reads clamp at the
/// end (returning 0 without advancing), `*u` reads are unchecked, and `skip`
/// clamps.
pub struct ByteCtx<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCtx<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[inline]
    pub fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }

    #[inline]
    pub fn peek_byte(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }

    /// `bytestream2_get_byteu`.
    #[inline]
    pub fn get_byteu(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos = (self.pos + 1).min(self.buf.len());
        b
    }

    /// `bytestream2_get_byte`.
    #[inline]
    pub fn get_byte(&mut self) -> u8 {
        if self.bytes_left() < 1 {
            return 0;
        }
        self.get_byteu()
    }

    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        if self.bytes_left() < N {
            return None;
        }
        let a: [u8; N] = self.buf[self.pos..self.pos + N].try_into().unwrap();
        self.pos += N;
        Some(a)
    }

    /// `bytestream2_get_le16`.
    pub fn get_le16(&mut self) -> u16 {
        self.take::<2>().map_or(0, u16::from_le_bytes)
    }

    /// `bytestream2_get_le24`.
    pub fn get_le24(&mut self) -> u32 {
        self.take::<3>().map_or(0, |a| {
            u32::from(a[0]) | (u32::from(a[1]) << 8) | (u32::from(a[2]) << 16)
        })
    }

    /// `bytestream2_get_le32`.
    pub fn get_le32(&mut self) -> u32 {
        self.take::<4>().map_or(0, u32::from_le_bytes)
    }

    /// `bytestream2_get_be32`.
    pub fn get_be32(&mut self) -> u32 {
        self.take::<4>().map_or(0, u32::from_be_bytes)
    }
}

/// `RangeCoder` (scpr.h).
#[derive(Clone, Copy, Debug, Default)]
pub struct RangeCoder {
    pub code: u32,
    pub range: u32,
    pub code1: u32,
}

/// `PixelModel` (scpr.h).
#[derive(Clone)]
pub struct PixelModel {
    freq: [u32; 256],
    lookup: [u32; 16],
    total_freq: u32,
}

impl Default for PixelModel {
    fn default() -> Self {
        Self {
            freq: [0; 256],
            lookup: [0; 16],
            total_freq: 0,
        }
    }
}

/// `SCPRContext` (scpr.h) - the persistent decoder state.
pub struct ScprContext {
    version: i32,
    pub(crate) width: i32,
    pub(crate) height: i32,
    /// Line size in 32-bit pixels.
    pub(crate) linesize: i32,
    pub(crate) bits_per_coded_sample: i32,
    /// `last_frame`/`current_frame` pixel planes (one plane, 32-bit pixels).
    pub(crate) last: Vec<u32>,
    pub(crate) cur: Vec<u32>,
    pub(crate) rc: RangeCoder,
    pixel_model: Box<[PixelModel]>,
    op_model: [[u32; 7]; 6],
    run_model: [[u32; 257]; 6],
    range_model: [u32; 257],
    count_model: [u32; 257],
    fill_model: [u32; 6],
    sxy_model: [[u32; 17]; 4],
    mv_model: [[u32; 513]; 2],
    pub(crate) nbx: u32,
    pub(crate) nby: u32,
    pub(crate) nbcount: u32,
    pub(crate) blocks: Vec<u32>,
    cbits: u32,
    cxshift: i32,

    // scpr3.c models (flattened [3][4096] like the C arrays).
    pub(crate) pixel_model3: Box<[PixelModel3]>,
    pub(crate) run_model3: [RunModel3; 6],
    pub(crate) range_model3: RunModel3,
    pub(crate) count_model3: RunModel3,
    pub(crate) fill_model3: FillModel3,
    pub(crate) sxy_model3: [SxyModel3; 4],
    pub(crate) mv_model3: [MVModel3; 2],
    pub(crate) op_model3: [OpModel3; 6],
}

impl ScprContext {
    fn new(width: i32, height: i32, bits_per_coded_sample: i32) -> Self {
        let nbx = ((width as u32) + 15) / 16;
        let nby = ((height as u32) + 15) / 16;
        let stride_bytes = ((width as usize * 4) + STRIDE_ALIGN - 1) & !(STRIDE_ALIGN - 1);
        let stride = stride_bytes / 4;
        Self {
            version: 0,
            width,
            height,
            linesize: stride as i32,
            bits_per_coded_sample,
            last: vec![0u32; stride * height as usize],
            cur: vec![0u32; stride * height as usize],
            rc: RangeCoder::default(),
            pixel_model: vec![PixelModel::default(); 3 * 4096].into_boxed_slice(),
            op_model: [[0; 7]; 6],
            run_model: [[0; 257]; 6],
            range_model: [0; 257],
            count_model: [0; 257],
            fill_model: [0; 6],
            sxy_model: [[0; 17]; 4],
            mv_model: [[0; 513]; 2],
            nbx,
            nby,
            nbcount: nbx * nby,
            blocks: vec![0; (nbx * nby) as usize],
            cbits: if bits_per_coded_sample == 16 { 0x1F } else { 0xFF },
            cxshift: if bits_per_coded_sample == 16 { 0 } else { 2 },
            pixel_model3: vec![PixelModel3::default(); 3 * 4096].into_boxed_slice(),
            run_model3: std::array::from_fn(|_| RunModel3::default()),
            range_model3: RunModel3::default(),
            count_model3: RunModel3::default(),
            fill_model3: FillModel3::default(),
            sxy_model3: std::array::from_fn(|_| SxyModel3::default()),
            mv_model3: std::array::from_fn(|_| MVModel3::default()),
            op_model3: std::array::from_fn(|_| OpModel3::default()),
        }
    }

    /// `s->pixel_model[comp][idx]`.
    pub(crate) fn pixel_model(&mut self, comp: usize, idx: usize) -> &mut PixelModel {
        &mut self.pixel_model[comp * 4096 + idx]
    }

}

// ---------------------------------------------------------------- v1/v2

fn init_rangecoder(rc: &mut RangeCoder, gb: &mut ByteCtx<'_>) {
    rc.code1 = 0;
    rc.range = 0xFFFF_FFFF;
    rc.code = gb.get_be32();
}

fn reinit_tables(s: &mut ScprContext) {
    for j in 0..4096 {
        for comp in 0..3 {
            let m = s.pixel_model(comp, j);
            if m.total_freq != 256 {
                m.freq = [1; 256];
                m.lookup = [16; 16];
                m.total_freq = 256;
            }
        }
    }

    for j in 0..6 {
        s.run_model[j] = [1; 257];
        s.run_model[j][256] = 256;
    }

    for j in 0..6 {
        s.op_model[j] = [1; 7];
        s.op_model[j][6] = 6;
    }

    for i in 0..256 {
        s.range_model[i] = 1;
        s.count_model[i] = 1;
    }
    s.range_model[256] = 256;
    s.count_model[256] = 256;

    for i in 0..5 {
        s.fill_model[i] = 1;
    }
    s.fill_model[5] = 5;

    for j in 0..4 {
        s.sxy_model[j] = [1; 17];
        s.sxy_model[j][16] = 16;
    }

    for i in 0..512 {
        s.mv_model[0][i] = 1;
        s.mv_model[1][i] = 1;
    }
    s.mv_model[0][512] = 512;
    s.mv_model[1][512] = 512;
}

fn decode(
    gb: &mut ByteCtx<'_>,
    rc: &mut RangeCoder,
    cum_freq: u32,
    freq: u32,
    _total_freq: u32,
) -> i32 {
    rc.code = rc.code.wrapping_sub(cum_freq.wrapping_mul(rc.range));
    rc.range = rc.range.wrapping_mul(freq);

    while rc.range < TOP && gb.bytes_left() > 0 {
        let byte = gb.get_byteu();
        rc.code = (rc.code << 8) | u32::from(byte);
        rc.range <<= 8;
    }

    0
}

fn get_freq(rc: &mut RangeCoder, total_freq: u32, freq: &mut u32) -> i32 {
    if total_freq == 0 {
        return AVERROR_INVALIDDATA;
    }

    rc.range /= total_freq;

    if rc.range == 0 {
        return AVERROR_INVALIDDATA;
    }

    *freq = rc.code / rc.range;

    0
}

fn decode0(
    gb: &mut ByteCtx<'_>,
    rc: &mut RangeCoder,
    cum_freq: u32,
    freq: u32,
    total_freq: u32,
) -> i32 {
    if total_freq == 0 {
        return AVERROR_INVALIDDATA;
    }

    let t = (u64::from(rc.range) * u64::from(cum_freq) / u64::from(total_freq)) as u32;

    rc.code1 = rc.code1.wrapping_add(t).wrapping_add(1);
    rc.range = ((u64::from(rc.range) * u64::from(freq.wrapping_add(cum_freq))
        / u64::from(total_freq)) as u32)
        .wrapping_sub(t.wrapping_add(1));

    while rc.range < TOP && gb.bytes_left() > 0 {
        let byte = gb.get_byteu();
        rc.code = (rc.code << 8) | u32::from(byte);
        rc.code1 <<= 8;
        rc.range <<= 8;
    }

    0
}

fn get_freq0(rc: &mut RangeCoder, total_freq: u32, freq: &mut u32) -> i32 {
    if rc.range == 0 {
        return AVERROR_INVALIDDATA;
    }

    *freq = (u64::from(total_freq) * u64::from(rc.code.wrapping_sub(rc.code1))
        / u64::from(rc.range)) as u32;

    0
}

/// Dispatch mirroring `s->get_freq` (`decode0` unless version 2).
fn get_freq_dispatch(version: i32, rc: &mut RangeCoder, total: u32, freq: &mut u32) -> i32 {
    if version == 2 {
        get_freq(rc, total, freq)
    } else {
        get_freq0(rc, total, freq)
    }
}

fn decode_dispatch(
    version: i32,
    gb: &mut ByteCtx<'_>,
    rc: &mut RangeCoder,
    cum_freq: u32,
    freq: u32,
    total: u32,
) -> i32 {
    if version == 2 {
        decode(gb, rc, cum_freq, freq, total)
    } else {
        decode0(gb, rc, cum_freq, freq, total)
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_value(
    version: i32,
    gb: &mut ByteCtx<'_>,
    rc: &mut RangeCoder,
    cnt: &mut [u32],
    maxc: u32,
    step: u32,
    rval: &mut u32,
) -> i32 {
    let mut totfr = cnt[maxc as usize];
    let mut value = 0u32;
    let mut c = 0u32;
    let mut cumfr = 0u32;
    let mut cnt_c = 0u32;

    let ret = get_freq_dispatch(version, rc, totfr, &mut value);
    if ret < 0 {
        return ret;
    }

    while c < maxc {
        cnt_c = cnt[c as usize];
        if value >= cumfr + cnt_c {
            cumfr += cnt_c;
        } else {
            break;
        }
        c += 1;
    }

    if c >= maxc {
        return AVERROR_INVALIDDATA;
    }

    let ret = decode_dispatch(version, gb, rc, cumfr, cnt_c, totfr);
    if ret < 0 {
        return ret;
    }

    cnt[c as usize] = cnt_c + step;
    totfr += step;
    if totfr > BOT {
        totfr = 0;
        for i in 0..maxc as usize {
            let nc = (cnt[i] >> 1) + 1;
            cnt[i] = nc;
            totfr += nc;
        }
    }

    cnt[maxc as usize] = totfr;
    *rval = c;

    0
}

fn decode_unit(
    version: i32,
    gb: &mut ByteCtx<'_>,
    rc: &mut RangeCoder,
    pixel: &mut PixelModel,
    step: u32,
    cbits: u32,
    rval: &mut u32,
) -> i32 {
    let mut totfr = pixel.total_freq;
    let mut value = 0u32;
    let mut x = 0usize;
    let mut cumfr = 0u32;
    let mut cnt_x = 0u32;

    let ret = get_freq_dispatch(version, rc, totfr, &mut value);
    if ret < 0 {
        return ret;
    }

    while x < 16 {
        cnt_x = pixel.lookup[x];
        if value >= cumfr + cnt_x {
            cumfr += cnt_x;
        } else {
            break;
        }
        x += 1;
    }

    let mut c = x * 16;
    let mut cnt_c = 0u32;
    while c < 256 {
        cnt_c = pixel.freq[c];
        if value >= cumfr + cnt_c {
            cumfr += cnt_c;
        } else {
            break;
        }
        c += 1;
    }
    if x >= 16 || c >= 256 {
        return AVERROR_INVALIDDATA;
    }

    let ret = decode_dispatch(version, gb, rc, cumfr, cnt_c, totfr);
    if ret < 0 {
        return ret;
    }

    pixel.freq[c] = cnt_c + step;
    pixel.lookup[x] = cnt_x + step;
    totfr += step;
    if totfr > BOT {
        totfr = 0;
        for i in 0..256 {
            let nc = (pixel.freq[i] >> 1) + 1;
            pixel.freq[i] = nc;
            totfr += nc;
        }
        for i in 0..16 {
            let mut sum = 0u32;
            let i16_17 = i << 4;
            for j in 0..16 {
                sum += pixel.freq[i16_17 + j];
            }
            pixel.lookup[i] = sum;
        }
    }
    pixel.total_freq = totfr;

    *rval = c as u32 & cbits;

    0
}

fn decode_units(
    s: &mut ScprContext,
    gb: &mut ByteCtx<'_>,
    r: &mut u32,
    g: &mut u32,
    b: &mut u32,
    cx: &mut i32,
    cx1: &mut i32,
) -> i32 {
    let cxshift = s.cxshift;
    let version = s.version;
    let cbits = s.cbits;

    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit(
        version,
        gb,
        &mut s.rc,
        &mut s.pixel_model[0 * 4096 + idx],
        400,
        cbits,
        r,
    );
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*r >> cxshift) as i32;

    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit(
        version,
        gb,
        &mut s.rc,
        &mut s.pixel_model[1 * 4096 + idx],
        400,
        cbits,
        g,
    );
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*g >> cxshift) as i32;

    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit(
        version,
        gb,
        &mut s.rc,
        &mut s.pixel_model[2 * 4096 + idx],
        400,
        cbits,
        b,
    );
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*b >> cxshift) as i32;

    0
}

/// `decode_run_p()` (scpr.h).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_run_p(
    width: i32,
    height: i32,
    bits_per_coded_sample: i32,
    ptype: u32,
    mut run: i32,
    x: i32,
    _y: i32,
    mut clr: u32,
    dst: &mut [u32],
    prev: &[u32],
    linesize: i32,
    plinesize: i32,
    bx: &mut u32,
    by: &mut u32,
    backstep: u32,
    sx1: i32,
    sx2: i32,
    cx: &mut i32,
    cx1: &mut i32,
) -> i32 {
    let get = |buf: &[u32], idx: usize| -> u32 { buf.get(idx).copied().unwrap_or(0) };
    match ptype {
        0 => {
            while run > 0 {
                run -= 1;
                if *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let idx = *by as usize * linesize as usize + *bx as usize;
                if idx >= dst.len() {
                    return AVERROR_INVALIDDATA;
                }
                dst[idx] = clr;
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        1 => {
            while run > 0 {
                run -= 1;
                let z = if *bx == 0 {
                    if *by < 1 {
                        return AVERROR_INVALIDDATA;
                    }
                    backstep
                } else {
                    0
                };
                if *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let src = (*by as usize * linesize as usize + *bx as usize) as i64
                    - 1
                    - i64::from(z);
                let idx = *by as usize * linesize as usize + *bx as usize;
                if idx >= dst.len() || src < 0 {
                    return AVERROR_INVALIDDATA;
                }
                clr = get(dst, src as usize);
                dst[idx] = clr;
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        2 => {
            while run > 0 {
                run -= 1;
                if *by < 1 || *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let src = (*by as usize - 1) * linesize as usize + *bx as usize;
                let idx = *by as usize * linesize as usize + *bx as usize;
                if idx >= dst.len() {
                    return AVERROR_INVALIDDATA;
                }
                clr = get(dst, src);
                dst[idx] = clr;
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        3 => {
            while run > 0 {
                run -= 1;
                if *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let src = *by as usize * plinesize as usize + *bx as usize;
                let idx = *by as usize * linesize as usize + *bx as usize;
                if idx >= dst.len() {
                    return AVERROR_INVALIDDATA;
                }
                clr = get(prev, src);
                dst[idx] = clr;
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        4 => {
            while run > 0 {
                run -= 1;
                if *by < 1 || *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let z = if *bx == 0 {
                    if *by < 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    backstep
                } else {
                    0
                };
                let p0 = (*by as usize - 1) * linesize as usize + *bx as usize;
                let p1 = (*by as usize * linesize as usize + *bx as usize) as i64
                    - 1
                    - i64::from(z);
                let p2 = ((*by as usize - 1) * linesize as usize + *bx as usize) as i64
                    - 1
                    - i64::from(z);
                if p0 >= dst.len() || p1 < 0 || p2 < 0 || p2 as usize >= dst.len() {
                    return AVERROR_INVALIDDATA;
                }
                let p1 = p1 as usize;
                let p2 = p2 as usize;
                let ob = |i: usize, c: u32| -> i32 {
                    let w = dst.get(i).copied().unwrap_or(0);
                    ((w >> (8 * c)) & 0xFF) as i32
                };
                let r = ob(p0, 0) + ob(p1, 0) - ob(p2, 0);
                let g = ob(p0, 1) + ob(p1, 1) - ob(p2, 1);
                let b = ob(p0, 2) + ob(p1, 2) - ob(p2, 2);
                clr = (((b & 0xFF) as u32) << 16) + (((g & 0xFF) as u32) << 8) + ((r & 0xFF) as u32);
                let idx = *by as usize * linesize as usize + *bx as usize;
                dst[idx] = clr;
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        5 => {
            while run > 0 {
                run -= 1;
                if *by < 1 || *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let z = if *bx == 0 {
                    if *by < 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    backstep
                } else {
                    0
                };
                let src = ((*by as usize - 1) * linesize as usize + *bx as usize) as i64
                    - 1
                    - i64::from(z);
                let idx = *by as usize * linesize as usize + *bx as usize;
                if idx >= dst.len() || src < 0 {
                    return AVERROR_INVALIDDATA;
                }
                clr = get(dst, src as usize);
                dst[idx] = clr;
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        _ => {}
    }

    if bits_per_coded_sample == 16 {
        *cx1 = ((clr & 0x3F00) >> 2) as i32;
        *cx = ((clr & 0x3FFFFF) >> 16) as i32;
    } else {
        *cx1 = ((clr & 0xFC00) >> 4) as i32;
        *cx = ((clr & 0xFFFFFF) >> 18) as i32;
    }

    0
}

/// `decode_run_i()` (scpr.h).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_run_i(
    width: i32,
    height: i32,
    bits_per_coded_sample: i32,
    ptype: u32,
    mut run: i32,
    px: &mut i32,
    py: &mut i32,
    mut clr: u32,
    dst: &mut [u32],
    linesize: i32,
    plx: &mut u32,
    ply: &mut u32,
    backstep: u32,
    off: i32,
    cx: &mut i32,
    cx1: &mut i32,
) -> i32 {
    let mut x = *px;
    let mut y = *py;
    let mut lx = *plx;
    let mut ly = *ply;

    if y >= height {
        return AVERROR_INVALIDDATA;
    }

    let get = |buf: &[u32], idx: usize| -> u32 { buf.get(idx).copied().unwrap_or(0) };

    match ptype {
        0 => {
            while run > 0 {
                run -= 1;
                let idx = y as usize * linesize as usize + x as usize;
                if idx >= dst.len() {
                    return AVERROR_INVALIDDATA;
                }
                dst[idx] = clr;
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        1 => {
            while run > 0 {
                run -= 1;
                let src = ly as usize * linesize as usize + lx as usize;
                let idx = y as usize * linesize as usize + x as usize;
                if idx >= dst.len() {
                    return AVERROR_INVALIDDATA;
                }
                dst[idx] = get(dst, src);
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
            clr = get(dst, ly as usize * linesize as usize + lx as usize);
        }
        2 => {
            if y < 1 {
                return AVERROR_INVALIDDATA;
            }
            while run > 0 {
                run -= 1;
                let src = (y as usize * linesize as usize + x as usize) as i64 + off as i64 + 1;
                let idx = y as usize * linesize as usize + x as usize;
                if idx >= dst.len() || src < 0 {
                    return AVERROR_INVALIDDATA;
                }
                clr = get(dst, src as usize);
                dst[idx] = clr;
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        4 => {
            if y < 1 || (y == 1 && x == 0) {
                return AVERROR_INVALIDDATA;
            }
            while run > 0 {
                run -= 1;
                let off1 = (ly as usize * linesize as usize + lx as usize) * 4;
                let off2 = ((y as usize * linesize as usize + x as usize) as i64 + off as i64) * 4;
                let z: i64 = if x == 0 { i64::from(backstep) * 4 } else { 0 };
                if off2 < 0 || off1 >= dst.len() * 4 || off2 as usize >= dst.len() * 4 {
                    return AVERROR_INVALIDDATA;
                }
                let ob = |i: i64, c: i64| -> i32 {
                    let byte = i + c;
                    if byte < 0 {
                        return 0;
                    }
                    let w = dst.get(byte as usize / 4).copied().unwrap_or(0);
                    ((w >> (8 * ((byte as usize) % 4))) & 0xFF) as i32
                };
                let r = ob(off1 as i64, 0) + ob(off2, 4) - ob(off2 - z, 0);
                let g = ob(off1 as i64, 1) + ob(off2, 5) - ob(off2 - z, 1);
                let b = ob(off1 as i64, 2) + ob(off2, 6) - ob(off2 - z, 2);
                clr = (((b & 0xFF) as u32) << 16) + (((g & 0xFF) as u32) << 8) + ((r & 0xFF) as u32);
                let idx = y as usize * linesize as usize + x as usize;
                dst[idx] = clr;
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        5 => {
            if y < 1 || (y == 1 && x == 0) {
                return AVERROR_INVALIDDATA;
            }
            while run > 0 {
                run -= 1;
                let z: i64 = if x == 0 { i64::from(backstep) } else { 0 };
                let src = (y as usize * linesize as usize + x as usize) as i64 + off as i64 - z;
                let idx = y as usize * linesize as usize + x as usize;
                if idx >= dst.len() || src < 0 {
                    return AVERROR_INVALIDDATA;
                }
                clr = get(dst, src as usize);
                dst[idx] = clr;
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        _ => {}
    }

    *px = x;
    *py = y;
    *plx = lx;
    *ply = ly;

    if bits_per_coded_sample == 16 {
        *cx1 = ((clr & 0x3F00) >> 2) as i32;
        *cx = ((clr & 0x3FFFFF) >> 16) as i32;
    } else {
        *cx1 = ((clr & 0xFC00) >> 4) as i32;
        *cx = ((clr & 0xFFFFFF) >> 18) as i32;
    }

    0
}

// ------------------------------------------------------- frame decoding

fn decompress_i(s: &mut ScprContext, gb: &mut ByteCtx<'_>) -> i32 {
    let width = s.width;
    let height = s.height;
    let linesize = s.linesize;
    let backstep = linesize as u32 - width as u32;
    let version = s.version;
    let mut cx = 0i32;
    let mut cx1 = 0i32;
    let mut k = 0i32;
    let mut run = 0u32;
    let mut y = 0i32;
    let mut x = 0i32;
    let mut clr = 0u32;
    let mut lx = 0u32;
    let mut ly = 0u32;

    reinit_tables(s);
    gb.skip(2);
    init_rangecoder(&mut s.rc, gb);

    while k < width + 1 {
        let mut r = 0;
        let mut g = 0;
        let mut b = 0;
        let ret = decode_units(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
        if ret < 0 {
            return ret;
        }

        let ret = decode_value(
            version,
            gb,
            &mut s.rc,
            &mut s.run_model[0],
            256,
            400,
            &mut run,
        );
        if ret < 0 {
            return ret;
        }
        if run == 0 {
            return AVERROR_INVALIDDATA;
        }

        clr = (b << 16) + (g << 8) + r;
        k += run as i32;
        while run > 0 {
            run -= 1;
            if y >= height {
                return AVERROR_INVALIDDATA;
            }
            let idx = y as usize * linesize as usize + x as usize;
            if idx >= s.cur.len() {
                return AVERROR_INVALIDDATA;
            }
            s.cur[idx] = clr;
            lx = x as u32;
            ly = y as u32;
            x += 1;
            if x >= width {
                x = 0;
                y += 1;
            }
        }
    }
    let off = -linesize - 1;
    let mut ptype = 0u32;

    while x < width && y < height {
        let ret = decode_value(
            version,
            gb,
            &mut s.rc,
            &mut s.op_model[ptype as usize],
            6,
            1000,
            &mut ptype,
        );
        if ret < 0 {
            return ret;
        }
        if ptype == 0 {
            let mut r = 0;
            let mut g = 0;
            let mut b = 0;
            let ret = decode_units(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
            if ret < 0 {
                return ret;
            }
            clr = (b << 16) + (g << 8) + r;
        }
        if ptype > 5 {
            return AVERROR_INVALIDDATA;
        }
        let ret = decode_value(
            version,
            gb,
            &mut s.rc,
            &mut s.run_model[ptype as usize],
            256,
            400,
            &mut run,
        );
        if ret < 0 {
            return ret;
        }
        if run == 0 {
            return AVERROR_INVALIDDATA;
        }

        let bits = s.bits_per_coded_sample;
        let ret = decode_run_i(
            width,
            height,
            bits,
            ptype,
            run as i32,
            &mut x,
            &mut y,
            clr,
            &mut s.cur,
            linesize,
            &mut lx,
            &mut ly,
            backstep,
            off,
            &mut cx,
            &mut cx1,
        );
        if ret < 0 {
            return ret;
        }
    }

    0
}

fn decompress_p(s: &mut ScprContext, gb: &mut ByteCtx<'_>) -> i32 {
    let width = s.width;
    let height = s.height;
    let linesize = s.linesize;
    let backstep = linesize - width;
    let version = s.version;
    let mut min = 0u32;
    let mut max = 0u32;
    let mut temp = 0u32;
    let mut cx = 0i32;
    let mut cx1 = 0i32;

    if gb.get_byte() == 0 {
        return 1;
    }
    gb.skip(1);
    init_rangecoder(&mut s.rc, gb);

    let mut ret = decode_value(
        version,
        gb,
        &mut s.rc,
        &mut s.range_model,
        256,
        1,
        &mut min,
    );
    ret |= decode_value(
        version,
        gb,
        &mut s.rc,
        &mut s.range_model,
        256,
        1,
        &mut temp,
    );
    if ret < 0 {
        return ret;
    }

    min += temp << 8;
    ret = decode_value(
        version,
        gb,
        &mut s.rc,
        &mut s.range_model,
        256,
        1,
        &mut max,
    );
    ret |= decode_value(
        version,
        gb,
        &mut s.rc,
        &mut s.range_model,
        256,
        1,
        &mut temp,
    );
    if ret < 0 {
        return ret;
    }

    max += temp << 8;
    if min > max || min >= s.nbcount {
        return AVERROR_INVALIDDATA;
    }

    s.blocks.iter_mut().for_each(|b| *b = 0);

    while min <= max {
        let mut fill = 0u32;
        let mut count = 0u32;

        let mut ret = decode_value(
            version,
            gb,
            &mut s.rc,
            &mut s.fill_model,
            5,
            10,
            &mut fill,
        );
        ret |= decode_value(
            version,
            gb,
            &mut s.rc,
            &mut s.count_model,
            256,
            20,
            &mut count,
        );
        if ret < 0 {
            return ret;
        }
        if count == 0 {
            return AVERROR_INVALIDDATA;
        }

        while min < s.nbcount && count > 0 {
            s.blocks[min as usize] = fill;
            min += 1;
            count -= 1;
        }
    }

    s.cur.copy_from_slice(&s.last);

    for y in 0..s.nby as i32 {
        for x in 0..s.nbx as i32 {
            let mut sy1 = 0i32;
            let mut sy2 = 16i32;
            let mut sx1 = 0i32;
            let mut sx2 = 16i32;

            let blk = s.blocks[y as usize * s.nbx as usize + x as usize];
            if blk == 0 {
                continue;
            }

            if (blk.wrapping_sub(1) & 1) > 0 {
                let (mut vx1, mut vy1, mut vx2, mut vy2) = (0u32, 0u32, 0u32, 0u32);
                let mut ret = decode_value(
                    version,
                    gb,
                    &mut s.rc,
                    &mut s.sxy_model[0],
                    16,
                    100,
                    &mut vx1,
                );
                ret |= decode_value(
                    version,
                    gb,
                    &mut s.rc,
                    &mut s.sxy_model[1],
                    16,
                    100,
                    &mut vy1,
                );
                ret |= decode_value(
                    version,
                    gb,
                    &mut s.rc,
                    &mut s.sxy_model[2],
                    16,
                    100,
                    &mut vx2,
                );
                ret |= decode_value(
                    version,
                    gb,
                    &mut s.rc,
                    &mut s.sxy_model[3],
                    16,
                    100,
                    &mut vy2,
                );
                if ret < 0 {
                    return ret;
                }
                sx1 = vx1 as i32;
                sy1 = vy1 as i32;
                sx2 = vx2 as i32;
                sy2 = vy2 as i32;

                sx2 += 1;
                sy2 += 1;
            }
            if (blk.wrapping_sub(1) & 2) > 0 {
                let by = y * 16;
                let bx = x * 16;
                let mut mvx = 0u32;
                let mut mvy = 0u32;

                let mut ret = decode_value(
                    version,
                    gb,
                    &mut s.rc,
                    &mut s.mv_model[0],
                    512,
                    100,
                    &mut mvx,
                );
                ret |= decode_value(
                    version,
                    gb,
                    &mut s.rc,
                    &mut s.mv_model[1],
                    512,
                    100,
                    &mut mvy,
                );
                if ret < 0 {
                    return ret;
                }

                let mvx = mvx as i32 - 256;
                let mvy = mvy as i32 - 256;

                if by + mvy + sy1 < 0
                    || bx + mvx + sx1 < 0
                    || by + mvy + sy1 >= height
                    || bx + mvx + sx1 >= width
                {
                    return AVERROR_INVALIDDATA;
                }

                let mut i = 0i32;
                while i < sy2 - sy1 && (by + sy1 + i) < height && (by + mvy + sy1 + i) < height {
                    let mut j = 0i32;
                    while j < sx2 - sx1 && (bx + sx1 + j) < width && (bx + mvx + sx1 + j) < width
                    {
                        let di =
                            (by + i + sy1) as usize * linesize as usize + (bx + sx1 + j) as usize;
                        let si = (by + mvy + sy1 + i) as usize * linesize as usize
                            + (bx + sx1 + mvx + j) as usize;
                        let v = s.last.get(si).copied().unwrap_or(0);
                        if di >= s.cur.len() {
                            return AVERROR_INVALIDDATA;
                        }
                        s.cur[di] = v;
                        j += 1;
                    }
                    i += 1;
                }
            } else {
                let mut run = 0u32;
                let mut bx = (x * 16 + sx1) as u32;
                let mut by = (y * 16 + sy1) as u32;
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut clr = 0u32;
                let mut ptype = 0u32;

                if bx as i32 >= width {
                    return AVERROR_INVALIDDATA;
                }

                while (by as i32) < y * 16 + sy2 && (by as i32) < height {
                    let ret = decode_value(
                        version,
                        gb,
                        &mut s.rc,
                        &mut s.op_model[ptype as usize],
                        6,
                        1000,
                        &mut ptype,
                    );
                    if ret < 0 {
                        return ret;
                    }
                    if ptype == 0 {
                        let ret = decode_units(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
                        if ret < 0 {
                            return ret;
                        }
                        clr = (b << 16) + (g << 8) + r;
                    }
                    if ptype > 5 {
                        return AVERROR_INVALIDDATA;
                    }
                    let ret = decode_value(
                        version,
                        gb,
                        &mut s.rc,
                        &mut s.run_model[ptype as usize],
                        256,
                        400,
                        &mut run,
                    );
                    if ret < 0 {
                        return ret;
                    }
                    if run == 0 {
                        return AVERROR_INVALIDDATA;
                    }

                    let bits = s.bits_per_coded_sample;
                    let ret = decode_run_p(
                        width,
                        height,
                        bits,
                        ptype,
                        run as i32,
                        x,
                        y,
                        clr,
                        &mut s.cur,
                        &s.last,
                        linesize,
                        linesize,
                        &mut bx,
                        &mut by,
                        backstep as u32,
                        sx1,
                        sx2,
                        &mut cx,
                        &mut cx1,
                    );
                    if ret < 0 {
                        return ret;
                    }
                }
            }
        }
    }

    0
}

impl ScprContext {
    /// `decode_frame()` body: decode one packet into `cur`. Returns
    /// `Ok(Some(pict_type))` when a frame is emitted, `Ok(None)` for a skip
    /// packet.
    fn decode_packet(&mut self, data: &[u8]) -> Result<Option<i32>, i32> {
        let mut gb = ByteCtx::new(data);

        let type_ = gb.peek_byte();
        let mut key = true;

        let ret;
        if type_ == 2 {
            self.version = 1;
            ret = decompress_i(self, &mut gb);
        } else if type_ == 18 {
            self.version = 2;
            ret = decompress_i(self, &mut gb);
        } else if type_ == 34 {
            self.version = 3;
            ret = decompress_i3(self, &mut gb);
        } else if type_ == 17 || type_ == 33 {
            if gb.bytes_left() < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip(1);
            let clr = if self.bits_per_coded_sample == 16 {
                let value = gb.get_le16();
                let r = u32::from(value & 31);
                let g = u32::from((value >> 5) & 31);
                let b = u32::from((value >> 10) & 31);
                (r << 16) + (g << 8) + b
            } else {
                gb.get_le24()
            };
            let stride = self.linesize as usize;
            let width = self.width as usize;
            let mut rowbuf = vec![0u8; width * 4];
            rowbuf[..4].copy_from_slice(&clr.to_le_bytes());
            av_memcpy_backptr(&mut rowbuf, 4, 4, width * 4 - 4);
            for y in 0..self.height as usize {
                let row = y * stride;
                if row + width > self.cur.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..width {
                    self.cur[row + i] =
                        u32::from_le_bytes(rowbuf[i * 4..i * 4 + 4].try_into().unwrap());
                }
            }
            ret = 0;
        } else if type_ == 0 || type_ == 1 {
            key = false;
            if self.version == 1 || self.version == 2 {
                ret = decompress_p(self, &mut gb);
            } else {
                ret = decompress_p3(self, &mut gb);
            }
            if ret == 1 {
                return Ok(None);
            }
        } else {
            return Err(AVERROR_PATCHWELCOME);
        }

        if ret < 0 {
            return Err(ret);
        }

        if gb.bytes_left() > 5 {
            return Err(AVERROR_INVALIDDATA);
        }

        Ok(Some(if key { 1 } else { 2 }))
    }
}

/// `ScreenPressor` decoder.
pub struct ScprDecoder {
    ctx: Option<ScprContext>,
    width: i32,
    height: i32,
    linesize: i32,
    bits_per_coded_sample: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for ScprDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ScprDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: None,
            width: 0,
            height: 0,
            linesize: 0,
            bits_per_coded_sample: 0,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

}

/// `decode_frame()`'s output stage: pack `cur` into an AVFrame, scale 16-bit
/// samples by 8 when needed, then apply the upstream vertical flip.
fn make_output_frame(
    ctx: &ScprContext,
    width: i32,
    height: i32,
    linesize: i32,
    bits_per_coded_sample: i32,
    pict_type: i32,
) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = if bits_per_coded_sample == 16 {
        AV_PIX_FMT_RGB0
    } else {
        AV_PIX_FMT_BGR0
    };
    f.width = width;
    f.height = height;
    let stride_bytes = linesize as usize * 4;

    let mut data = vec![0u8; stride_bytes * height as usize];
    for y in 0..height as usize {
        let src = &ctx.cur[y * linesize as usize..(y + 1) * linesize as usize];
        let dst = &mut data[y * stride_bytes..(y + 1) * stride_bytes];
        for (i, v) in src.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    if bits_per_coded_sample == 16 {
        // `scale up each sample by 8` - the aligned 64-bit path plus the
        // byte-wise tail, exactly as upstream.
        for y in 0..height as usize {
            let dst = &mut data[y * stride_bytes..(y + 1) * stride_bytes];
            for chunk in dst.chunks_exact_mut(8) {
                let v = u64::from_le_bytes(chunk.try_into().unwrap());
                let v = (v << 3) & 0xFCFC_FCFC_FCFC_FCFC;
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            let done = (width as usize >> 1) * 8;
            for b in &mut dst[done..] {
                *b <<= 3;
            }
        }
    }

    f.buf[0] = Some(AVBuffer::from_bytes(&data));
    f.linesize[0] = -(stride_bytes as i32);
    f.data_offset[0] = (height as usize - 1) * stride_bytes;
    f.pict_type = pict_type;
    f.flags = if pict_type == 1 { AV_FRAME_FLAG_KEY } else { 0 };
    f
}

impl Decoder for ScprDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let w = par.width;
        let h = par.height;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w > (1 << 16) || h > (1 << 16) || (w as i64) * (h as i64) > (1 << 28) {
            return Err(AVERROR_INVALIDDATA);
        }
        let bpc = par.bits_per_coded_sample;
        if bpc != 16 && bpc != 24 && bpc != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = w;
        self.height = h;
        self.bits_per_coded_sample = bpc;
        let ctx = ScprContext::new(w, h, bpc);
        self.linesize = (ctx.cur.len() / h as usize) as i32;
        self.ctx = Some(ctx);
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let (width, height, linesize, bpc) = (
                    self.width,
                    self.height,
                    self.linesize,
                    self.bits_per_coded_sample,
                );
                let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
                let pict = ctx.decode_packet(pkt.data())?;
                if let Some(pict_type) = pict {
                    // The frame is built from `current_frame` before the
                    // upstream FFSWAP(current_frame, last_frame).
                    let f = make_output_frame(ctx, width, height, linesize, bpc, pict_type);
                    std::mem::swap(&mut ctx.cur, &mut ctx.last);
                    self.queue.push_back(f);
                }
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SCPR
    }

    fn name(&self) -> &'static str {
        "scpr"
    }
}
