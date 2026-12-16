//! DPX decoder — port of `libavcodec/dpx.c` (header parse, stride
//! alignment detection, 8/10/12/16/32-bit unpack paths).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DPX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVRational, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
};
use std::collections::VecDeque;

struct Ctx {
    endian: i32, // 1 = BE (SDPX big-endian file), 0 = LE
    packing: i32,
    need_align: usize,
    stride: usize,
    components: usize,
    yuv: bool,
    unpadded_10bit: bool,
}

/// DPX decoder.
#[derive(Debug)]
pub struct DpxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for DpxDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

fn read32(d: &[u8], o: usize, be: bool) -> u32 {
    if be {
        u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
    } else {
        u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
    }
}
fn read16(d: &[u8], o: usize, be: bool) -> u16 {
    if be {
        u16::from_be_bytes([d[o], d[o + 1]])
    } else {
        u16::from_le_bytes([d[o], d[o + 1]])
    }
}

impl DpxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn read10in32(&self, buf: &mut usize, lbuf: &mut u32, n_datum: &mut i32, data: &[u8], be: bool, shift: i32, gray: bool) -> u16 {
        if *n_datum > 0 {
            *n_datum -= 1;
        } else {
            *lbuf = read32(data, *buf, be);
            *buf += 4;
            *n_datum = 2;
        }
        if gray {
            let temp = (*lbuf >> shift) & 0x3FF;
            *lbuf >>= 10;
            temp as u16
        } else {
            *lbuf = (*lbuf << 10) | ((*lbuf >> shift) & 0x3FFFFF);
            (*lbuf & 0x3FF) as u16
        }
    }

    fn read12in32(&self, buf: &mut usize, lbuf: &mut u32, n_datum: &mut i32, data: &[u8], be: bool) -> u16 {
        if *n_datum > 0 {
            *n_datum -= 1;
        } else {
            *lbuf = read32(data, *buf, be);
            *buf += 4;
            *n_datum = 7;
        }
        match *n_datum {
            7 => (*lbuf & 0xFFF) as u16,
            6 => ((*lbuf >> 12) & 0xFFF) as u16,
            5 => {
                let mut c = *lbuf >> 24;
                *lbuf = read32(data, *buf, be);
                *buf += 4;
                c |= *lbuf << 8;
                (c & 0xFFF) as u16
            }
            4 => ((*lbuf >> 4) & 0xFFF) as u16,
            3 => ((*lbuf >> 16) & 0xFFF) as u16,
            2 => {
                let mut c = *lbuf >> 28;
                *lbuf = read32(data, *buf, be);
                *buf += 4;
                c |= *lbuf << 4;
                (c & 0xFFF) as u16
            }
            1 => ((*lbuf >> 8) & 0xFFF) as u16,
            _ => (*lbuf >> 20) as u16,
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() <= 1634 {
            return Err(AVERROR_INVALIDDATA);
        }
        let be_magic = u32::from_be_bytes(data[0..4].try_into().unwrap());
        // upstream: magic_num==AV_RL32("SDPX") -> LE file (XPDS);
        // magic_num==AV_RB32("SDPX") -> BE file (SDPX)
        let endian = if be_magic == 0x5850_4453 {
            0
        } else if be_magic == 0x5344_5058 {
            1
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        let be = endian == 1;
        let offset = read32(data, 4, be) as usize;
        if data.len() <= offset {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = read32(data, 0x304, be) as usize;
        let h = read32(data, 0x308, be) as usize;
        let descriptor = data[0x320] as i32;
        let bits = data[0x323] as i32;
        let packing = read16(data, 0x324, be) as i32;
        let encoding = read16(data, 0x326, be) as i32;
        if encoding != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if bits > 31 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (components, yuv) = match descriptor {
            1 | 2 | 3 | 4 | 6 => (1usize, true),
            50 => (3, false),
            51 | 52 => (4, false),
            100 => (2, true),
            102 => (3, true),
            103 => (4, true),
            _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        };
        let mut stride = match bits {
            8 => w * components,
            10 => {
                ((w * components + 2) / 3) * 4
            }
            12 => {
                let mut s = w * components;
                if packing != 0 {
                    s *= 2;
                } else {
                    s *= 3;
                    if s % 8 != 0 {
                        s = (s / 8 + 1) * 8;
                    }
                    s /= 2;
                }
                s
            }
            16 => 2 * w * components,
            32 => 4 * w * components,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let creator = &data[160..160 + 100.min(data.len() - 160)];
        let input_dev = &data[1556..1556 + 32.min(data.len().saturating_sub(1556))];
        let starts = |b: &[u8], p: &[u8]| b.len() >= p.len() && &b[..p.len()] == p;
        let unpadded_10bit = (starts(input_dev, b"Scanity") || starts(creator, b"Lasergraphics Inc.")) && bits == 10;
        let mut need_align;
        let align4 = (stride + 3) / 4 * 4;
        if align4 * h + offset > data.len()
            && (!unpadded_10bit
                || (w * h * components + 2) / 3 * 4 + offset > data.len())
        {
            if stride * h + offset > data.len() || unpadded_10bit {
                return Err(AVERROR_INVALIDDATA);
            }
            need_align = 0;
        } else {
            need_align = align4 - stride;
            stride = align4;
        }
        let key = 1000 * descriptor + 10 * bits + endian;
        let pix_fmt: i32 = match key {
            1080 | 1081 | 2080 | 2081 | 3080 | 3081 | 4080 | 4081 | 6080 | 6081 => AV_PIX_FMT_GRAY8,
            6120 | 6121 => 61, // GRAY12LE
            1320 | 2320 | 3320 | 4320 | 6320 => 174,
            1321 | 2321 | 3321 | 4321 | 6321 => 175,
            50080 | 50081 => AV_PIX_FMT_RGB24,
            52080 | 52081 => AV_PIX_FMT_ABGR,
            51080 | 51081 => AV_PIX_FMT_RGBA,
            50100 | 50101 => AV_PIX_FMT_GBRP10,
            51100 | 51101 => AV_PIX_FMT_GBRAP10LE,
            50120 | 50121 => 76,
            51120 | 51121 => 112,
            6100 | 6101 => 60,
            6161 => 29, // GRAY16BE
            6160 => AV_PIX_FMT_GRAY16LE,
            50161 => 35, // RGB48BE
            50160 => AV_PIX_FMT_RGB48LE,
            51161 => 106,
            51160 => 107,
            50320 => 174,
            50321 => 175,
            51320 => 176,
            51321 => 177,
            100081 => AV_PIX_FMT_UYVY422,
            102081 => AV_PIX_FMT_YUV444P,
            103081 => AV_PIX_FMT_YUVA444P,
            _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        };
        let _ = &mut need_align;
        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut buf = offset;
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.flags |= 1;

        let setup_planes = |frame: &mut AVFrame, planes: &mut Vec<Vec<u8>>| {
            for p in 0..planes.len() {
                let pw = planes[p].len() / h.max(1);
                frame.linesize[p] = pw as i32;
            }
        };
        let _ = setup_planes;

        match bits {
            10 => {
                let nplanes = if components == 1 { 1 } else { components };
                let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h * 2]; components.max(1)];
                let shift = if components > 1 {
                    if packing == 1 { 22 } else { 20 }
                } else if packing == 1 {
                    2
                } else {
                    0
                };
                let mut lbuf: u32 = 0;
                let mut n_datum: i32 = 0;
                for row in 0..h {
                    for col in 0..w {
                        if components >= 3 {
                            let v = self.read10in32(&mut buf, &mut lbuf, &mut n_datum, data, be, shift, false);
                            let o = (row * w + col) * 2;
                            planes[2][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                        if components == 1 {
                            let v = self.read10in32(&mut buf, &mut lbuf, &mut n_datum, data, be, shift, true);
                            let o = (row * w + col) * 2;
                            planes[0][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        } else {
                            let v = self.read10in32(&mut buf, &mut lbuf, &mut n_datum, data, be, shift, false);
                            let o = (row * w + col) * 2;
                            planes[0][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                        if components >= 2 {
                            let v = self.read10in32(&mut buf, &mut lbuf, &mut n_datum, data, be, shift, false);
                            let o = (row * w + col) * 2;
                            planes[1][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                        if components == 4 {
                            let v = self.read10in32(&mut buf, &mut lbuf, &mut n_datum, data, be, shift, false);
                            let o = (row * w + col) * 2;
                            planes[3][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    if !unpadded_10bit {
                        n_datum = 0;
                    }
                }
                for p in 0..components {
                    frame.linesize[p] = (w * 2) as i32;
                    frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
                }
            }
            12 => {
                let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h * 2]; components.max(1)];
                let shift = if packing == 1 { 4 } else { 0 };
                let mut lbuf: u32 = 0;
                let mut n_datum: i32 = 0;
                for row in 0..h {
                    for col in 0..w {
                        let mut next = |sel: &mut Self, buf: &mut usize, lbuf: &mut u32, nd: &mut i32| -> u16 {
                            if packing != 0 {
                                let v = read16(data, *buf, be);
                                *buf += 2;
                                (v >> shift) & 0xFFF
                            } else {
                                sel.read12in32(buf, lbuf, nd, data, be)
                            }
                        };
                        if components >= 3 {
                            let v = next(self, &mut buf, &mut lbuf, &mut n_datum);
                            let o = (row * w + col) * 2;
                            planes[2][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                        {
                            let v = next(self, &mut buf, &mut lbuf, &mut n_datum);
                            let o = (row * w + col) * 2;
                            planes[0][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                        if components >= 2 {
                            let v = next(self, &mut buf, &mut lbuf, &mut n_datum);
                            let o = (row * w + col) * 2;
                            planes[1][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                        if components == 4 {
                            let v = next(self, &mut buf, &mut lbuf, &mut n_datum);
                            let o = (row * w + col) * 2;
                            planes[3][o..o + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    n_datum = 0;
                    buf += need_align;
                }
                for p in 0..components {
                    frame.linesize[p] = (w * 2) as i32;
                    frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
                }
            }
            32 => {
                if components == 1 {
                    let mut plane = vec![0u8; w * h * 4];
                    for row in 0..h {
                        plane[row * w * 4..row * w * 4 + w * 4]
                            .copy_from_slice(&data[buf + row * stride..buf + row * stride + w * 4]);
                    }
                    frame.linesize[0] = (w * 4) as i32;
                    frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
                } else {
                    let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h * 4]; 4];
                    for row in 0..h {
                        for col in 0..w {
                            let s = buf + (row * w + col) * 4 * components;
                            planes[2][(row * w + col) * 4..(row * w + col) * 4 + 4]
                                .copy_from_slice(&data[s..s + 4]);
                            planes[0][(row * w + col) * 4..(row * w + col) * 4 + 4]
                                .copy_from_slice(&data[s + 4..s + 8]);
                            planes[1][(row * w + col) * 4..(row * w + col) * 4 + 4]
                                .copy_from_slice(&data[s + 8..s + 12]);
                            if components == 4 {
                                planes[3][(row * w + col) * 4..(row * w + col) * 4 + 4]
                                    .copy_from_slice(&data[s + 12..s + 16]);
                            }
                        }
                    }
                    for p in 0..components {
                        frame.linesize[p] = (w * 4) as i32;
                        frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
                    }
                }
            }
            16 | 8 => {
                let elem_bytes = if bits == 16 { 2 } else { 1 };
                if pix_fmt == AV_PIX_FMT_YUV444P || pix_fmt == AV_PIX_FMT_YUVA444P {
                    let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h * elem_bytes]; 4];
                    let mut p = buf;
                    for row in 0..h {
                        for col in 0..w {
                            // UYV(A)444 stream order U,Y,V[,A] per element
                            for (plane_idx, _) in [(1usize, ()), (0, ()), (2, ()), (3, ())].iter().take(components) {
                                let _ = plane_idx;
                            }
                            planes[1][row * w * elem_bytes + col * elem_bytes] = data[p];
                            p += elem_bytes;
                            planes[0][row * w * elem_bytes + col * elem_bytes] = data[p];
                            p += elem_bytes;
                            planes[2][row * w * elem_bytes + col * elem_bytes] = data[p];
                            p += elem_bytes;
                            if pix_fmt == AV_PIX_FMT_YUVA444P {
                                planes[3][row * w * elem_bytes + col * elem_bytes] = data[p];
                                p += elem_bytes;
                            }
                        }
                    }
                    for pl in 0..components {
                        frame.linesize[pl] = (w * elem_bytes) as i32;
                        frame.buf[pl] = Some(AVBuffer::from_bytes(&planes[pl]));
                    }
                } else if components == 1 {
                    let mut plane = vec![0u8; w * h * elem_bytes];
                    for row in 0..h {
                        plane[row * w * elem_bytes..row * w * elem_bytes + w * elem_bytes]
                            .copy_from_slice(&data[buf + row * stride..buf + row * stride + w * elem_bytes]);
                    }
                    frame.linesize[0] = (w * elem_bytes) as i32;
                    frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
                } else {
                    // packed copy (RGB24/RGBA64 etc. byte-identical rows)
                    let rowlen = w * components * elem_bytes;
                    let mut plane = vec![0u8; rowlen * h];
                    for row in 0..h {
                        plane[row * rowlen..row * rowlen + rowlen]
                            .copy_from_slice(&data[buf + row * stride..buf + row * stride + rowlen]);
                    }
                    frame.linesize[0] = rowlen as i32;
                    frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        Ok(frame)
    }
}

impl Decoder for DpxDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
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
                let frame = self.decode_frame_inner(pkt.data())?;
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
        AV_CODEC_ID_DPX
    }

    fn name(&self) -> &'static str {
        "dpx"
    }
}

// ---------------------------------------------------------------------------
// DPX encoder (libavcodec/dpxenc.c)
// ---------------------------------------------------------------------------

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `HEADER_SIZE` (DPX Generic header).
const HEADER_SIZE: usize = 1664;
/// `LIBAVCODEC_IDENT` including its NUL, as the 9.1 oracle build reports it.
const LIBAVCODEC_IDENT: &[u8] = b"Lavc63.24.100\0";

/// Pixel-format values named in the shared pixfmt table but not exported
/// as constants (same numeric ABI values as upstream).
const AV_PIX_FMT_GBRP10BE: i32 = 74;
const AV_PIX_FMT_GBRP12BE: i32 = 134;
const AV_PIX_FMT_GBRP12LE: i32 = 135;
const AV_PIX_FMT_RGBA64LE: i32 = 105;

// `enum DPX_TRC` / `enum DPX_COL_SPEC` (dpx.h).
const DPX_TRC_UNSPECIFIED_VIDEO: u8 = 4;
const DPX_TRC_LINEAR: u8 = 2;
const DPX_TRC_SMPTE_170: u8 = 9;
const DPX_TRC_ITU_R_709_4: u8 = 6;
const DPX_TRC_ITU_R_624_4_PAL: u8 = 10;
const DPX_COL_SPEC_UNSPECIFIED_VIDEO: u8 = 4;
const DPX_COL_SPEC_SMPTE_170: u8 = 9;
const DPX_COL_SPEC_ITU_R_709_4: u8 = 6;
const DPX_COL_SPEC_ITU_R_624_4_PAL: u8 = 10;

fn ffalign(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

fn put16(be: bool, buf: &mut [u8], off: usize, value: u16) {
    let b = if be { value.to_be_bytes() } else { value.to_le_bytes() };
    buf[off..off + 2].copy_from_slice(&b);
}

fn put32(be: bool, buf: &mut [u8], off: usize, value: u32) {
    let b = if be { value.to_be_bytes() } else { value.to_le_bytes() };
    buf[off..off + 4].copy_from_slice(&b);
}

/// DPX encoder (`libavcodec/dpxenc.c`).
#[derive(Debug)]
pub struct DpxEncoder {
    /// `AV_CODEC_FLAG_BITEXACT`: leave the creator field zeroed.
    pub bitexact: bool,
    big_endian: bool,
    bits_per_component: i32,
    num_components: i32,
    descriptor: i32,
    planar: bool,
    width: i32,
    height: i32,
    sar: AVRational,
    color_trc: i32,
    color_primaries: i32,
    pix_fmt: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for DpxEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DpxEncoder {
    /// Encoder with the upstream defaults (no bitexact, unspecified colour).
    #[must_use]
    pub fn new() -> Self {
        Self {
            bitexact: false,
            big_endian: false,
            bits_per_component: 0,
            num_components: 0,
            descriptor: 0,
            planar: false,
            width: 0,
            height: 0,
            sar: AVRational::new(0, 1),
            color_trc: 2,
            color_primaries: 2,
            pix_fmt: -1,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// Pixel formats registered by `ff_dpx_encoder`.
    fn accepted_pix_fmt(fmt: i32) -> bool {
        match fmt {
            x if x == AV_PIX_FMT_GRAY8
                || x == AV_PIX_FMT_RGB24
                || x == AV_PIX_FMT_RGBA
                || x == AV_PIX_FMT_ABGR
                || x == AV_PIX_FMT_GRAY16LE
                || x == AV_PIX_FMT_GRAY16BE
                || x == AV_PIX_FMT_RGB48LE
                || x == AV_PIX_FMT_RGB48BE
                || x == AV_PIX_FMT_RGBA64LE
                || x == AV_PIX_FMT_RGBA64BE
                || x == AV_PIX_FMT_GBRP10LE
                || x == AV_PIX_FMT_GBRP10BE
                || x == AV_PIX_FMT_GBRP12LE
                || x == AV_PIX_FMT_GBRP12BE =>
            {
                true
            }
            _ => false,
        }
    }

    /// `(comp[0].depth, nb_components)` of the registered formats.
    fn depth_components(fmt: i32) -> (i32, i32) {
        match fmt {
            x if x == AV_PIX_FMT_GRAY8 => (8, 1),
            x if x == AV_PIX_FMT_RGB24 => (8, 3),
            x if x == AV_PIX_FMT_RGBA || x == AV_PIX_FMT_ABGR => (8, 4),
            x if x == AV_PIX_FMT_GRAY16LE || x == AV_PIX_FMT_GRAY16BE => (16, 1),
            x if x == AV_PIX_FMT_RGB48LE || x == AV_PIX_FMT_RGB48BE => (16, 3),
            x if x == AV_PIX_FMT_RGBA64LE || x == AV_PIX_FMT_RGBA64BE => (16, 4),
            x if x == AV_PIX_FMT_GBRP10LE || x == AV_PIX_FMT_GBRP10BE => (10, 3),
            x if x == AV_PIX_FMT_GBRP12LE || x == AV_PIX_FMT_GBRP12BE => (12, 3),
            _ => (0, 0),
        }
    }

    /// `avctx->color_trc` -> `DPX_TRC_*` (default branch warns and falls
    /// through to unspecified).
    fn color_trc_value(trc: i32) -> u8 {
        match trc {
            1 => DPX_TRC_ITU_R_709_4,     // AVCOL_TRC_BT709
            5 => DPX_TRC_ITU_R_624_4_PAL, // AVCOL_TRC_GAMMA28
            6 => DPX_TRC_SMPTE_170,       // AVCOL_TRC_SMPTE170M
            8 => DPX_TRC_LINEAR,          // AVCOL_TRC_LINEAR
            _ => DPX_TRC_UNSPECIFIED_VIDEO,
        }
    }

    /// `avctx->color_primaries` -> `DPX_COL_SPEC_*`.
    fn color_spec_value(pri: i32) -> u8 {
        match pri {
            1 => DPX_COL_SPEC_ITU_R_709_4,     // AVCOL_PRI_BT709
            5 => DPX_COL_SPEC_ITU_R_624_4_PAL, // AVCOL_PRI_BT470BG
            6 => DPX_COL_SPEC_SMPTE_170,       // AVCOL_PRI_SMPTE170M
            _ => DPX_COL_SPEC_UNSPECIFIED_VIDEO,
        }
    }

    /// `encode_rgb48_10bit`: packed RGB48 input, DPX 10-bit words out.
    fn encode_rgb48_10bit(&self, frame: &AVFrame, buf: &mut [u8]) {
        let be = self.big_endian;
        let w = self.width as usize;
        let h = self.height as usize;
        let linesize = frame.linesize[0] as usize;
        let mut src = frame.plane(0);
        let mut dst = HEADER_SIZE;
        for _y in 0..h {
            for x in 0..w {
                let value = if be {
                    ((read16(src, 6 * x + 4, true) as u32 & 0xFFC0) >> 4)
                        | ((read16(src, 6 * x + 2, true) as u32 & 0xFFC0) << 6)
                        | ((read16(src, 6 * x, true) as u32 & 0xFFC0) << 16)
                } else {
                    ((read16(src, 6 * x + 4, false) as u32 & 0xFFC0) >> 4)
                        | ((read16(src, 6 * x + 2, false) as u32 & 0xFFC0) << 6)
                        | ((read16(src, 6 * x, false) as u32 & 0xFFC0) << 16)
                };
                put32(be, buf, dst, value);
                dst += 4;
            }
            src = &src[linesize..];
        }
    }

    /// `encode_gbrp10`: planar 10-bit G/B/R -> DPX 10-bit words.
    fn encode_gbrp10(&self, frame: &AVFrame, buf: &mut [u8]) {
        let be = self.big_endian;
        let w = self.width as usize;
        let h = self.height as usize;
        let ls = [
            frame.linesize[0] as usize,
            frame.linesize[1] as usize,
            frame.linesize[2] as usize,
        ];
        let mut g = frame.plane(0);
        let mut b = frame.plane(1);
        let mut r = frame.plane(2);
        let mut dst = HEADER_SIZE;
        for _y in 0..h {
            for x in 0..w {
                let value = if be {
                    ((read16(g, 2 * x, true) as u32) << 12)
                        | ((read16(b, 2 * x, true) as u32) << 2)
                        | ((read16(r, 2 * x, true) as u32) << 22)
                } else {
                    ((read16(g, 2 * x, false) as u32) << 12)
                        | ((read16(b, 2 * x, false) as u32) << 2)
                        | ((read16(r, 2 * x, false) as u32) << 22)
                };
                put32(be, buf, dst, value);
                dst += 4;
            }
            g = &g[ls[0]..];
            b = &b[ls[1]..];
            r = &r[ls[2]..];
        }
    }

    /// `encode_gbrp12`: planar 12-bit G/B/R -> 16-bit RGB words + row pad.
    fn encode_gbrp12(&self, frame: &AVFrame, buf: &mut [u8]) {
        let be = self.big_endian;
        let w = self.width as usize;
        let h = self.height as usize;
        let pad = {
            let p = w * 6;
            (ffalign(p, 4) - p) >> 1
        };
        let ls = [
            frame.linesize[0] as usize,
            frame.linesize[1] as usize,
            frame.linesize[2] as usize,
        ];
        let mut g = frame.plane(0);
        let mut b = frame.plane(1);
        let mut r = frame.plane(2);
        let mut dst = HEADER_SIZE;
        for _y in 0..h {
            for x in 0..w {
                // C stores into uint16_t: the << 4 result is truncated.
                let value = [
                    read16(r, 2 * x, be) << 4,
                    read16(g, 2 * x, be) << 4,
                    read16(b, 2 * x, be) << 4,
                ];
                for v in value {
                    put16(be, buf, dst, v);
                    dst += 2;
                }
            }
            for _ in 0..pad {
                put16(be, buf, dst, 0);
                dst += 2;
            }
            g = &g[ls[0]..];
            b = &b[ls[1]..];
            r = &r[ls[2]..];
        }
    }

    /// `encode_frame` (minus the AVCodecContext plumbing).
    fn encode_frame(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let bits = self.bits_per_component;
        let mut len = 0usize;
        let mut need_align = 0usize;
        let mut size;
        if bits == 10 {
            size = h * w * 4;
        } else if bits == 12 {
            // 3 components, 12 bits put on 16 bits
            len = w * 6;
            size = ffalign(len, 4);
            need_align = size - len;
            size *= h;
        } else {
            // N components, M bits
            len = (w * self.num_components as usize * bits as usize) >> 3;
            size = ffalign(len, 4);
            need_align = size - len;
            size *= h;
        }

        let mut buf = vec![0u8; HEADER_SIZE + size];
        let be = self.big_endian;

        // File information header
        put32(be, &mut buf, 0, u32::from_be_bytes(*b"SDPX"));
        put32(be, &mut buf, 4, HEADER_SIZE as u32);
        buf[8..12].copy_from_slice(b"V1.0");
        put32(be, &mut buf, 20, 1); // new image
        put32(be, &mut buf, 24, HEADER_SIZE as u32);
        if !self.bitexact {
            let n = LIBAVCODEC_IDENT.len().min(100);
            buf[160..160 + n].copy_from_slice(&LIBAVCODEC_IDENT[..n]);
        }
        put32(be, &mut buf, 660, 0xFFFF_FFFF); // unencrypted

        // Image information header
        put16(be, &mut buf, 768, 0); // orientation; left to right, top to bottom
        put16(be, &mut buf, 770, 1); // number of elements
        put32(be, &mut buf, 772, w as u32);
        put32(be, &mut buf, 776, h as u32);
        buf[800] = self.descriptor as u8;
        buf[801] = Self::color_trc_value(self.color_trc);
        buf[802] = Self::color_spec_value(self.color_primaries);
        buf[803] = bits as u8;
        put16(be, &mut buf, 804, u16::from(bits == 10 || bits == 12)); // packing method
        put32(be, &mut buf, 808, HEADER_SIZE as u32); // data offset

        // Image source information header
        put32(be, &mut buf, 1628, self.sar.num as u32);
        put32(be, &mut buf, 1632, self.sar.den as u32);

        match bits {
            8 | 16 => {
                let linesize = frame.linesize[0] as usize;
                let src = frame.plane(0);
                let stride = len + need_align;
                for j in 0..h {
                    buf[HEADER_SIZE + j * stride..HEADER_SIZE + j * stride + len]
                        .copy_from_slice(&src[j * linesize..j * linesize + len]);
                    // `av_image_copy_to_buffer(..., align=1)` has stride len;
                    // the pad path zeroes the tail (buffer starts zeroed).
                }
            }
            10 => {
                if self.planar {
                    self.encode_gbrp10(frame, &mut buf);
                } else {
                    self.encode_rgb48_10bit(frame, &mut buf);
                }
            }
            12 => self.encode_gbrp12(frame, &mut buf),
            _ => return Err(-1),
        }

        put32(be, &mut buf, 16, (size + HEADER_SIZE) as u32); // file size
        Ok(buf)
    }
}

impl Encoder for DpxEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || !Self::accepted_pix_fmt(par.format) {
            return Err(AVERROR_EINVAL);
        }
        let fmt = par.format;
        let flags = av_pix_fmt_flags(fmt);
        let (depth, comps) = Self::depth_components(fmt);
        self.big_endian = flags & AV_PIX_FMT_FLAG_BE != 0;
        self.bits_per_component = depth;
        self.num_components = comps;
        self.descriptor = if flags & AV_PIX_FMT_FLAG_ALPHA != 0 { 51 } else { 50 };
        self.planar = flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        match fmt {
            x if x == AV_PIX_FMT_ABGR => self.descriptor = 52,
            x if x == AV_PIX_FMT_GRAY16BE || x == AV_PIX_FMT_GRAY16LE || x == AV_PIX_FMT_GRAY8 => {
                self.descriptor = 6;
            }
            x if x == AV_PIX_FMT_GBRP10BE
                || x == AV_PIX_FMT_GBRP10LE
                || x == AV_PIX_FMT_GBRP12BE
                || x == AV_PIX_FMT_GBRP12LE
                || x == AV_PIX_FMT_RGB24
                || x == AV_PIX_FMT_RGBA64BE
                || x == AV_PIX_FMT_RGBA64LE
                || x == AV_PIX_FMT_RGBA => {}
            x if x == AV_PIX_FMT_RGB48LE || x == AV_PIX_FMT_RGB48BE => {
                if par.bits_per_raw_sample == 10 {
                    self.bits_per_component = 10;
                } else if par.bits_per_raw_sample != 0 && par.bits_per_raw_sample != 16 {
                    return Err(AVERROR_EINVAL);
                }
            }
            _ => {}
        }
        self.width = par.width;
        self.height = par.height;
        self.sar = par.sample_aspect_ratio;
        self.color_trc = par.color_trc;
        self.color_primaries = par.color_primaries;
        self.pix_fmt = fmt;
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
                if f.format != self.pix_fmt || f.width != self.width || f.height != self.height {
                    return Err(AVERROR_EINVAL);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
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
        AV_CODEC_ID_DPX
    }

    fn name(&self) -> &'static str {
        "dpx"
    }
}
