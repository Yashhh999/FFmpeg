//! PNM decoder (PBM/PGM/PPM/PAM/PFM/PHM) — port of
//! `libavcodec/pnmdec.c` + `pnm.c` header parsing.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_PAM, AV_CODEC_ID_PBM, AV_CODEC_ID_PFM, AV_CODEC_ID_PGM, AV_CODEC_ID_PGMYUV,
    AV_CODEC_ID_PHM, AV_CODEC_ID_PPM,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn is_space(c: u8) -> bool {
    c == b' ' || c == b'\n' || c == b'\r' || c == b'\t'
}

struct PnmReader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> PnmReader<'a> {
    fn get_token(&mut self, buf: &mut [u8]) -> usize {
        let mut bs = self.pos;
        let mut c: u8;
        loop {
            if bs >= self.data.len() {
                c = 0;
                break;
            }
            c = self.data[bs];
            bs += 1;
            if c == b'#' {
                while bs < self.data.len() && c != b'\n' {
                    c = self.data[bs];
                    bs += 1;
                }
            } else if !is_space(c) {
                break;
            }
        }
        let mut n = 0usize;
        while bs < self.data.len() && !is_space(c) && n < buf.len() - 1 {
            buf[n] = c;
            n += 1;
            c = self.data[bs];
            bs += 1;
        }
        self.pos = bs;
        n
    }
    fn get_str(&mut self) -> Vec<u8> {
        let mut buf = [0u8; 32];
        let n = self.get_token(&mut buf);
        buf[..n].to_vec()
    }
}

fn atoi(b: &[u8]) -> i32 {
    let s = String::from_utf8_lossy(b);
    let s = s.trim_start();
    let mut end = 0usize;
    let bytes = s.as_bytes();
    if !bytes.is_empty() && (bytes[0] == b'-' || bytes[0] == b'+') {
        end = 1;
    }
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == 0 || (end == 1 && (bytes[0] == b'-' || bytes[0] == b'+')) {
        return 0;
    }
    s[..end].parse().unwrap_or(0)
}

/// PNM decoder.
#[derive(Debug)]
pub struct PnmDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
}

impl Default for PnmDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id: 0,
        }
    }
}

impl PnmDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let mut d = Self::default();
        d.codec_id = codec_id;
        d
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 3 || data[0] != b'P' {
            return Err(AVERROR_INVALIDDATA);
        }
        let kind = data[1];
        let mut r = PnmReader { data, pos: 0 };
        let t0 = r.get_str();
        if t0.len() < 2 || t0[0] != b'P' {
            return Err(AVERROR_INVALIDDATA);
        }
        let typ = (t0[1] as i32) - ('0' as i32);
        let mut half = false;
        let mut pix_fmt: i32;
        if t0[1] == b'F' {
            pix_fmt = 174; // GBRPF32BE? native handled below by value
            pix_fmt = pnm_fmt::gbrpf32();
            let wv = atoi(&r.get_str()) as usize;
            let hv = atoi(&r.get_str()) as usize;
            let scale_s = r.get_str();
            let scale: f32 = String::from_utf8_lossy(&scale_s).parse().unwrap_or(0.0);
            if scale == 0.0 || !scale.is_finite() {
                return Err(AVERROR_INVALIDDATA);
            }
            let endian = scale < 0.0;
            return self.decode_pfm(data, r.pos, wv, hv, scale.abs(), endian, false, pix_fmt);
        } else if t0[1] == b'f' {
            let wv = atoi(&r.get_str()) as usize;
            let hv = atoi(&r.get_str()) as usize;
            let scale_s = r.get_str();
            let scale: f32 = String::from_utf8_lossy(&scale_s).parse().unwrap_or(0.0);
            if scale == 0.0 || !scale.is_finite() {
                return Err(AVERROR_INVALIDDATA);
            }
            let endian = scale < 0.0;
            return self.decode_pfm(data, r.pos, wv, hv, scale.abs(), endian, false, 0);
        } else if t0[1] == b'H' {
            half = true;
            let wv = atoi(&r.get_str()) as usize;
            let hv = atoi(&r.get_str()) as usize;
            let scale_s = r.get_str();
            let scale: f32 = String::from_utf8_lossy(&scale_s).parse().unwrap_or(0.0);
            if scale == 0.0 || !scale.is_finite() {
                return Err(AVERROR_INVALIDDATA);
            }
            let endian = scale < 0.0;
            return self.decode_pfm(data, r.pos, wv, hv, scale.abs(), endian, true, pnm_fmt::gbrpf32());
        } else if t0[1] == b'h' {
            half = true;
            let wv = atoi(&r.get_str()) as usize;
            let hv = atoi(&r.get_str()) as usize;
            let scale_s = r.get_str();
            let scale: f32 = String::from_utf8_lossy(&scale_s).parse().unwrap_or(0.0);
            if scale == 0.0 || !scale.is_finite() {
                return Err(AVERROR_INVALIDDATA);
            }
            let endian = scale < 0.0;
            return self.decode_pfm(data, r.pos, wv, hv, scale.abs(), endian, true, 0);
        } else if typ == 7 {
            let (mut wv, mut hv, mut mv, mut dv) = (-1i32, -1i32, -1i32, -1i32);
            let mut tuple_ok = false;
            loop {
                let key = r.get_str();
                if key == b"WIDTH" {
                    wv = atoi(&r.get_str());
                } else if key == b"HEIGHT" {
                    hv = atoi(&r.get_str());
                } else if key == b"DEPTH" {
                    dv = atoi(&r.get_str());
                } else if key == b"MAXVAL" {
                    mv = atoi(&r.get_str());
                } else if key == b"TUPLTYPE" || key == b"TUPLETYPE" {
                    let _ = r.get_str();
                    tuple_ok = true;
                } else if key == b"ENDHDR" {
                    break;
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if wv <= 0 || hv <= 0 || mv <= 0 || mv > 65535 || dv <= 0 || !tuple_ok {
                return Err(AVERROR_INVALIDDATA);
            }
            if r.pos == 0 || !is_space(data[r.pos - 1]) {
                return Err(AVERROR_INVALIDDATA);
            }
            pix_fmt = match (dv, mv) {
                (1, 1) => 10, // MONOBLACK
                (1, m) if m < 256 => AV_PIX_FMT_GRAY8,
                (1, _) => 29,
                (2, m) if m < 256 => 22, // GRAY8A
                (2, _) => 110 - 110 + 110, // YA16 placeholder overwritten below
                (3, m) if m < 256 => AV_PIX_FMT_RGB24,
                (3, _) => 68 - 68 + 67, // RGB48LE placeholder
                (4, m) if m < 256 => AV_PIX_FMT_RGBA,
                (4, _) => 104,
                _ => return Err(AVERROR_INVALIDDATA),
            };
            if dv == 2 && mv >= 256 {
                pix_fmt = 110; // YA16LE
            }
            if dv == 3 && mv >= 256 {
                pix_fmt = 67; // RGB48LE
            }
            return self.decode_samples(data, r.pos, wv as usize, hv as usize, mv as u32, pix_fmt, 7, false, 1.0, false);
        } else {
            pix_fmt = match typ {
                1 | 4 => 9, // MONOWHITE
                2 | 5 => {
                    if self.codec_id == AV_CODEC_ID_PGMYUV {
                        AV_PIX_FMT_YUV420P
                    } else {
                        AV_PIX_FMT_GRAY8
                    }
                }
                3 | 6 => AV_PIX_FMT_RGB24,
                _ => return Err(AVERROR_INVALIDDATA),
            };
            let wv = atoi(&r.get_str());
            let hv = atoi(&r.get_str());
            if wv <= 0 || hv <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut mv = 1u32;
            if pix_fmt != 9 && pix_fmt != 10 {
                mv = atoi(&r.get_str()) as u32;
                if mv == 0 || mv > 65535 {
                    mv = 255;
                }
                if mv >= 256 {
                    pix_fmt = match pix_fmt {
                        x if x == AV_PIX_FMT_GRAY8 as i32 => 29,
                        x if x == AV_PIX_FMT_RGB24 as i32 => 67,
                        x if x == AV_PIX_FMT_YUV420P as i32 => {
                            if mv < 512 {
                                62
                            } else if mv < 1024 {
                                64
                            } else {
                                66
                            }
                        }
                        _ => return Err(AVERROR_INVALIDDATA),
                    };
                }
            }
            if r.pos == 0 || !is_space(data[r.pos - 1]) {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut hh = hv as usize;
            if pix_fmt == AV_PIX_FMT_YUV420P || pix_fmt == 62 || pix_fmt == 64 || pix_fmt == 66 {
                if wv & 1 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if (hv * 2) % 3 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                hh = (hv * 2 / 3) as usize;
            }
            let _ = half;
            return self.decode_samples(data, r.pos, wv as usize, hh, mv, pix_fmt, typ, false, 1.0, false);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_pfm(&mut self, data: &[u8], start: usize, w: usize, h: usize, scale: f32, endian: bool, half: bool, _fmt: i32) -> Result<AVFrame, i32> {
        // GBRPF32 (Pf: gray -> 1 plane handled by caller via fmt param 0?)
        // Determine channels by remaining size heuristic matching upstream:
        // caller passes gbrpf32 for F/H, 0 for f/h (gray).
        let gray = _fmt == 0;
        let comps = if gray { 1 } else { 3 };
        let bytes_per = if half { 2 } else { 4 };
        let need = w * h * comps * bytes_per;
        if data.len() - start < need {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h * 4]; comps];
        let inv = 1.0f32 / scale;
        let mut pos = start;
        for row in 0..h {
            // PFM bottom-up: upstream flips via negative linesize; we
            // decode top-down into flipped rows.
            let dst_row = h - 1 - row;
            for col in 0..w {
                for ch in 0..comps {
                    let v: f32 = if half {
                        let u = if endian {
                            u16::from_le_bytes([data[pos], data[pos + 1]])
                        } else {
                            u16::from_be_bytes([data[pos], data[pos + 1]])
                        };
                        pos += 2;
                        half_to_f32(u)
                    } else {
                        let u = if endian {
                            u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap())
                        } else {
                            u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap())
                        };
                        pos += 4;
                        f32::from_bits(u)
                    };
                    // upstream plane order for GBRPF32: data[0]=G,data[1]=B,data[2]=R
                    let plane_idx = if gray { 0 } else { [2usize, 0, 1][ch] };
                    let o = (dst_row * w + col) * 4;
                    planes[plane_idx][o..o + 4].copy_from_slice(&(v * inv).to_le_bytes());
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = if gray { 63 } else { pnm_fmt::gbrpf32() };
        frame.width = w as i32;
        frame.height = h as i32;
        for p in 0..comps {
            frame.linesize[p] = (w * 4) as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_samples(&mut self, data: &[u8], start: usize, w: usize, h: usize, maxval: u32, pix_fmt: i32, typ: i32, _half: bool, _scale: f32, _endian: bool) -> Result<AVFrame, i32> {
        let (comps, sample_len) = match pix_fmt {
            x if x == 104 => (4, 16usize), // RGBA64LE
            x if x == 67 => (3, 16),       // RGB48LE
            x if x == AV_PIX_FMT_RGBA as i32 => (4, 8),
            x if x == AV_PIX_FMT_RGB24 as i32 => (3, 8),
            x if x == AV_PIX_FMT_GRAY8 as i32 => (1, 8),
            x if x == 22 => (2, 8),
            x if x == 29 => (1, 16),
            x if x == 110 => (2, 16),
            x if x == 9 || x == 10 => (1, 1),
            x if x == AV_PIX_FMT_YUV420P as i32 => (3, if maxval >= 256 { 16 } else { 8 }),
            x if x == 62 || x == 64 || x == 66 => (3, 16),
            _ => return Err(-22),
        };
        let is_mono = sample_len == 1;
        let is_yuv = pix_fmt == AV_PIX_FMT_YUV420P || pix_fmt == 62 || pix_fmt == 64 || pix_fmt == 66;
        let mut pos = start;
        let mut planes: Vec<Vec<u8>> = Vec::new();
        let mut strides: Vec<usize> = Vec::new();
        if is_yuv {
            planes = vec![vec![0u8; w * h * (sample_len / 8)], vec![0u8; (w / 2) * (h / 2) * (sample_len / 8)], vec![0u8; (w / 2) * (h / 2) * (sample_len / 8)]];
            strides = vec![w * (sample_len / 8), (w / 2) * (sample_len / 8), (w / 2) * (sample_len / 8)];
        } else {
            let rowbytes = match sample_len {
                1 => (w + 7) / 8 * comps,
                _ => w * comps * (sample_len / 8),
            };
            planes = vec![vec![0u8; rowbytes * h]];
            strides = vec![rowbytes];
        }
        if typ < 4 || (is_mono && typ == 7) {
            // ASCII
            if is_yuv {
                return Err(AVERROR_INVALIDDATA);
            }
            let rowbytes = strides[0];
            for row in 0..h {
                let mut pb = rustmpeg_bitstream::writer::PutBitContext::new_le();
                // we write into row slice via byte buffer then copy
                let mut rowbuf = vec![0u8; rowbytes];
                let mut out16: Vec<u16> = Vec::new();
                for _j in 0..w * comps {
                    let mut v: u32 = 0;
                    if is_mono {
                        while pos < data.len() && !(b'0'..=b'9').contains(&data[pos]) {
                            pos += 1;
                        }
                        if pos >= data.len() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        v = (data[pos] & 1) as u32;
                        pos += 1;
                    } else {
                        while pos < data.len() && !(b'0'..=b'9').contains(&data[pos]) {
                            pos += 1;
                        }
                        if pos >= data.len() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut c: u32 = 0;
                        loop {
                            if pos >= data.len() {
                                break;
                            }
                            v = 10 * v + c;
                            c = (data[pos] - b'0') as u32;
                            pos += 1;
                            if c > 9 {
                                break;
                            }
                        }
                        if v > maxval {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                    let scaled = (((1u64 << sample_len) - 1) * v as u64 + (maxval as u64 >> 1)) / maxval as u64;
                    if sample_len == 16 {
                        out16.push(scaled as u16);
                    } else {
                        pb.put_bits(sample_len as i32, scaled);
                    }
                }
                if sample_len == 16 {
                    for (i, s) in out16.iter().enumerate() {
                        rowbuf[i * 2..i * 2 + 2].copy_from_slice(&s.to_be_bytes());
                    }
                } else {
                    pb.flush_put_bits();
                    rowbuf.copy_from_slice(pb.output());
                }
                planes[0][row * rowbytes..(row + 1) * rowbytes].copy_from_slice(&rowbuf);
            }
        } else {
            // binary
            if is_yuv {
                let n = w * (sample_len / 8);
                for row in 0..h {
                    if pos + n > data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    copy_samples(&mut planes[0][row * strides[0]..], &data[pos..pos + n], maxval, sample_len);
                    pos += n;
                }
                let mut p1 = 0usize;
                let mut p2 = 0usize;
                for _ in 0..h / 2 {
                    if pos + n / 2 > data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    copy_samples(&mut planes[1][p1 * strides[1]..], &data[pos..pos + n / 2], maxval, sample_len);
                    pos += n / 2;
                    copy_samples(&mut planes[2][p2 * strides[2]..], &data[pos..pos + n / 2], maxval, sample_len);
                    pos += n / 2;
                    p1 += 1;
                    p2 += 1;
                }
            } else {
                let rowbytes = strides[0];
                for row in 0..h {
                    if pos + rowbytes > data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    copy_samples(&mut planes[0][row * rowbytes..], &data[pos..pos + rowbytes], maxval, sample_len);
                    pos += rowbytes;
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        for p in 0..planes.len() {
            frame.linesize[p] = strides[p] as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }
}

fn copy_samples(dst: &mut [u8], src: &[u8], maxval: u32, sample_len: usize) {
    if sample_len == 16 {
        if maxval < 65535 {
            let f = (65535u64 * 32768 + (maxval as u64) / 2) / maxval as u64;
            for j in 0..src.len() / 2 {
                let v = u16::from_be_bytes([src[2 * j], src[2 * j + 1]]) as u64;
                let o = ((v * f + 16384) >> 15) as u16;
                dst[2 * j..2 * j + 2].copy_from_slice(&o.to_be_bytes());
            }
        } else {
            dst[..src.len()].copy_from_slice(src);
        }
    } else if sample_len == 8 {
        if maxval < 255 {
            let f = (255u32 * 128 + maxval / 2) / maxval;
            for j in 0..src.len() {
                dst[j] = ((src[j] as u32 * f + 64) >> 7) as u8;
            }
        } else {
            dst[..src.len()].copy_from_slice(src);
        }
    } else {
        dst[..src.len()].copy_from_slice(src);
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e: i32 = -14;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub mod pnm_fmt {
    pub fn gbrpf32() -> i32 {
        174
    }
}

impl Decoder for PnmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if self.codec_id == 0 {
            self.codec_id = par.codec_id;
        }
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
        self.codec_id
    }

    fn name(&self) -> &'static str {
        match self.codec_id {
            x if x == AV_CODEC_ID_PPM => "ppm",
            x if x == AV_CODEC_ID_PGM => "pgm",
            x if x == AV_CODEC_ID_PGMYUV => "pgmyuv",
            x if x == AV_CODEC_ID_PBM => "pbm",
            x if x == AV_CODEC_ID_PAM => "pam",
            x if x == AV_CODEC_ID_PFM => "pfm",
            x if x == AV_CODEC_ID_PHM => "phm",
            _ => "pnm",
        }
    }
}

// ---------------------------------------------------------------------------
// Encoders (pnmenc.c / pamenc.c)
// ---------------------------------------------------------------------------

/// `AVERROR(EINVAL)` (POSIX errno 22).
const AVERROR_EINVAL: i32 = -22;

// Formats not exported as constants by rustmpeg-util::pixfmt.
const AV_PIX_FMT_GBRPF32BE: i32 = 174;
const AV_PIX_FMT_GBRPF32LE: i32 = 175;
const AV_PIX_FMT_GRAYF32BE: i32 = 182;
const AV_PIX_FMT_GRAYF32LE: i32 = 183;
const AV_PIX_FMT_YUV420P16BE: i32 = 46;

#[cfg(target_endian = "big")]
const AV_PIX_FMT_GBRPF32_NATIVE: i32 = AV_PIX_FMT_GBRPF32BE;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_GBRPF32_NATIVE: i32 = AV_PIX_FMT_GBRPF32LE;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_GRAYF32_NATIVE: i32 = AV_PIX_FMT_GRAYF32BE;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_GRAYF32_NATIVE: i32 = AV_PIX_FMT_GRAYF32LE;

/// Row slice `[y*linesize, +len)` of a plane; negative linesizes are not
/// representable in the safe frame model and are rejected like other
/// out-of-range accesses (upstream would read the flipped row).
fn frame_row(frame: &AVFrame, plane: usize, y: usize, len: usize) -> Result<&[u8], i32> {
    let ls = frame.linesize[plane];
    if ls < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let off = y
        .checked_mul(ls as usize)
        .ok_or(AVERROR_INVALIDDATA)?;
    let end = off.checked_add(len).ok_or(AVERROR_INVALIDDATA)?;
    frame.plane(plane).get(off..end).ok_or(AVERROR_INVALIDDATA)
}

/// `float2half()` from libavutil/float2half.h. The oracle build has
/// `HAVE_FAST_FLOAT16 == 0` (verified byte-exactly against PHM packets), so
/// the table lookup path is the one ported here.
fn float2half(f: u32) -> u16 {
    f32_to_f16_table(f)
}

/// Bit-exact port of the `Float2HalfTables` lookup (truncating).
fn f32_to_f16_table(f: u32) -> u16 {
    let idx = ((f >> 23) & 0x1ff) as usize;
    let i = (idx & 0xff) as i32;
    let sign = (idx & 0x100) as u32;
    let e = i - 127;
    let (base, shift) = if e < -24 {
        (0x0000u32, 24u32)
    } else if e < -14 {
        (0x0400u32 >> (-e - 14), (-e - 1) as u32)
    } else if e <= 15 {
        (((e + 15) as u32) << 10, 13)
    } else if e < 128 {
        (0x7c00u32, 24)
    } else {
        (0x7c00u32, 13)
    };
    let base = if sign != 0 { base | 0x8000 } else { base };
    (base + ((f & 0x007f_ffff) >> shift)) as u16
}

/// Row slice of a float plane following the C pointer arithmetic
/// (`ptr += linesize/4` in float units), so a non-multiple-of-4 linesize
/// truncates exactly like upstream.
fn float_row(
    frame: &AVFrame,
    plane: usize,
    row: usize,
    h: usize,
    bottom_up: bool,
) -> Result<&[u8], i32> {
    let ls = frame.linesize[plane];
    if ls < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let step = (ls / 4) as usize * 4;
    let off = if bottom_up {
        let base = (ls as usize)
            .checked_mul(h - 1)
            .ok_or(AVERROR_INVALIDDATA)?;
        let sub = row.checked_mul(step).ok_or(AVERROR_INVALIDDATA)?;
        base.checked_sub(sub).ok_or(AVERROR_INVALIDDATA)?
    } else {
        row.checked_mul(step).ok_or(AVERROR_INVALIDDATA)?
    };
    frame.plane(plane).get(off..).ok_or(AVERROR_INVALIDDATA)
}

fn pnm_fmt_accepted(codec_id: i32, fmt: i32) -> bool {
    if codec_id == AV_CODEC_ID_PGM {
        fmt == AV_PIX_FMT_GRAY8 || fmt == AV_PIX_FMT_GRAY16BE
    } else if codec_id == AV_CODEC_ID_PGMYUV {
        fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUV420P16BE
    } else if codec_id == AV_CODEC_ID_PPM {
        fmt == AV_PIX_FMT_RGB24 || fmt == AV_PIX_FMT_RGB48BE
    } else if codec_id == AV_CODEC_ID_PBM {
        fmt == AV_PIX_FMT_MONOWHITE
    } else if codec_id == AV_CODEC_ID_PFM {
        fmt == AV_PIX_FMT_GBRPF32LE
            || fmt == AV_PIX_FMT_GBRPF32BE
            || fmt == AV_PIX_FMT_GRAYF32LE
            || fmt == AV_PIX_FMT_GRAYF32BE
    } else if codec_id == AV_CODEC_ID_PHM {
        fmt == AV_PIX_FMT_GBRPF32_NATIVE || fmt == AV_PIX_FMT_GRAYF32_NATIVE
    } else {
        false
    }
}

/// PNM encoder (`libavcodec/pnmenc.c`): one implementation behind the
/// pgm / pgmyuv / ppm / pbm / pfm / phm registrations.
#[derive(Debug)]
pub struct PnmEncoder {
    codec_id: i32,
    pix_fmt: i32,
    width: i32,
    height: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl PnmEncoder {
    #[must_use]
    #[allow(clippy::new_without_default)]
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            pix_fmt: -1,
            width: 0,
            height: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `pnm_encode_frame`.
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width;
        let h = self.height;
        let pf = self.pix_fmt;
        let c: u8;
        let n: i32;
        let mut h1 = h;
        if pf == AV_PIX_FMT_MONOWHITE {
            c = b'4';
            n = (w + 7) >> 3;
        } else if pf == AV_PIX_FMT_GRAY8 {
            c = b'5';
            n = w;
        } else if pf == AV_PIX_FMT_GRAY16BE {
            c = b'5';
            n = w * 2;
        } else if pf == AV_PIX_FMT_RGB24 {
            c = b'6';
            n = w * 3;
        } else if pf == AV_PIX_FMT_RGB48BE {
            c = b'6';
            n = w * 6;
        } else if pf == AV_PIX_FMT_YUV420P {
            if w & 1 != 0 || h & 1 != 0 {
                return Err(AVERROR_EINVAL);
            }
            c = b'5';
            n = w;
            h1 = (h * 3) / 2;
        } else if pf == AV_PIX_FMT_YUV420P16BE {
            c = b'5';
            n = w * 2;
            h1 = (h * 3) / 2;
        } else if pf == AV_PIX_FMT_GBRPF32BE || pf == AV_PIX_FMT_GBRPF32LE {
            if self.codec_id == AV_CODEC_ID_PFM {
                c = b'F';
                n = w * 4;
            } else {
                c = b'H';
                n = w * 2;
            }
        } else if pf == AV_PIX_FMT_GRAYF32BE || pf == AV_PIX_FMT_GRAYF32LE {
            if self.codec_id == AV_CODEC_ID_PFM {
                c = b'f';
                n = w * 4;
            } else {
                c = b'h';
                n = w * 2;
            }
        } else {
            return Err(-1);
        }

        let is_float = pf == AV_PIX_FMT_GBRPF32BE
            || pf == AV_PIX_FMT_GBRPF32LE
            || pf == AV_PIX_FMT_GRAYF32BE
            || pf == AV_PIX_FMT_GRAYF32LE;

        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(format!("P{}\n{} {}\n", c as char, w, h1).as_bytes());
        if is_float {
            let be = pf == AV_PIX_FMT_GBRPF32BE || pf == AV_PIX_FMT_GRAYF32BE;
            let scale = if be { 1.0f32 } else { -1.0f32 };
            out.extend_from_slice(format!("{scale:.6}\n").as_bytes());
        }
        if pf != AV_PIX_FMT_MONOWHITE && !is_float {
            let maxdepth = if pf == AV_PIX_FMT_GRAY8
                || pf == AV_PIX_FMT_RGB24
                || pf == AV_PIX_FMT_YUV420P
            {
                255
            } else if pf == AV_PIX_FMT_GRAY16BE
                || pf == AV_PIX_FMT_RGB48BE
                || pf == AV_PIX_FMT_YUV420P16BE
            {
                65535
            } else {
                return Err(-1);
            };
            out.extend_from_slice(format!("{maxdepth}\n").as_bytes());
        }

        let wu = w as usize;
        let hu = h as usize;
        if (pf == AV_PIX_FMT_GBRPF32LE || pf == AV_PIX_FMT_GBRPF32BE) && c == b'F' {
            // PFM is encoded from bottom to top; plane order R,G,B.
            for i in 0..hu {
                for j in 0..wu {
                    for plane in [2usize, 0, 1] {
                        let row = float_row(frame, plane, i, hu, true)?;
                        let s = row.get(j * 4..j * 4 + 4).ok_or(AVERROR_INVALIDDATA)?;
                        out.extend_from_slice(s);
                    }
                }
            }
        } else if (pf == AV_PIX_FMT_GRAYF32LE || pf == AV_PIX_FMT_GRAYF32BE) && c == b'f' {
            for i in 0..hu {
                let row = float_row(frame, 0, i, hu, true)?;
                let s = row.get(..wu * 4).ok_or(AVERROR_INVALIDDATA)?;
                out.extend_from_slice(s);
            }
        } else if pf == AV_PIX_FMT_GBRPF32_NATIVE && c == b'H' {
            for i in 0..hu {
                for j in 0..wu {
                    for plane in [2usize, 0, 1] {
                        let row = float_row(frame, plane, i, hu, false)?;
                        let s = row.get(j * 4..j * 4 + 4).ok_or(AVERROR_INVALIDDATA)?;
                        let f = u32::from_ne_bytes(s.try_into().unwrap());
                        out.extend_from_slice(&float2half(f).to_ne_bytes());
                    }
                }
            }
        } else if pf == AV_PIX_FMT_GRAYF32_NATIVE && c == b'h' {
            for i in 0..hu {
                let row = float_row(frame, 0, i, hu, false)?;
                for j in 0..wu {
                    let s = row.get(j * 4..j * 4 + 4).ok_or(AVERROR_INVALIDDATA)?;
                    let f = u32::from_ne_bytes(s.try_into().unwrap());
                    out.extend_from_slice(&float2half(f).to_ne_bytes());
                }
            }
        } else {
            for i in 0..hu {
                let row = frame_row(frame, 0, i, n as usize)?;
                out.extend_from_slice(row);
            }
        }

        if pf == AV_PIX_FMT_YUV420P || pf == AV_PIX_FMT_YUV420P16BE {
            let hh = hu >> 1;
            let nn = (n >> 1) as usize;
            for i in 0..hh {
                out.extend_from_slice(frame_row(frame, 1, i, nn)?);
                out.extend_from_slice(frame_row(frame, 2, i, nn)?);
            }
        }

        Ok(out)
    }
}

impl Encoder for PnmEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || !pnm_fmt_accepted(self.codec_id, par.format) {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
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
        self.codec_id
    }

    fn name(&self) -> &'static str {
        match self.codec_id {
            x if x == AV_CODEC_ID_PPM => "ppm",
            x if x == AV_CODEC_ID_PGM => "pgm",
            x if x == AV_CODEC_ID_PGMYUV => "pgmyuv",
            x if x == AV_CODEC_ID_PBM => "pbm",
            x if x == AV_CODEC_ID_PFM => "pfm",
            x if x == AV_CODEC_ID_PHM => "phm",
            _ => "pnm",
        }
    }
}

/// PAM encoder (`libavcodec/pamenc.c`).
#[derive(Debug)]
pub struct PamEncoder {
    pix_fmt: i32,
    width: i32,
    height: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for PamEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PamEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pix_fmt: -1,
            width: 0,
            height: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `pam_encode_frame`.
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let h = self.height as usize;
        let w = self.width as usize;
        let pf = self.pix_fmt;
        let (n, depth, maxval, tuple_type) = if pf == AV_PIX_FMT_MONOBLACK {
            (w, 1, 1, "BLACKANDWHITE")
        } else if pf == AV_PIX_FMT_GRAY8 {
            (w, 1, 255, "GRAYSCALE")
        } else if pf == AV_PIX_FMT_GRAY16BE {
            (w * 2, 1, 0xffff, "GRAYSCALE")
        } else if pf == 56 {
            // GRAY8A / YA8
            (w * 2, 2, 255, "GRAYSCALE_ALPHA")
        } else if pf == 109 {
            // YA16BE
            (w * 4, 2, 0xffff, "GRAYSCALE_ALPHA")
        } else if pf == AV_PIX_FMT_RGB24 {
            (w * 3, 3, 255, "RGB")
        } else if pf == AV_PIX_FMT_RGBA {
            (w * 4, 4, 255, "RGB_ALPHA")
        } else if pf == AV_PIX_FMT_RGB48BE {
            (w * 6, 3, 0xffff, "RGB")
        } else if pf == 104 {
            // RGBA64BE
            (w * 8, 4, 0xffff, "RGB_ALPHA")
        } else {
            return Err(-1);
        };

        let header = format!(
            "P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH {depth}\nMAXVAL {maxval}\nTUPLTYPE {tuple_type}\nENDHDR\n"
        );
        if header.len() >= 100 {
            return Err(rustmpeg_util::AVERROR_BUG);
        }

        let mut out = header.into_bytes();
        if pf == AV_PIX_FMT_MONOBLACK {
            for i in 0..h {
                let row = frame_row(frame, 0, i, (w + 7) / 8)?;
                for j in 0..w {
                    out.push(row[j >> 3] >> (7 - (j & 7)) & 1);
                }
            }
        } else {
            for i in 0..h {
                out.extend_from_slice(frame_row(frame, 0, i, n)?);
            }
        }
        Ok(out)
    }
}

impl Encoder for PamEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ok = matches!(
            par.format,
            10 | 8 | 29 | 56 | 109 | 2 | 26 | 34 | 104
        );
        if par.width <= 0 || par.height <= 0 || !ok {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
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
        AV_CODEC_ID_PAM
    }

    fn name(&self) -> &'static str {
        "pam"
    }
}

