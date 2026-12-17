//! Radiance HDR encoder - literal port of `libavcodec/hdrenc.c`.
//!
//! Input is `AV_PIX_FMT_GBRPF32` (`data[0]` = G, `data[1]` = B, `data[2]` = R,
//! matching hdrenc.c's `red/green/blue` plane selection). The header carries
//! `PIXASPECT` from the sample aspect ratio and the classic `-Y h +X w`
//! resolution line; each scanline is either four raw RGBE bytes per pixel
//! (width < 8 or width > 0x7fff) or the adaptive RLE encoding of
//! `FORMAT=32-bit_rle_rgbe` (new-style scanlines starting with `2 2 hi lo`).
//!
//! ## Known difference
//! Upstream formats the `PIXASPECT` and `-Y .. +X ..` lines with a 32-byte
//! `snprintf` and then advances the write pointer by the *untruncated*
//! return value (a latent buffer overflow for pathological aspect ratios or
//! dimensions). This port writes the complete text; both agree whenever a
//! line is at most 31 characters, i.e. for every SAR/dimension a real input
//! can produce.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RADIANCE_HDR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AV_PIX_FMT_GBRPF32` (native endian; 175 on little-endian hosts) is not
/// exported by `rustmpeg-util`'s pixfmt module.
const AV_PIX_FMT_GBRPF32: i32 = 175;

/// `frexp()` for f64 (mantissa in `[0.5, 1)`, exact for every finite input).
fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32;
    if exp == 0 {
        // Subnormal: scale into the normal range, then correct the exponent.
        let (m, e) = frexp(x * 2f64.powi(64));
        return (m, e - 64);
    }
    let e = exp - 1022;
    let m = f64::from_bits((bits & 0x800F_FFFF_FFFF_FFFF) | (1022u64 << 52));
    (m, e)
}

/// `av_clip_uint8()` of an already-truncated integer.
fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `FFMAX()`: `(a) > (b) ? (a) : (b)` (keeps C's NaN behaviour).
fn ffmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// `float2rgbe()`: float RGB -> shared-exponent RGBE.
fn float2rgbe(rgbe: &mut [u8; 4], red: f32, green: f32, blue: f32) {
    let mut v = ffmax(ffmax(red, green), blue);
    if v < 1e-32f32 {
        *rgbe = [0; 4];
    } else {
        let (m, e) = frexp(v as f64);
        v = (m as f32) * 256.0f32 / v;
        rgbe[0] = av_clip_uint8((red * v) as i32);
        rgbe[1] = av_clip_uint8((green * v) as i32);
        rgbe[2] = av_clip_uint8((blue * v) as i32);
        rgbe[3] = av_clip_uint8(e + 128);
    }
}

/// `rle()` from hdrenc.c; `data` is `scanline + p`, i.e. every pixel's byte
/// `p` with a stride of 4.
fn rle(buffer: &mut Vec<u8>, data: &[u8], width: usize) {
    const MIN_RLE: i32 = 4;
    let byte = |i: usize| -> u8 { data.get(i * 4).copied().unwrap_or(0) };
    let mut cur: i32 = 0;
    while cur < width as i32 {
        let mut run_count: i32 = 0;
        let mut old_run_count: i32 = 0;
        let mut beg_run: i32 = cur;
        while run_count < MIN_RLE && beg_run < width as i32 {
            beg_run += run_count;
            old_run_count = run_count;
            run_count = 1;
            while (beg_run + run_count) < width as i32
                && run_count < 127
                && byte(beg_run as usize) == byte((beg_run + run_count) as usize)
            {
                run_count += 1;
            }
        }
        if old_run_count > 1 && old_run_count == beg_run - cur {
            buffer.push((128 + old_run_count) as u8);
            buffer.push(byte(cur as usize));
            cur = beg_run;
        }
        while cur < beg_run {
            let nonrun_count = 128.min(beg_run - cur);
            buffer.push(nonrun_count as u8);
            for n in 0..nonrun_count {
                buffer.push(byte((cur + n) as usize));
            }
            cur += nonrun_count;
        }
        if run_count >= MIN_RLE {
            buffer.push((128 + run_count) as u8);
            buffer.push(byte(beg_run as usize));
            cur += run_count;
        }
    }
}

/// C `printf("%f")` text for a double (Rust prints `NaN` as `NaN`).
fn c_fmt_f(x: f64) -> String {
    if x.is_nan() {
        if x.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        }
    } else if x.is_infinite() {
        if x < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        }
    } else {
        format!("{x:.6}")
    }
}

/// `av_q2d(av_inv_q(q))`.
fn inv_q2d(q: rustmpeg_util::AVRational) -> f64 {
    let (num, den) = (q.den, q.num);
    num as f64 / den as f64
}

/// Radiance HDR encoder.
#[derive(Debug)]
pub struct HdrEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    sample_aspect_ratio: rustmpeg_util::AVRational,
}

impl Default for HdrEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            sample_aspect_ratio: rustmpeg_util::AVRational { num: 0, den: 1 },
        }
    }
}

impl HdrEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn encode(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut out: Vec<u8> = Vec::with_capacity(h * 4 + w * h * 8 + 1024);
        out.extend_from_slice(b"#?RADIANCE\n");
        out.extend_from_slice(b"SOFTWARE=lavc\n");
        out.extend_from_slice(format!("PIXASPECT={}\n", c_fmt_f(inv_q2d(self.sample_aspect_ratio))).as_bytes());
        out.extend_from_slice(b"FORMAT=32-bit_rle_rgbe\n\n");
        out.extend_from_slice(format!("-Y {} +X {}\n", self.height, self.width).as_bytes());

        let mut scanline = vec![0u8; w * 4];
        for y in 0..h {
            let plane_red = frame.plane(2);
            let plane_green = frame.plane(0);
            let plane_blue = frame.plane(1);
            let lr = frame.linesize[2];
            let lg = frame.linesize[0];
            let lb = frame.linesize[1];
            if lr <= 0 || lg <= 0 || lb <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let row_r = y.checked_mul(lr as usize).ok_or(AVERROR_INVALIDDATA)?;
            let row_g = y.checked_mul(lg as usize).ok_or(AVERROR_INVALIDDATA)?;
            let row_b = y.checked_mul(lb as usize).ok_or(AVERROR_INVALIDDATA)?;
            let sample = |plane: &[u8], row: usize, x: usize| -> Result<f32, i32> {
                let off = row.checked_add(x * 4).ok_or(AVERROR_INVALIDDATA)?;
                let b = plane.get(off..off + 4).ok_or(AVERROR_INVALIDDATA)?;
                Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            };
            if w < 8 || w > 0x7fff {
                for x in 0..w {
                    let mut rgbe = [0u8; 4];
                    float2rgbe(
                        &mut rgbe,
                        sample(plane_red, row_r, x)?,
                        sample(plane_green, row_g, x)?,
                        sample(plane_blue, row_b, x)?,
                    );
                    out.extend_from_slice(&rgbe);
                }
            } else {
                out.push(2);
                out.push(2);
                out.push((w >> 8) as u8);
                out.push((w & 0xFF) as u8);
                for x in 0..w {
                    let mut rgbe = [0u8; 4];
                    float2rgbe(
                        &mut rgbe,
                        sample(plane_red, row_r, x)?,
                        sample(plane_green, row_g, x)?,
                        sample(plane_blue, row_b, x)?,
                    );
                    scanline[4 * x..4 * x + 4].copy_from_slice(&rgbe);
                }
                for p in 0..4 {
                    rle(&mut out, &scanline[p..], w);
                }
            }
        }
        Ok(out)
    }
}

impl Encoder for HdrEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_GBRPF32 || par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.sample_aspect_ratio = par.sample_aspect_ratio;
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
                let data = self.encode(f)?;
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
        AV_CODEC_ID_RADIANCE_HDR
    }

    fn name(&self) -> &'static str {
        "hdr"
    }
}
