//! LOCO decoder — port of `libavcodec/loco.c`
//! (adaptive Rice/Golomb-JPEG-LS planes with LOCO-I predictor).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LOCO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

struct Rice {
    save: i32,
    run: i32,
    run2: i32,
    sum: i32,
    count: i32,
}

impl Rice {
    fn param(&self) -> i32 {
        let mut cnt = 0;
        let mut val = self.count;
        while self.sum > val && cnt < 9 {
            val <<= 1;
            cnt += 1;
        }
        cnt
    }
    fn update(&mut self, val: i32) {
        self.sum += val;
        self.count += 1;
        if self.count == 16 {
            self.sum >>= 1;
            self.count >>= 1;
        }
    }
    fn get_ur(&self, gb: &mut GetBitContext, k: i32) -> i32 {
        // get_ur_golomb_jpegls: unary zeros count i, then k bits
        loco_golomb::get_ur_golomb_jpegls(gb, k)
    }
    fn get(&mut self, gb: &mut GetBitContext, lossy: i32) -> i32 {
        if self.run > 0 {
            self.run -= 1;
            self.update(0);
            return 0;
        }
        if gb.bits_left() < 1 {
            return i32::MIN;
        }
        let mut v = self.get_ur(gb, self.param());
        if v < 0 {
            return i32::MIN;
        }
        self.update((v + 1) >> 1);
        if v == 0 {
            if self.save >= 0 {
                let run = self.get_ur(gb, 2);
                if run < 0 {
                    return i32::MIN;
                }
                self.run = run;
                if self.run > 1 {
                    self.save += self.run + 1;
                } else {
                    self.save -= 3;
                }
            } else {
                self.run2 += 1;
            }
        } else {
            v = ((v >> 1) + lossy) ^ -(v & 1);
            if self.run2 > 0 {
                if self.run2 > 2 {
                    self.save += self.run2;
                } else {
                    self.save -= 3;
                }
                self.run2 = 0;
            }
        }
        v
    }
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// LOCO decoder.
#[derive(Debug)]
pub struct LocoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    lossy: i32,
    mode: i32,
    pix_fmt: i32,
}

impl Default for LocoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            lossy: 0,
            mode: 0,
            pix_fmt: -1,
        }
    }
}

impl LocoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_plane(&self, data: &mut [u8], stride: i64, buf: &[u8]) -> Result<usize, i32> {
        // data indexes within the plane slice with row stride (may be
        // negative handled by caller passing bottom-up slice + neg stride
        // simulated via reversed iteration in decode_frame_inner)
        let _ = (data, stride, buf);
        Err(AVERROR_INVALIDDATA)
    }

    fn decode_plane_fwd(&self, plane: &mut [u8], pw: usize, ph: usize, bytes: &[u8]) -> Result<usize, i32> {
        if bytes.is_empty() {
            return Err(-1);
        }
        let mut gb = GetBitContext::init_get_bits(bytes);
        let mut rc = Rice { save: 0, run: 0, run2: 0, sum: 8, count: 1 };
        let lossy = self.lossy;
        let get = |rc: &mut Rice, gb: &mut GetBitContext| -> Result<i32, i32> {
            let v = rc.get(gb, lossy);
            if v == i32::MIN {
                Err(AVERROR_INVALIDDATA)
            } else {
                Ok(v)
            }
        };
        plane[0] = (128 + get(&mut rc, &mut gb)?) as u8;
        for i in 1..pw {
            let v = get(&mut rc, &mut gb)?;
            plane[i] = plane[i - 1].wrapping_add(v as u8);
        }
        for j in 1..ph {
            let base = j * pw;
            let prev = base - pw;
            let v = get(&mut rc, &mut gb)?;
            plane[base] = plane[prev].wrapping_add(v as u8);
            for i in 1..pw {
                let v = get(&mut rc, &mut gb)?;
                let a = plane[prev + i] as i32;
                let b = plane[base + i - 1] as i32;
                let c = plane[prev + i - 1] as i32;
                let pred = mid_pred(a, a + b - c, b);
                plane[base + i] = (pred + v) as u8;
            }
        }
        Ok(((gb.get_bits_count() + 7) >> 3) as usize)
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut frame = AVFrame::new();
        frame.format = self.pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        let mut buf = data;
        let mode = self.mode;
        // plane specs: (output plane, pw, ph, reverse)
        let specs: Vec<(usize, usize, usize, bool)> = match mode {
            -1 | 1 | 2 => vec![(0, w, h, false), (1, w / 2, h, false), (2, w / 2, h, false)],
            -4 | 5 => vec![(0, w, h, false), (2, w / 2, h / 2, false), (1, w / 2, h / 2, false)],
            -2 | 3 => vec![(1, w, h, true), (0, w, h, true), (2, w, h, true)],
            -3 | 4 => vec![(1, w, h, true), (0, w, h, true), (2, w, h, true), (3, w, h, true)],
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h]; 4];
        for &(pi, pw, ph, rev) in &specs {
            if buf.is_empty() {
                return Err(-22);
            }
            if rev {
                // decode into temp top-down, then flip rows (upstream
                // decodes bottom-up directly; result identical)
                let mut tmp = vec![0u8; pw * ph];
                let consumed = self.decode_plane_fwd(&mut tmp, pw, ph, buf)?;
                if ph > 0 {
                    for r in 0..ph {
                        planes[pi][r * pw..(r + 1) * pw]
                            .copy_from_slice(&tmp[(ph - 1 - r) * pw..(ph - r) * pw]);
                    }
                }
                if w & 1 == 1 && matches!(mode, -2 | 3) {
                    rotate_faulty(&mut planes[pi], pw, ph);
                }
                buf = &buf[consumed.min(buf.len())..];
            } else {
                let consumed = self.decode_plane_fwd(&mut planes[pi][..pw * ph], pw, ph, buf)?;
                buf = &buf[consumed.min(buf.len())..];
            }
        }
        for p in 0..specs.len() {
            let pw = specs[p].1;
            frame.linesize[p] = pw as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }
}

fn rotate_faulty(plane: &mut [u8], width: usize, height: usize) {
    // upstream rotate_faulty_loco on bottom-up data with stride=-linesize;
    // applied after our flip gives the equivalent transform on top-down
    // rows reversed: emulate by reversing row order, rotating, reversing.
    let rev_rows = |p: &mut [u8]| {
        for y in 0..height / 2 {
            for x in 0..width {
                p.swap(y * width + x, (height - 1 - y) * width + x);
            }
        }
    };
    rev_rows(plane);
    for y in 1..height {
        if width >= y {
            plane.copy_within(y * width + y..y * width + width, y * width);
            for k in 0..y {
                plane[y * width + (width - y) + k] = plane[(y + 1) * width + k];
            }
        }
    }
    rev_rows(plane);
}

impl Decoder for LocoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let version = i32::from_le_bytes(ed[0..4].try_into().unwrap());
        self.lossy = match version {
            1 => 0,
            _ => i32::from_le_bytes(ed[8..12].try_into().unwrap()),
        };
        if self.lossy as u32 > 65536 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mode = i32::from_le_bytes(ed[4..8].try_into().unwrap());
        self.pix_fmt = match self.mode {
            -1 | 1 | 2 => AV_PIX_FMT_YUV422P,
            -2 | 3 => AV_PIX_FMT_GBRP,
            -4 | 5 => AV_PIX_FMT_YUV420P,
            -3 | 4 => AV_PIX_FMT_GBRAP,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        self.width = par.width;
        self.height = par.height;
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
        AV_CODEC_ID_LOCO
    }

    fn name(&self) -> &'static str {
        "loco"
    }
}

mod loco_golomb {
    use rustmpeg_bitstream::reader::GetBitContext;
    /// `get_ur_golomb_jpegls(gb, k, INT_MAX, 0)`: count leading zero bits
    /// (unary), then read k bits; value = (zeros << k) + bits. Returns -1
    /// when the unary prefix exceeds the limit guard (32 here via stream end).
    pub fn get_ur_golomb_jpegls(gb: &mut GetBitContext, k: i32) -> i32 {
        let mut i = 0i32;
        while gb.get_bits1() == 0 {
            i += 1;
            if i > 31 {
                return -1;
            }
        }
        // get_bits1 consumed the terminating 1
        let v = if k > 0 { gb.get_bits(k) as i32 } else { 0 };
        (i << k) + v
    }
}
