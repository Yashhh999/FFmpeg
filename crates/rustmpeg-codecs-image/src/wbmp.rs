//! WBMP codec — port of `libavcodec/wbmpdec.c` (MONOBLACK) and
//! `libavcodec/wbmpenc.c`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WBMP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_MONOBLACK;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn getv(data: &[u8], pos: &mut usize) -> u32 {
    let mut v: u32 = 0;
    loop {
        let i = data.get(*pos).copied().unwrap_or(0);
        *pos += 1;
        v = (v << 7) | (i as u32 & 0x7F);
        if i & 0x80 == 0 {
            break;
        }
    }
    v
}

/// WBMP decoder.
#[derive(Debug)]
pub struct WbmpDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for WbmpDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl WbmpDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut pos = 0usize;
        if getv(data, &mut pos) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += 1;
        let width = getv(data, &mut pos) as usize;
        let height = getv(data, &mut pos) as usize;
        if width == 0 || height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rowbytes = (width + 7) / 8;
        let mut plane = vec![0u8; rowbytes * height];
        let n = rowbytes * height;
        let avail = data.len().saturating_sub(pos);
        let take = n.min(avail);
        plane[..take].copy_from_slice(&data[pos..pos + take]);
        let mut frame = AVFrame::new();
        frame.format = 10; // AV_PIX_FMT_MONOBLACK
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = rowbytes as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for WbmpDecoder {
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
        AV_CODEC_ID_WBMP
    }

    fn name(&self) -> &'static str {
        "wbmp"
    }
}

// ---------------------------------------------------------------------------
// Encoder - port of `libavcodec/wbmpenc.c`
// ---------------------------------------------------------------------------

/// `putv()` from wbmpenc.c: big-endian base-128 variable-length integer.
fn putv(out: &mut Vec<u8>, v: u32) {
    let mut vv: u32 = 0;
    let mut n: i32 = 0;
    while vv != v {
        let shift = 7 * n;
        let part = if shift < 32 { v & (0x7F << shift) } else { 0 };
        vv = vv.wrapping_add(part);
        n += 1;
    }
    loop {
        n -= 1;
        if n <= 0 {
            break;
        }
        let shift = 7 * n;
        let part = if shift < 32 { (v & (0x7F << shift)) >> shift } else { 0 };
        out.push(0x80 | part as u8);
    }
    out.push((v & 0x7F) as u8);
}

/// WBMP encoder (MONOBLACK).
#[derive(Debug)]
pub struct WbmpEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for WbmpEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
        }
    }
}

impl WbmpEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn encode(&self, p: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let wpad = (w + 7) / 8;
        let mut out = Vec::with_capacity(h * wpad + 32);
        putv(&mut out, 0);
        out.push(0);
        putv(&mut out, self.width as u32);
        putv(&mut out, self.height as u32);
        let linesize = p.linesize[0];
        if linesize == wpad as i32 {
            let src = p.plane(0);
            let end = h.checked_mul(wpad).ok_or(AVERROR_INVALIDDATA)?;
            let row = src.get(..end).ok_or(AVERROR_INVALIDDATA)?;
            out.extend_from_slice(row);
        } else {
            if linesize <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let linesize = linesize as usize;
            let src = p.plane(0);
            for j in 0..h {
                let start = j.checked_mul(linesize).ok_or(AVERROR_INVALIDDATA)?;
                let end = start.checked_add(wpad).ok_or(AVERROR_INVALIDDATA)?;
                let row = src.get(start..end).ok_or(AVERROR_INVALIDDATA)?;
                out.extend_from_slice(row);
            }
        }
        Ok(out)
    }
}

impl Encoder for WbmpEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_MONOBLACK || par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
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
        AV_CODEC_ID_WBMP
    }

    fn name(&self) -> &'static str {
        "wbmp"
    }
}
