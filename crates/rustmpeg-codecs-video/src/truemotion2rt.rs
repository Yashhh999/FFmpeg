//! Duck TrueMotion 2.0 Real Time decoder - literal port of
//! `libavcodec/truemotion2rt.c`.
//!
//! The packet header is XOR-scrambled; the payload is a little-endian bit
//! stream of delta-coded YUV410P samples (Y plane first, then U, then V)
//! with optional horizontal 2x scaling. Post-processing expands the value
//! range around 128.
//!
//! C integer semantics are preserved (`av_clip_uint8`, truncating division,
//! and the modulo-256 accumulation of the chroma post-pass). The LE bit
//! reader is the checked `GetBitContext` port: reads past the packet end
//! return zero bits, exactly like upstream's zero-padded packet buffer, so
//! truncated input can never panic.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEMOTION2RT;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV410P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const DELTA_TAB2: [i16; 4] = [5, -7, 36, -36];

const DELTA_TAB3: [i16; 8] = [2, -3, 8, -8, 18, -18, 36, -36];

const DELTA_TAB4: [i16; 16] = [
    1, -1, 2, -3, 8, -8, 18, -18, 36, -36, 54, -54, 96, -96, 144, -144,
];

const DELTA_TABS: [&[i16]; 3] = [&DELTA_TAB2, &DELTA_TAB3, &DELTA_TAB4];

/// `AVERROR(EINVAL)` (ff_set_dimensions failure).
const AVERROR_EINVAL: i32 = -22;

/// `av_image_check_size()` for the dimensions this decoder accepts: both
/// positive and the row/picture arithmetic inside `int`.
fn image_check_size(w: i32, h: i32) -> Result<(), i32> {
    let w = i64::from(w);
    let h = i64::from(h);
    let stride = 8 * w + 128 * 8;
    if w <= 0
        || h <= 0
        || w > i64::from(i32::MAX)
        || h > i64::from(i32::MAX)
        || stride >= i64::from(i32::MAX)
        || stride * (h + 128) >= i64::from(i32::MAX)
    {
        return Err(AVERROR_EINVAL);
    }
    Ok(())
}

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    if (a as u32) < 256 {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

#[inline]
fn rl16(buf: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
    ])
}

/// Duck TrueMotion 2.0 Real Time decoder.
#[derive(Debug)]
pub struct TrueMotion2RtDecoder {
    width: i32,
    height: i32,
    delta_size: i32,
    hscale: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for TrueMotion2RtDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            delta_size: 0,
            hscale: 1,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl TrueMotion2RtDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `truemotion2rt_decode_header`: returns the header size in bytes.
    fn decode_header(&mut self, buf: &[u8]) -> Result<usize, i32> {
        if buf.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let header_size = (((buf[0] >> 5) | (buf[0] << 3)) & 0x7f) as usize;
        if header_size < 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        if header_size + 1 > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut header_buffer = [0u8; 128];
        for i in 1..header_size {
            header_buffer[i - 1] = buf[i] ^ buf[i + 1];
        }

        self.delta_size = header_buffer[1] as i32;
        self.hscale = 1 + i32::from(header_buffer[3] != 0);
        if self.delta_size < 2 || self.delta_size > 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        let height = rl16(&header_buffer, 5) as i32;
        let width = rl16(&header_buffer, 7) as i32;

        // `ff_set_dimensions`.
        image_check_size(width, height)?;
        self.width = width;
        self.height = height;
        Ok(header_size)
    }

    fn get_buffer(&self) -> Result<AVFrame, i32> {
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let cw = (w + 3) >> 2;
        let ch = (h + 3) >> 2;
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV410P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = self.width;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        frame.buf[0] = Some(AVBuffer::new(w * h));
        frame.buf[1] = Some(AVBuffer::new(cw * ch));
        frame.buf[2] = Some(AVBuffer::new(cw * ch));
        Ok(frame)
    }

    fn decode_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let header_size = self.decode_header(data)?;

        // Upstream guards against an absurdly large frame for the packet.
        let w = self.width.max(0) as i64;
        let h = self.height.max(0) as i64;
        let hs = i64::from(self.hscale);
        let ds = i64::from(self.delta_size);
        if (w + hs - 1) / hs * h * ds > data.len() as i64 * 8 * 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetBitContext::init_get_bits(&data[header_size..]);
        let frame = self.get_buffer()?;
        let mut frame = frame;
        let delta_mode = (self.delta_size - 2) as usize;
        let delta_tab = DELTA_TABS[delta_mode];
        let bits = self.delta_size;
        let hscale = self.hscale.max(1) as usize;

        gb.skip_bits(32);

        let (width, height) = (self.width.max(0) as usize, self.height.max(0) as usize);

        // Y plane.
        {
            let stride = frame.linesize[0].max(0) as usize;
            let dst = frame.plane_mut(0);
            for y in 0..height {
                let row = y * stride;
                let mut diff = 0i32;
                for x in (0..width).step_by(hscale) {
                    diff += delta_tab[gb.get_bits_le(bits) as usize] as i32;
                    let base = if y > 0 { dst[row - stride + x] as i32 } else { 0 };
                    dst[row + x] = clip_uint8(base.wrapping_add(diff));
                }
            }
            if hscale > 1 {
                for y in 0..height {
                    let row = y * stride;
                    for x in (1..width).step_by(hscale) {
                        dst[row + x] = dst[row + x - 1];
                    }
                }
            }
            for y in 0..height {
                let row = y * stride;
                for x in 0..width {
                    let v = dst[row + x] as i32;
                    dst[row + x] = clip_uint8(v + (v - 128) / 3);
                }
            }
        }

        // U then V planes (same shape).
        for plane in 1..=2usize {
            let stride = frame.linesize[plane].max(0) as usize;
            let cw = width >> 2;
            let ch = height >> 2;
            let dst = frame.plane_mut(plane);
            for y in 0..ch {
                let row = y * stride;
                let mut diff = 0i32;
                for x in (0..cw).step_by(hscale) {
                    diff += delta_tab[gb.get_bits_le(bits) as usize] as i32;
                    let base = if y > 0 { dst[row - stride + x] as i32 } else { 128 };
                    dst[row + x] = clip_uint8(base.wrapping_add(diff));
                }
            }
            if hscale > 1 {
                for y in 0..ch {
                    let row = y * stride;
                    for x in (1..cw).step_by(hscale) {
                        dst[row + x] = dst[row + x - 1];
                    }
                }
            }
            for y in 0..ch {
                let row = y * stride;
                for x in 0..cw {
                    // No clip in C: `dst[x] += (dst[x] - 128) / 8` wraps mod 256.
                    let v = dst[row + x] as i32;
                    dst[row + x] = (v + (v - 128) / 8) as u8;
                }
            }
        }

        Ok(frame)
    }
}

impl Decoder for TrueMotion2RtDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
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
                let frame = self.decode_inner(pkt.data())?;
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
        AV_CODEC_ID_TRUEMOTION2RT
    }

    fn name(&self) -> &'static str {
        "truemotion2rt"
    }
}
