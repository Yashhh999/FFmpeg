//! Auravision Aura 2 decoder — port of `libavcodec/aura.c`
//! (delta-table YUV422 prediction).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AURA2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// AURA2 decoder.
#[derive(Debug)]
pub struct Aura2Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for Aura2Decoder {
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

impl Aura2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        if data.len() != 48 + h * w {
            return Err(AVERROR_INVALIDDATA);
        }
        let delta: Vec<i32> = data[16..32].iter().map(|&b| b as i8 as i32).collect();
        let mut buf = 48usize;
        let mut y_plane = vec![0u8; w * h];
        let mut u_plane = vec![0u8; (w / 2) * h];
        let mut v_plane = vec![0u8; (w / 2) * h];
        for row in 0..h {
            let yb = row * w;
            let ub = row * (w / 2);
            let mut val = data[buf] as i32;
            buf += 1;
            u_plane[ub] = (val & 0xF0) as u8;
            y_plane[yb] = ((val << 4) & 0xFF) as u8;
            val = data[buf] as i32;
            buf += 1;
            v_plane[ub] = (val & 0xF0) as u8;
            y_plane[yb + 1] = (y_plane[yb] as i32 + delta[(val & 0xF) as usize]) as u8;
            let mut x = 1usize;
            while x < w / 2 {
                val = data[buf] as i32;
                buf += 1;
                u_plane[ub + x] = (u_plane[ub + x - 1] as i32 + delta[(val >> 4) as usize]) as u8;
                y_plane[yb + 2 * x] = (y_plane[yb + 2 * x - 1] as i32 + delta[(val & 0xF) as usize]) as u8;
                val = data[buf] as i32;
                buf += 1;
                v_plane[ub + x] = (v_plane[ub + x - 1] as i32 + delta[(val >> 4) as usize]) as u8;
                y_plane[yb + 2 * x + 1] = (y_plane[yb + 2 * x] as i32 + delta[(val & 0xF) as usize]) as u8;
                x += 1;
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV422P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.linesize[1] = (w / 2) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.linesize[2] = (w / 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        Ok(frame)
    }
}

impl Decoder for Aura2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 3 != 0 {
            return Err(-22);
        }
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
        AV_CODEC_ID_AURA2
    }

    fn name(&self) -> &'static str {
        "aura2"
    }
}
