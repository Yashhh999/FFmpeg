//! Cirrus Logic AccuPak (CLJR) decoder — port of
//! `libavcodec/cljrdec.c` (YUV411P output).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CLJR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV411P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// CLJR decoder.
#[derive(Debug)]
pub struct CljrDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for CljrDecoder {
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

impl CljrDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() / h < w {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut y_plane = vec![0u8; w * h];
        let mut u_plane = vec![0u8; (w / 4) * h];
        let mut v_plane = vec![0u8; (w / 4) * h];
        let mut gb = GetBitContext::init_get_bits(data);
        let mut luma = 0usize;
        let mut cb = 0usize;
        let mut cr = 0usize;
        for _y in 0..h {
            let mut x = 0usize;
            while x < w {
                // upstream writes luma[3],luma[2],luma[1],luma[0] in that
                // order (left-to-right in stream = x+3,x+2,x+1,x+0)
                let v3 = ((gb.get_bits(5) * 33) >> 2) as u8;
                let v2 = ((gb.get_bits(5) * 33) >> 2) as u8;
                let v1 = ((gb.get_bits(5) * 33) >> 2) as u8;
                let v0 = ((gb.get_bits(5) * 33) >> 2) as u8;
                y_plane[luma] = v0;
                y_plane[luma + 1] = v1;
                y_plane[luma + 2] = v2;
                y_plane[luma + 3] = v3;
                luma += 4;
                u_plane[cb] = (gb.get_bits(6) << 2) as u8;
                cb += 1;
                v_plane[cr] = (gb.get_bits(6) << 2) as u8;
                cr += 1;
                x += 4;
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV411P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.linesize[1] = (w / 4) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.linesize[2] = (w / 4) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        Ok(frame)
    }
}

impl Decoder for CljrDecoder {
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
        AV_CODEC_ID_CLJR
    }

    fn name(&self) -> &'static str {
        "cljr"
    }
}
