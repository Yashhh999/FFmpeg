//! V.Flash PTX decoder — port of `libavcodec/ptx.c` (raw BGR555LE rows).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PTX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR555LE;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// PTX decoder.
#[derive(Debug)]
pub struct PtxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PtxDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PtxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        let le16 = |o: usize| u16::from_le_bytes([data[o], data[o + 1]]) as usize;
        let offset = le16(0);
        let w = le16(8);
        let h = le16(10);
        let bpp = le16(12) >> 3;
        if bpp != 2 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if data.len() < offset {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = offset;
        if data.len() - pos < w * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut plane = vec![0u8; w * h * 2];
        for y in 0..h {
            if data.len() - pos < w * 2 {
                break;
            }
            plane[y * w * 2..y * w * 2 + w * 2].copy_from_slice(&data[pos..pos + w * 2]);
            pos += w * 2;
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_BGR555LE;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = (w * 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for PtxDecoder {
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
        AV_CODEC_ID_PTX
    }

    fn name(&self) -> &'static str {
        "ptx"
    }
}
