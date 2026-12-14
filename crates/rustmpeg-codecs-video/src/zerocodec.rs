//! ZeroCodec lossless decoder - port of zerocodec.c.
//! Note: upstream inflates row-by-row from one zlib stream; this port
//! inflates the whole stream once (rows are contiguous in output order
//! bottom-up), which is equivalent for full-row flushes.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ZEROCODEC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct ZeroCodecDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    prev: Vec<u8>,
    have_prev: bool,
}

impl ZeroCodecDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let is_key = pkt.flags & 1 != 0;
        if !is_key && !self.have_prev {
            return Err(AVERROR_INVALIDDATA);
        }
        let inflated = inflate_zlib(pkt.data()).map_err(|_| AVERROR_INVALIDDATA)?;
        let row_len = (width * 2) as usize;
        if inflated.len() < row_len * height as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut out = vec![0u8; row_len * height as usize];
        for i in 0..height as usize {
            // C writes rows bottom-up: dst starts at last row, stepping up.
            let dst_row = height as usize - 1 - i;
            let src_off = i * row_len;
            let dst_off = dst_row * row_len;
            out[dst_off..dst_off + row_len].copy_from_slice(&inflated[src_off..src_off + row_len]);
            if !is_key {
                let prev_off = dst_off;
                for j in 0..row_len {
                    if out[dst_off + j] == 0 {
                        out[dst_off + j] = self.prev[prev_off + j];
                    }
                }
            }
        }
        self.prev = out.clone();
        self.have_prev = true;
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 15; // UYVY422
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = width * 2;
        Ok(frame)
    }
}

impl Decoder for ZeroCodecDecoder {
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
                self.have_prev = false;
                self.prev.clear();
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let f = self.decode(pkt)?;
                self.queue.push_back(f);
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ZEROCODEC
    }
    fn name(&self) -> &'static str {
        "zerocodec"
    }
}
