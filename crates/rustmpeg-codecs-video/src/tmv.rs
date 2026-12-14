//! 8088flex TMV decoder — port of `libavcodec/tmv.c`
//! (CGA font text cells, PAL8).

use crate::cga_font::CGA_FONT;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TMV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const CGA_PALETTE: [u32; 16] = [
    0xFF000000, 0xFF0000AA, 0xFF00AA00, 0xFF00AAAA, 0xFFAA0000, 0xFFAA00AA, 0xFFAA5500, 0xFFAAAAAA,
    0xFF555555, 0xFF5555FF, 0xFF55FF55, 0xFF55FFFF, 0xFFFF5555, 0xFFFF55FF, 0xFFFFFF55, 0xFFFFFFFF,
];

/// TMV decoder.
#[derive(Debug)]
pub struct TmvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for TmvDecoder {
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

impl TmvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let char_cols = (self.width as usize) >> 3;
        let char_rows = (self.height as usize) >> 3;
        if data.len() < 2 * char_rows * char_cols {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let mut plane = vec![0u8; w * h];
        let mut src = 0usize;
        for cy in 0..char_rows {
            for cx in 0..char_cols {
                let c = data[src] as usize;
                src += 1;
                let bg = data[src] >> 4;
                let fg = data[src] & 0xF;
                src += 1;
                for row in 0..8 {
                    let bits = CGA_FONT[c * 8 + row];
                    let base = (cy * 8 + row) * w + cx * 8;
                    for col in 0..8 {
                        plane[base + col] = if bits & (0x80 >> col) != 0 { fg } else { bg };
                    }
                }
            }
        }
        let mut pal = vec![0u8; 1024];
        for (i, v) in CGA_PALETTE.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for TmvDecoder {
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
        AV_CODEC_ID_TMV
    }

    fn name(&self) -> &'static str {
        "tmv"
    }
}
