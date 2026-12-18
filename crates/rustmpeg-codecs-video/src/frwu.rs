//! Forward Uncompressed (FRWU) decoder - port of `frwu.c`.
//!
//! Literal port of `libavcodec/frwu.c` (release/9.1). Packets start with the
//! little-endian marker `FRW1` followed by two field records
//! (`u32 flags`, `u32 field_size`, payload). Each field payload holds every
//! other line of the UYVY422 frame (even lines go to field 0, odd lines to
//! field 1 by default). `change_field_order` mirrors the private AVOption of
//! the C decoder.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FRWU;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_UYVY422;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `MKTAG('F','R','W','1')` read as a little-endian u32.
const FRW1: u32 = u32::from_le_bytes(*b"FRW1");

/// Forward Uncompressed decoder.
#[derive(Debug)]
pub struct FrwuDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    change_field_order: bool,
}

impl Default for FrwuDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            change_field_order: false,
        }
    }
}

impl FrwuDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `change_field_order` AVOption (default off).
    pub fn set_change_field_order(&mut self, value: bool) {
        self.change_field_order = value;
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        if data.len() < width * 2 * height + 4 + 2 * 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if u32::from_le_bytes([data[0], data[1], data[2], data[3]]) != FRW1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let linesize = width * 2;
        let mut plane = vec![0u8; linesize * height];
        let mut pos = 4usize;
        for field in 0..2usize {
            let field_h = (height + (1 - field)) >> 1;
            let min_field_size = width * 2 * field_h;
            if data.len() - pos < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += 4; // flags? 0x80 == bottom field maybe
            let field_size =
                u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                    as usize;
            pos += 4;
            if field_size < min_field_size || data.len() - pos < field_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut dst_row = if (field != 0) ^ self.change_field_order {
                1usize
            } else if self.change_field_order {
                2usize
            } else {
                0usize
            };
            for i in 0..field_h {
                if self.change_field_order && field == 1 && i == field_h - 1 {
                    dst_row = 0;
                }
                let dst = dst_row * linesize;
                // With change_field_order the C decoder can write past the
                // frame for odd heights (buffer overflow, UB); skip writes
                // that fall outside the visible frame instead.
                if dst + linesize <= plane.len() {
                    plane[dst..dst + linesize].copy_from_slice(&data[pos..pos + linesize]);
                }
                pos += linesize;
                dst_row += 2;
            }
            pos += field_size - min_field_size;
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = AV_PIX_FMT_UYVY422;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for FrwuDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 1 != 0 {
            return Err(AVERROR_EINVAL);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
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
                let frame = self.decode(pkt.data())?;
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
        AV_CODEC_ID_FRWU
    }

    fn name(&self) -> &'static str {
        "frwu"
    }
}
