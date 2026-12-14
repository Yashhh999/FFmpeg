//! PGX (JPEG2000 test format) decoder - port of pgxdec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PGX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct PgxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl PgxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_number(data: &[u8], pos: &mut usize) -> Result<i32, i32> {
        let mut number: i32 = 0;
        loop {
            if *pos >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let digit = data[*pos];
            *pos += 1;
            if digit == b' ' || digit == 0x0A || digit == 0x0D {
                break;
            }
            if !(b'0'..=b'9').contains(&digit) {
                return Err(AVERROR_INVALIDDATA);
            }
            let temp = 10i64 * number as i64 + (digit - b'0') as i64;
            if temp > i32::MAX as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            number = temp as i32;
        }
        Ok(number)
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = 6usize;
        let mut sign = false;
        if pos < data.len() && data[pos] == b'+' {
            sign = false;
            pos += 1;
        } else if pos < data.len() && data[pos] == b'-' {
            sign = true;
            pos += 1;
        }
        if pos < data.len() && data[pos] == b' ' {
            pos += 1;
        }
        let depth = Self::get_number(data, &mut pos)?;
        let width = Self::get_number(data, &mut pos)?;
        let height = Self::get_number(data, &mut pos)?;
        if pos < data.len() && data[pos] == 0x0A {
            pos += 1;
        }
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (bpp, fmt): (usize, i32) = if depth > 0 && depth <= 8 {
            (8, 8) // GRAY8
        } else if depth > 0 && depth <= 16 {
            (16, rustmpeg_util::av_pix_fmt_from_name("gray16le").unwrap_or(-1))
        } else {
            return Err(-1105392692);
        };
        let need = (width * height) as usize * (bpp / 8);
        if data.len() - pos < need {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut out = Vec::with_capacity(need);
        if bpp == 8 {
            let offset = if sign { 1 << (8 - 1) } else { 0 };
            for i in 0..need {
                let v = ((data[pos + i] as u32) << (8 - depth)) ^ offset;
                out.push(v as u8);
            }
        } else {
            let offset = if sign { 1 << (16 - 1) } else { 0 };
            for i in 0..(width * height) as usize {
                let raw = u16::from_be_bytes([data[pos + i * 2], data[pos + i * 2 + 1]]) as u32;
                let v = (raw << (16 - depth)) ^ offset;
                out.extend((v as u16).to_le_bytes());
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = width * (bpp / 8) as i32;
        Ok(frame)
    }
}

impl Decoder for PgxDecoder {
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
                let f = self.decode(pkt.data())?;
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
        AV_CODEC_ID_PGX
    }
    fn name(&self) -> &'static str {
        "pgx"
    }
}
