//! Miro `VideoXL` decoder — port of `libavcodec/xl.c`.
//!
//! The bitstream is a sequence of 4-byte little-endian words (word-swapped)
//! stored right-to-left within each row and rows stored bottom-up. Each word
//! codes four luma deltas plus two chroma deltas through `xl_table`; the
//! first group of a row is absolute (`<< 2`) and later groups accumulate.
//! Output is `YUV411P` (4:1:1).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VIXL;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV411P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `xl_table[32]` (xl.c).
const XL_TABLE: [i32; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 20, 25, 34, 46, 64, 82, 94, 103, 108, 113, 116, 119, 120,
    121, 122, 123, 124, 125, 126, 127,
];

/// Miro VideoXL decoder.
#[derive(Debug, Default)]
pub struct XlDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl XlDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame(&self, buf: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;

        if width % 4 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if buf.len() < (width as usize).saturating_mul(height as usize) {
            return Err(AVERROR_INVALIDDATA);
        }

        let w = width as usize;
        let h = height as usize;
        let cw = w / 4; // 4:1:1 chroma width
        let stride = width - 4;

        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; cw * h];
        let mut v = vec![0u8; cw * h];

        // `buf` is a signed pointer in C: it walks backwards inside a row,
        // then jumps forward. Model the exact position with an isize.
        let mut pos: isize = 0;
        for i in 0..h {
            pos += stride as isize;
            let mut y3 = 0i32;
            let mut c0 = 0i32;
            let mut c1 = 0i32;
            let mut j = 0usize;
            while j < w {
                let at = usize::try_from(pos).map_err(|_| AVERROR_INVALIDDATA)?;
                let bytes = buf.get(at..at + 4).ok_or(AVERROR_INVALIDDATA)?;
                let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                pos -= 4;
                let mut val = ((raw >> 16) & 0xFFFF) | ((raw & 0xFFFF) << 16);

                let y0 = if j == 0 {
                    ((val & 0x1F) as i32) << 2
                } else {
                    y3.wrapping_add(XL_TABLE[(val & 0x1F) as usize])
                };
                val >>= 5;
                let y1 = y0.wrapping_add(XL_TABLE[(val & 0x1F) as usize]);
                val >>= 5;
                let y2 = y1.wrapping_add(XL_TABLE[(val & 0x1F) as usize]);
                val >>= 6; // align to word
                y3 = y2.wrapping_add(XL_TABLE[(val & 0x1F) as usize]);
                val >>= 5;
                if j == 0 {
                    c0 = ((val & 0x1F) as i32) << 2;
                } else {
                    c0 = c0.wrapping_add(XL_TABLE[(val & 0x1F) as usize]);
                }
                val >>= 5;
                if j == 0 {
                    c1 = ((val & 0x1F) as i32) << 2;
                } else {
                    c1 = c1.wrapping_add(XL_TABLE[(val & 0x1F) as usize]);
                }

                let row = i * w;
                y[row + j] = (y0 << 1) as u8;
                y[row + j + 1] = (y1 << 1) as u8;
                y[row + j + 2] = (y2 << 1) as u8;
                y[row + j + 3] = (y3 << 1) as u8;

                let c = i * cw + (j >> 2);
                u[c] = (c0 << 1) as u8;
                v[c] = (c1 << 1) as u8;

                j += 4;
            }
            pos += (width + 4) as isize;
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV411P;
        frame.width = width;
        frame.height = height;
        frame.linesize[0] = width;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        frame.pict_type = rustmpeg_util::frame::picture_type::I;
        Ok(frame)
    }
}

impl Decoder for XlDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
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
                let frame = self.decode_frame(pkt.data())?;
                self.queue.push_back(frame);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VIXL
    }

    fn name(&self) -> &'static str {
        "xl"
    }
}
