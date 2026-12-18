//! ATI VCR1 decoder - port of `vcr1.c`.
//!
//! Literal port of `libavcodec/vcr1.c` (release/9.1): a 16-entry delta table
//! followed by per-line luma codes; lines with `y & 3 == 0` additionally
//! carry the 4:1:0 chroma row. Output is YUV410P.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VCR1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV410P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// ATI VCR1 decoder.
#[derive(Debug)]
pub struct Vcr1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for Vcr1Decoder {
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

impl Vcr1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w / 4;
        let ch = h / 4;
        if data.len() < 32 + h + w * h * 5 / 8 {
            return Err(AVERROR_EINVAL);
        }
        let mut bs = 0usize;
        let mut delta = [0i32; 16];
        for d in delta.iter_mut() {
            *d = data[bs] as i32;
            bs += 2;
        }
        let mut y_plane = vec![0u8; w * h];
        let mut u_plane = vec![0u8; cw * ch];
        let mut v_plane = vec![0u8; cw * ch];
        let mut offset = [0i32; 4];
        for y in 0..h {
            let luma_row = y * w;
            if y & 3 == 0 {
                let chroma_row = (y >> 2) * cw;
                let mut chroma = chroma_row;
                for o in offset.iter_mut() {
                    *o = data[bs] as i32;
                    bs += 1;
                }
                let mut off = offset[0] - delta[(data[bs + 2] & 0xF) as usize];
                let mut luma = luma_row;
                for _x in (0..w).step_by(4) {
                    off += delta[(data[bs + 2] & 0xF) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs + 2] >> 4) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs] & 0xF) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs] >> 4) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    u_plane[chroma] = data[bs + 3];
                    v_plane[chroma] = data[bs + 1];
                    chroma += 1;
                    bs += 4;
                }
            } else {
                let mut off = offset[y & 3] - delta[(data[bs + 2] & 0xF) as usize];
                let mut luma = luma_row;
                for _x in (0..w).step_by(8) {
                    off += delta[(data[bs + 2] & 0xF) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs + 2] >> 4) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs + 3] & 0xF) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs + 3] >> 4) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs] & 0xF) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs] >> 4) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs + 1] & 0xF) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    off += delta[(data[bs + 1] >> 4) as usize];
                    y_plane[luma] = off as u8;
                    luma += 1;
                    bs += 4;
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = AV_PIX_FMT_YUV410P;
        frame.linesize[0] = w as i32;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        Ok(frame)
    }
}

impl Decoder for Vcr1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width % 8 != 0 || par.height % 4 != 0 || par.width <= 0 || par.height <= 0 {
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
        AV_CODEC_ID_VCR1
    }

    fn name(&self) -> &'static str {
        "vcr1"
    }
}
