//! Brute Force & Ignorance (BFI) decoder — port of
//! `libavcodec/bfi.c` (PAL8, persistent scratch buffer).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BFI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// BFI decoder.
#[derive(Debug)]
pub struct BfiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    dst: Vec<u8>,
    pal: [u32; 256],
    frame_num: i64,
    extradata: Vec<u8>,
}

impl Default for BfiDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            dst: Vec::new(),
            pal: [0; 256],
            frame_num: 0,
            extradata: Vec::new(),
        }
    }
}

impl BfiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        if self.dst.len() != w * h {
            self.dst = vec![0u8; w * h];
        }
        let mut key = false;
        if self.frame_num == 0 {
            key = true;
            if self.extradata.len() > 768 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..self.extradata.len() / 3 {
                let mut v = 0xFF00_0000u32;
                for j in 0..3 {
                    let byte = self.extradata[i * 3 + j] as u32;
                    let c = ((byte << 2) | (byte >> 4)) << (16 - 8 * j);
                    v += c;
                }
                self.pal[i] = v;
            }
        }
        let mut pos = 4usize;
        let mut getb = |pos: &mut usize| -> u8 {
            let v = data.get(*pos).copied().unwrap_or(0);
            *pos += 1;
            v
        };
        let frame_end = self.dst.len();
        let mut d = 0usize;
        const LENTAB: [usize; 4] = [0, 2, 0, 1];
        while d != frame_end {
            if pos >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let byte = getb(&mut pos);
            let code = (byte >> 6) as usize;
            let mut length = (byte & 0x3F) as usize;
            let mut offset = 0usize;
            if length == 0 {
                if code == 1 {
                    length = getb(&mut pos) as usize;
                    offset = getb(&mut pos) as usize | ((getb(&mut pos) as usize) << 8);
                } else {
                    length = getb(&mut pos) as usize | ((getb(&mut pos) as usize) << 8);
                    if code == 2 && length == 0 {
                        break;
                    }
                }
            } else if code == 1 {
                offset = getb(&mut pos) as usize;
            }
            if d + (length << LENTAB[code]) > frame_end {
                break;
            }
            match code {
                0 => {
                    if length >= data.len() - pos {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let n = length.min(data.len() - pos);
                    self.dst[d..d + n].copy_from_slice(&data[pos..pos + n]);
                    d += length;
                    pos += length;
                }
                1 => {
                    let mut len4 = length * 4;
                    if d < offset {
                        break;
                    }
                    let mut src = d - offset;
                    while len4 > 0 {
                        self.dst[d] = self.dst[src];
                        d += 1;
                        src += 1;
                        len4 -= 1;
                    }
                }
                2 => {
                    d += length;
                }
                _ => {
                    let c1 = getb(&mut pos);
                    let c2 = getb(&mut pos);
                    let mut l = length;
                    while l > 0 {
                        self.dst[d] = c1;
                        self.dst[d + 1] = c2;
                        d += 2;
                        l -= 1;
                    }
                }
            }
        }
        self.frame_num += 1;
        let mut pal = vec![0u8; 1024];
        for (i, v) in self.pal.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        if key {
            frame.flags |= 1;
        }
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.dst));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for BfiDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.extradata = par.extradata.clone();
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
        self.dst.clear();
        self.frame_num = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_BFI
    }

    fn name(&self) -> &'static str {
        "bfi"
    }
}
