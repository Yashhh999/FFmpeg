//! Avid Meridien Uncompressed (AVUI) decoder — port of
//! `libavcodec/avuidec.c` (YUVA422P output).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVUI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA422P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// AVUI decoder.
#[derive(Debug)]
pub struct AvuiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bits_per_coded_sample: i32,
    extradata: Vec<u8>,
}

impl Default for AvuiDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            bits_per_coded_sample: 0,
            extradata: Vec::new(),
        }
    }
}

impl AvuiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut interlaced: usize = 1;
        let mut ed = self.extradata.as_slice();
        while ed.len() >= 24 {
            let atom_size = u32::from_be_bytes(ed[0..4].try_into().unwrap()) as usize;
            if &ed[4..16] == b"APRGAPRG0001" {
                interlaced = if ed[19] != 1 { 1 } else { 0 };
                break;
            }
            if atom_size > 0 && atom_size <= ed.len() {
                ed = &ed[atom_size..];
            } else {
                break;
            }
        }
        let skip: usize = if self.height == 486 { 10 } else { 16 };
        let opaque_length = 2 * w * (h + skip) + 4 * interlaced;
        if data.len() < opaque_length {
            return Err(-22); // AVERROR(EINVAL)
        }
        let transparent = self.bits_per_coded_sample == 32 && data.len() >= opaque_length * 2 + 4;
        let mut srca = opaque_length + 5;
        let mut src = 0usize;
        if interlaced == 0 {
            src += w * skip;
            srca += w * skip;
        }
        let cw = w / 2;
        let ch = h >> interlaced;
        let mut planes: Vec<Vec<u8>> = vec![
            vec![0u8; w * h],
            vec![0u8; cw * h],
            vec![0u8; cw * h],
            vec![0u8; w * h],
        ];
        for i in 0..=interlaced {
            src += w * skip;
            srca += w * skip;
            let row0 = if interlaced == 1 && self.height == 486 {
                (1 - i as i64) as usize
            } else {
                i
            };
            for j in 0..ch {
                let row = row0 + j * (interlaced + 1);
                let ybase = row * w;
                let ubase = row * cw;
                for k in 0..cw {
                    planes[1][ubase + k] = data[src];
                    src += 1;
                    planes[0][ybase + 2 * k] = data[src];
                    src += 1;
                    planes[3][ybase + 2 * k] = 0xFFu8.wrapping_sub(if transparent {
                        let v = data[srca];
                        srca += 1;
                        v
                    } else {
                        0
                    });
                    srca += 1;
                    planes[2][ubase + k] = data[src];
                    src += 1;
                    planes[0][ybase + 2 * k + 1] = data[src];
                    src += 1;
                    planes[3][ybase + 2 * k + 1] = 0xFFu8.wrapping_sub(if transparent {
                        let v = data[srca];
                        srca += 1;
                        v
                    } else {
                        0
                    });
                    srca += 1;
                }
            }
            src += 4;
            srca += 4;
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUVA422P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&planes[0]));
        frame.linesize[1] = cw as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&planes[1]));
        frame.linesize[2] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&planes[2]));
        frame.linesize[3] = w as i32;
        frame.buf[3] = Some(AVBuffer::from_bytes(&planes[3]));
        Ok(frame)
    }
}

impl Decoder for AvuiDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.bits_per_coded_sample = par.bits_per_coded_sample;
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AVUI
    }

    fn name(&self) -> &'static str {
        "avui"
    }
}
