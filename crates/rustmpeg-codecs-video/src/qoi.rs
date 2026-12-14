//! QOI image decoder — port of `libavcodec/qoidec.c`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QOI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_RGB24, AV_PIX_FMT_RGBA};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const QOI_OP_INDEX: u8 = 0x00;
const QOI_OP_DIFF: u8 = 0x40;
const QOI_OP_LUMA: u8 = 0x80;
const QOI_OP_RUN: u8 = 0xc0;
const QOI_OP_RGB: u8 = 0xfe;
const QOI_OP_RGBA: u8 = 0xff;
const QOI_MASK_2: u8 = 0xc0;

fn color_hash(px: &[u8; 4]) -> usize {
    (px[0] as usize * 3 + px[1] as usize * 5 + px[2] as usize * 7 + px[3] as usize * 11) & 63
}

/// QOI decoder.
#[derive(Debug)]
pub struct QoiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for QoiDecoder {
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

impl QoiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = i32::from_be_bytes(data[4..8].try_into().unwrap());
        let height = i32::from_be_bytes(data[8..12].try_into().unwrap());
        let channels = data[12];
        let space = data[13];
        // color_trc side effect (space==1 -> LINEAR) has no frame field in
        // our AVFrame; color range is carried on codecpar by callers.
        match space {
            0 | 1 => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = width;
        self.height = height;
        let pix_fmt = match channels {
            3 => AV_PIX_FMT_RGB24,
            4 => AV_PIX_FMT_RGBA,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let w = width as usize;
        let h = height as usize;
        let ch = channels as usize;
        let stride = w * ch;
        let mut plane = vec![0u8; stride * h];

        let mut index = [[0u8; 4]; 64];
        let mut px = [0u8, 0, 0, 255];
        let mut run: i32 = 0;
        let mut pos = 14usize; // 4 magic + 4 w + 4 h + 1 ch + 1 space
        let len = (w as u64) * (h as u64) * (channels as u64);
        let mut dst_off = 0usize;
        let mut off_x = 0usize;
        let mut n: u64 = 0;
        while n < len {
            if off_x >= w {
                off_x = 0;
                dst_off += stride;
            }
            if run > 0 {
                run -= 1;
            } else if data.len() - pos > 4 {
                let chunk = data[pos];
                pos += 1;
                if chunk == QOI_OP_RGB {
                    px[..3].copy_from_slice(&data[pos..pos + 3]);
                    pos += 3;
                } else if chunk == QOI_OP_RGBA {
                    px.copy_from_slice(&data[pos..pos + 4]);
                    pos += 4;
                } else if chunk & QOI_MASK_2 == QOI_OP_INDEX {
                    px = index[chunk as usize];
                } else if chunk & QOI_MASK_2 == QOI_OP_DIFF {
                    px[0] = px[0].wrapping_add((((chunk >> 4) & 0x03) as i32 - 2) as u8);
                    px[1] = px[1].wrapping_add((((chunk >> 2) & 0x03) as i32 - 2) as u8);
                    px[2] = px[2].wrapping_add(((chunk & 0x03) as i32 - 2) as u8);
                } else if chunk & QOI_MASK_2 == QOI_OP_LUMA {
                    let b2 = data[pos];
                    pos += 1;
                    let vg = (chunk as i32 & 0x3f) - 32;
                    px[0] = px[0].wrapping_add((vg - 8 + ((b2 >> 4) & 0x0f) as i32) as u8);
                    px[1] = px[1].wrapping_add(vg as u8);
                    px[2] = px[2].wrapping_add((vg - 8 + (b2 & 0x0f) as i32) as u8);
                } else if chunk & QOI_MASK_2 == QOI_OP_RUN {
                    run = (chunk & 0x3f) as i32;
                }
                index[color_hash(&px)] = px;
            } else {
                break;
            }
            plane[dst_off + off_x * ch..dst_off + off_x * ch + ch].copy_from_slice(&px[..ch]);
            n += channels as u64;
            off_x += 1;
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = width;
        frame.height = height;
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for QoiDecoder {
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
        AV_CODEC_ID_QOI
    }

    fn name(&self) -> &'static str {
        "qoi"
    }
}
