//! Matrox M101 decoder - literal port of `libavcodec/m101.c`
//! (FFmpeg release/9.1).
//!
//! Extradata layout (24 bytes minimum): `extradata[8]` selects 10-bit
//! (`AV_PIX_FMT_YUV422P10LE`) or 8-bit (`AV_PIX_FMT_YUYV422`); the packet
//! stride is the little-endian 32-bit word at offset 20. `extradata[12] & 3`
//! signals progressive (3) versus interlaced, with `& 1` = top field first.
//!
//! Packets are whole raw frames (`stride * height` bytes). 10-bit frames are
//! stored as 40-byte blocks of 16 luma pairs plus packed chroma/luma low bits.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_M101;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUYV422};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([
        b.get(o).copied().unwrap_or(0),
        b.get(o + 1).copied().unwrap_or(0),
        b.get(o + 2).copied().unwrap_or(0),
        b.get(o + 3).copied().unwrap_or(0),
    ])
}

/// M101 decoder (`ff_m101_decoder`).
#[derive(Debug, Default)]
pub struct M101Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bits: i32,
    stride: i32,
    pix_fmt: i32,
    extradata: Vec<u8>,
}

impl M101Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, buf: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut min_stride = 2 * width;
        if self.pix_fmt == AV_PIX_FMT_YUV422P10LE {
            min_stride = (width + 15) / 16 * 40;
        }
        let stride = self.stride;
        if stride < min_stride || (buf.len() as u64) < (stride as u64).wrapping_mul(height as u64) {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = stride as usize;
        let w = width as usize;
        let h = height as usize;

        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = self.pix_fmt;
        let extra12 = le32(&self.extradata, 12);
        let interlaced = (extra12 & 3) != 3;
        let top_field_first = (extra12 & 1) != 0;
        if interlaced {
            frame.flags |= frame_flag::INTERLACED;
            if top_field_first {
                frame.flags |= frame_flag::TOP_FIELD_FIRST;
            }
        }

        if self.bits == 8 {
            let mut plane = vec![0u8; w * 2 * h];
            for y in 0..h {
                let src_y = if interlaced {
                    if ((y & 1) == 1) != top_field_first {
                        y / 2
                    } else {
                        y / 2 + h / 2
                    }
                } else {
                    y
                };
                let src = src_y * stride;
                let dst = y * w * 2;
                let avail = buf.len().min(src + 2 * w);
                if avail > src {
                    plane[dst..dst + (avail - src)].copy_from_slice(&buf[src..avail]);
                }
            }
            frame.linesize[0] = (w * 2) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        } else {
            let mut y_plane = vec![0u8; w * h * 2];
            let mut cb_plane = vec![0u8; (w / 2) * h * 2];
            let mut cr_plane = vec![0u8; (w / 2) * h * 2];
            let put = |plane: &mut [u8], index: usize, value: u16| {
                plane[index * 2..index * 2 + 2].copy_from_slice(&value.to_le_bytes());
            };
            for y in 0..h {
                let src_y = if interlaced {
                    if ((y & 1) == 1) != top_field_first {
                        y / 2
                    } else {
                        y / 2 + h / 2
                    }
                } else {
                    y
                };
                let mut block = 0usize;
                while 16 * block < w {
                    let buf_src = src_y * stride + 40 * block;
                    let mut x = 0usize;
                    while x < 16 && x + 16 * block < w {
                        let xd = x + 16 * block;
                        let at = |i: usize| buf.get(buf_src + i).copied().unwrap_or(0);
                        if x & 1 == 1 {
                            put(
                                &mut y_plane,
                                y * w + xd,
                                4 * at(2 * x) as u16 + ((at(32 + (x >> 1)) >> 4) & 3) as u16,
                            );
                        } else {
                            put(
                                &mut y_plane,
                                y * w + xd,
                                4 * at(2 * x) as u16 + (at(32 + (x >> 1)) & 3) as u16,
                            );
                            put(
                                &mut cb_plane,
                                y * (w / 2) + (xd >> 1),
                                4 * at(2 * x + 1) as u16 + ((at(32 + (x >> 1)) >> 2) & 3) as u16,
                            );
                            put(
                                &mut cr_plane,
                                y * (w / 2) + (xd >> 1),
                                4 * at(2 * x + 3) as u16 + ((at(32 + (x >> 1)) >> 6) & 3) as u16,
                            );
                        }
                        x += 1;
                    }
                    block += 1;
                }
            }
            frame.linesize[0] = (w * 2) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
            frame.linesize[1] = w as i32;
            frame.buf[1] = Some(AVBuffer::from_bytes(&cb_plane));
            frame.linesize[2] = w as i32;
            frame.buf[2] = Some(AVBuffer::from_bytes(&cr_plane));
        }
        Ok(frame)
    }
}

impl Decoder for M101Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() < 6 * 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bits = i32::from(par.extradata[2 * 4]);
        if self.bits == 10 {
            self.pix_fmt = AV_PIX_FMT_YUV422P10LE;
        } else if self.bits == 8 {
            self.pix_fmt = AV_PIX_FMT_YUYV422;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        self.stride = le32(&par.extradata, 5 * 4) as i32;
        self.extradata = par.extradata.clone();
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

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_M101
    }

    fn name(&self) -> &'static str {
        "m101"
    }
}
