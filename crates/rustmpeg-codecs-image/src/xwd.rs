//! XWD decoder — port of `libavcodec/xwddec.c`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XWD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const HDR: usize = 100;

/// XWD decoder.
#[derive(Debug)]
pub struct XwdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for XwdDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl XwdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < HDR {
            return Err(AVERROR_INVALIDDATA);
        }
        let be32 = |d: &[u8], o: usize| -> u32 {
            u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
        };
        let header_size = be32(data, 0) as usize;
        let version = be32(data, 4);
        if version != 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < header_size || header_size < HDR {
            return Err(AVERROR_INVALIDDATA);
        }
        let pixformat = be32(data, 8);
        let pixdepth = be32(data, 12);
        let width = be32(data, 16) as usize;
        let height = be32(data, 20) as usize;
        let xoffset = be32(data, 24);
        let be = be32(data, 28);
        let bunit = be32(data, 32);
        let bitorder = be32(data, 36);
        let bpad = be32(data, 40) as usize;
        let bpp = be32(data, 44) as usize;
        let lsize = be32(data, 48) as usize;
        let vclass = be32(data, 52);
        let rgb = [be32(data, 56), be32(data, 60), be32(data, 64)];
        let ncolors = be32(data, 76) as usize;
        if pixformat > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if pixdepth == 0 || pixdepth > 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if xoffset != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if be > 1 || bitorder > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bunit != 8 && bunit != 16 && bunit != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bpad != 8 && bpad != 16 && bpad != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bpp == 0 || bpp > 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ncolors > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rsize = (width * bpp + bpad - 1) / bpad * bpad / 8;
        if lsize < rsize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = header_size;
        if data.len() - pos < ncolors * 12 + height * lsize {
            return Err(AVERROR_INVALIDDATA);
        }
        if pixformat != 2 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let pix_fmt: i32 = match vclass {
            0 | 1 => {
                if bpp != 1 && bpp != 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if bpp == 1 && pixdepth == 1 {
                    9
                } else if bpp == 8 && pixdepth == 8 {
                    AV_PIX_FMT_GRAY8
                } else {
                    -1
                }
            }
            2 | 3 => {
                if bpp == 8 {
                    AV_PIX_FMT_PAL8
                } else {
                    -1
                }
            }
            4 | 5 => {
                if bpp != 16 && bpp != 24 && bpp != 32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut f = -1;
                if bpp == 16 && pixdepth == 15 {
                    if rgb == [0x7C00, 0x3E0, 0x1F] {
                        f = if be != 0 { 38 } else { 39 };
                    } else if rgb == [0x1F, 0x3E0, 0x7C00] {
                        f = if be != 0 { 42 } else { 43 };
                    }
                } else if bpp == 16 && pixdepth == 16 {
                    if rgb == [0xF800, 0x7E0, 0x1F] {
                        f = if be != 0 { 36 } else { AV_PIX_FMT_RGB565 };
                    } else if rgb == [0x1F, 0x7E0, 0xF800] {
                        f = if be != 0 { 40 } else { 41 };
                    }
                } else if bpp == 24 {
                    if rgb == [0xFF0000, 0xFF00, 0xFF] {
                        f = if be != 0 { AV_PIX_FMT_RGB24 } else { AV_PIX_FMT_BGR24 };
                    } else if rgb == [0xFF, 0xFF00, 0xFF0000] {
                        f = if be != 0 { AV_PIX_FMT_BGR24 } else { AV_PIX_FMT_RGB24 };
                    }
                } else if bpp == 32 {
                    if rgb == [0xFF0000, 0xFF00, 0xFF] {
                        f = if be != 0 { AV_PIX_FMT_ARGB } else { AV_PIX_FMT_BGRA };
                    } else if rgb == [0xFF, 0xFF00, 0xFF0000] {
                        f = if be != 0 { AV_PIX_FMT_ABGR } else { AV_PIX_FMT_RGBA };
                    }
                }
                pos += ncolors * 12;
                f
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };
        if pix_fmt == -1 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let bpp_bytes = (bpp + 7) / 8;
        let mut plane = vec![0u8; width * height * bpp_bytes];
        if pix_fmt == AV_PIX_FMT_PAL8 {
            // palette entries consumed during header walk below via pos
            let mut pal = vec![0u8; 1024];
            for i in 0..ncolors {
                let o = pos + i * 12;
                let v = 0xFF00_0000u32
                    | ((data[o + 4] as u32) << 16)
                    | ((data[o + 6] as u32) << 8)
                    | data[o + 8] as u32;
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            pos += ncolors * 12;
            let mut frame = AVFrame::new();
            frame.format = pix_fmt;
            frame.width = width as i32;
            frame.height = height as i32;
            for row in 0..height {
                let s = pos + row * lsize;
                plane[row * width * bpp_bytes..row * width * bpp_bytes + rsize]
                    .copy_from_slice(&data[s..s + rsize]);
            }
            frame.linesize[0] = (width * bpp_bytes) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
            return Ok(frame);
        }
        for row in 0..height {
            let s = pos + row * lsize;
            plane[row * width * bpp_bytes..row * width * bpp_bytes + rsize]
                .copy_from_slice(&data[s..s + rsize]);
        }
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = (width * bpp_bytes) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for XwdDecoder {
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
        AV_CODEC_ID_XWD
    }

    fn name(&self) -> &'static str {
        "xwd"
    }
}
