//! Vizrt Binary Image decoder — port of `libavcodec/vbndec.c`
//! (raw + DXT1/DXT5 via texturedsp block kernels).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VBN;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_RGBA, AV_PIX_FMT_RGB24};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const VBN_MAGIC: u32 = 0x900d_f11e;
const VBN_HEADER_SIZE: usize = 192;

fn extract_color(colors: &mut [u32; 4], color0: u16, color1: u16, dxtn: bool, alpha: u8) {
    let a: u32 = if dxtn { 0 } else { 255 };
    let expand = |c: u16| -> (u32, u32, u32) {
        let tmp = ((c >> 11) as u32) * 255 + 16;
        let r = (tmp / 32 + tmp) / 32;
        let tmp = (((c & 0x07E0) >> 5) as u32) * 255 + 32;
        let g = (tmp / 64 + tmp) / 64;
        let tmp = ((c & 0x001F) as u32) * 255 + 16;
        let b = (tmp / 32 + tmp) / 32;
        (r & 0xFF, g & 0xFF, b & 0xFF)
    };
    let (r0, g0, b0) = expand(color0);
    let (r1, g1, b1) = expand(color1);
    let rgba = |r: u32, g: u32, b: u32, a: u32| -> u32 {
        r | (g << 8) | (b << 16) | (a << 24)
    };
    if dxtn || color0 > color1 {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba((2 * r0 + r1) / 3, (2 * g0 + g1) / 3, (2 * b0 + b1) / 3, a);
        colors[3] = rgba((2 * r1 + r0) / 3, (2 * g1 + g0) / 3, (2 * b1 + b0) / 3, a);
    } else {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba((r0 + r1) / 2, (g0 + g1) / 2, (b0 + b1) / 2, a);
        colors[3] = rgba(0, 0, 0, alpha as u32);
    }
}

fn decompress_indices(dst: &mut [u8; 16], src: &[u8]) {
    for block in 0..2 {
        let tmp = (src[block * 3] as u32)
            | ((src[block * 3 + 1] as u32) << 8)
            | ((src[block * 3 + 2] as u32) << 16);
        for i in 0..8 {
            dst[block * 8 + i] = ((tmp >> (i * 3)) & 0x7) as u8;
        }
    }
}

fn dxt1_block(dst: &mut [u8], stride: i64, block: &[u8], alpha: u8) {
    let color0 = u16::from_le_bytes([block[0], block[1]]);
    let color1 = u16::from_le_bytes([block[2], block[3]]);
    let mut code = u32::from_le_bytes(block[4..8].try_into().unwrap());
    let mut colors = [0u32; 4];
    extract_color(&mut colors, color0, color1, false, alpha);
    for y in 0..4 {
        for x in 0..4 {
            let pixel = colors[(code & 3) as usize];
            code >>= 2;
            let o = (y as i64 * stride + x as i64 * 4) as usize;
            dst[o..o + 4].copy_from_slice(&pixel.to_le_bytes());
        }
    }
}

fn dxt5_block(dst: &mut [u8], stride: i64, block: &[u8]) {
    let color0 = u16::from_le_bytes([block[8], block[9]]);
    let color1 = u16::from_le_bytes([block[10], block[11]]);
    let mut code = u32::from_le_bytes(block[12..16].try_into().unwrap());
    let alpha0 = block[0];
    let alpha1 = block[1];
    let mut alpha_indices = [0u8; 16];
    decompress_indices(&mut alpha_indices, &block[2..8]);
    let mut colors = [0u32; 4];
    extract_color(&mut colors, color0, color1, true, 0);
    for y in 0..4 {
        for x in 0..4 {
            let ac = alpha_indices[x + y * 4] as i32;
            let alpha: u8 = if ac == 0 {
                alpha0
            } else if ac == 1 {
                alpha1
            } else if alpha0 > alpha1 {
                (((8 - ac) * alpha0 as i32 + (ac - 1) * alpha1 as i32) / 7) as u8
            } else if ac == 6 {
                0
            } else if ac == 7 {
                255
            } else {
                (((6 - ac) * alpha0 as i32 + (ac - 1) * alpha1 as i32) / 5) as u8
            };
            let pixel = colors[(code & 3) as usize] | ((alpha as u32) << 24);
            code >>= 2;
            let o = (y as i64 * stride + x as i64 * 4) as usize;
            dst[o..o + 4].copy_from_slice(&pixel.to_le_bytes());
        }
    }
}

/// VBN decoder.
#[derive(Debug)]
pub struct VbnDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for VbnDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl VbnDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < VBN_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let le32 = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        if le32(0) != VBN_MAGIC || le32(4) != 3 || le32(8) != 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = le32(12) as usize;
        let height = le32(16) as usize;
        let components = le32(20);
        let format_raw = le32(24);
        let pix_fmt_id = le32(28);
        let data_size = le32(36) as usize;
        let compression = format_raw & 0xFFFF_FF00;
        let format = format_raw & 0xFF;
        if data_size != data.len() - VBN_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if pix_fmt_id != 3 && pix_fmt_id != 5 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if compression != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let img = &data[VBN_HEADER_SIZE..];
        let (out_fmt, bpp, linesize) = match format {
            0 => {
                if pix_fmt_id == 3 && components == 3 {
                    (AV_PIX_FMT_RGB24, 3usize, width * 3)
                } else if pix_fmt_id == 5 && components == 4 {
                    (AV_PIX_FMT_RGBA, 4, width * 4)
                } else {
                    return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                }
            }
            2 => {
                if width % 4 != 0 || height % 4 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                (AV_PIX_FMT_RGBA, 4, width * 4)
            }
            3 => {
                if width % 4 != 0 || height % 4 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                (AV_PIX_FMT_RGBA, 4, width * 4)
            }
            _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        };
        if img.len() < linesize * height && format == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut plane = vec![0u8; width * height * bpp];
        if format == 0 {
            // raw flipped vertically
            for y in 0..height {
                let s = y * linesize;
                let d = (height - 1 - y) * linesize;
                plane[d..d + linesize].copy_from_slice(&img[s..s + linesize]);
            }
        } else {
            let block_size = if format == 2 { 8 } else { 16 };
            let mut src2 = 0usize;
            for by in 0..height / 4 {
                for bx in 0..width / 4 {
                    // upstream texturedsp walks with negative stride:
                    // file block rows are bottom-up and within-block rows
                    // are written bottom-up too.
                    let top_row = height - 4 - by * 4;
                    let mut tmp = vec![0u8; 4 * width * 4];
                    if format == 2 {
                        dxt1_block(&mut tmp, (width * 4) as i64, &img[src2..src2 + 8], 255);
                    } else {
                        dxt5_block(&mut tmp, (width * 4) as i64, &img[src2..src2 + 16]);
                    }
                    for r in 0..4 {
                        let d = (top_row + r) * width * 4 + bx * 16;
                        let s = (3 - r) * width * 4;
                        plane[d..d + 16].copy_from_slice(&tmp[s..s + 16]);
                    }
                    src2 += block_size;
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = out_fmt;
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = (width * bpp) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for VbnDecoder {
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
        AV_CODEC_ID_VBN
    }

    fn name(&self) -> &'static str {
        "vbn"
    }
}
