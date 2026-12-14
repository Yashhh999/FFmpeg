//! Sun Rasterfile decoder — port of `libavcodec/sunrast.c`
//! (RT_OLD/RT_STANDARD raw and RT_BYTE_ENCODED RLE paths).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SUNRAST;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const RAS_MAGIC: u32 = 0x59a6_6a95;
const RMT_RAW: u32 = 2;
const RT_BYTE_ENCODED: u32 = 2;
const RT_FORMAT_RGB: u32 = 3;
const RLE_TRIGGER: u8 = 0x80;

fn be32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(d[o..o + 4].try_into().unwrap())
}

/// Sun Rasterfile decoder.
#[derive(Debug)]
pub struct SunrastDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for SunrastDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl SunrastDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if be32(data, 0) != RAS_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = be32(data, 4) as usize;
        let h = be32(data, 8) as usize;
        let depth = be32(data, 12) as usize;
        let ty = be32(data, 20);
        let maptype = be32(data, 24);
        let maplength = be32(data, 28) as usize;
        if ty == 0xFFFF || ty == 4 || ty == 5 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if ty > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        if maptype == RMT_RAW {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if maptype > RMT_RAW {
            return Err(AVERROR_INVALIDDATA);
        }
        if maplength > 768 {
            // upstream warns and continues
        }
        let pix_fmt = match depth {
            1 => {
                if maplength != 0 {
                    AV_PIX_FMT_PAL8
                } else {
                    9 // MONOWHITE
                }
            }
            4 => {
                if maplength != 0 {
                    AV_PIX_FMT_PAL8
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            8 => {
                if maplength != 0 {
                    AV_PIX_FMT_PAL8
                } else {
                    AV_PIX_FMT_GRAY8
                }
            }
            24 => {
                if ty == RT_FORMAT_RGB {
                    AV_PIX_FMT_RGB24
                } else {
                    AV_PIX_FMT_BGR24
                }
            }
            32 => {
                if ty == RT_FORMAT_RGB {
                    AV_PIX_FMT_0RGB
                } else {
                    119 // 0BGR (little-endian BGRA alias = name 0bgr)
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let len = (depth * w + 7) >> 3;
        let alen = len + (len & 1);
        let mut buf = 32usize;
        if data.len() - buf < maplength + len * h * 3 / 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bpp = match depth {
            24 => 3,
            32 => 4,
            _ => 1,
        };
        let mut plane = vec![0u8; w * h * bpp];
        let mut palette: Vec<u8> = Vec::new();
        if depth <= 8 && maplength != 0 {
            if maplength % 3 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = maplength / 3;
            palette = vec![0u8; 1024];
            for x in 0..n {
                let v: u32 = 0xFF00_0000
                    | ((data[buf + x] as u32) << 16)
                    | ((data[buf + n + x] as u32) << 8)
                    | (data[buf + 2 * n + x] as u32);
                palette[x * 4..x * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        buf += maplength;

        // Packed intermediate for depth<8 palette unpack (upstream stride
        // quirk: `(w + 15 >> 3) * depth` byte stride for the temp buffer,
        // rows of `len` used bytes; net effect identical bytes per row).
        let unpack_into_pal = pix_fmt == AV_PIX_FMT_PAL8 && depth < 8;
        let mut tmp: Vec<u8> = Vec::new();
        let stride: usize = if unpack_into_pal {
            let ts = (w + 15) / 8 * depth;
            tmp = vec![0u8; ts * h];
            ts
        } else {
            w * bpp
        };

        if ty == RT_BYTE_ENCODED {
            // RLE over packed rows (len bytes per row, alen stride source)
            let mut px = 0usize; // x within row (packed bytes)
            let mut row = 0usize;
            let mut pos = buf;
            while row < h && pos < data.len() {
                let mut run = 1usize;
                let mut value = data[pos];
                pos += 1;
                if value == RLE_TRIGGER {
                    if pos >= data.len() {
                        break;
                    }
                    run = data[pos] as usize + 1;
                    pos += 1;
                    if run != 1 {
                        if pos >= data.len() {
                            break;
                        }
                        value = data[pos];
                        pos += 1;
                    }
                }
                for _ in 0..run {
                    if unpack_into_pal {
                        if px < len {
                            tmp[row * stride + px] = value;
                        }
                    } else if px < len {
                        plane[row * w * bpp + px] = value;
                    }
                    px += 1;
                    if px >= alen {
                        px = 0;
                        row += 1;
                        if row >= h {
                            break;
                        }
                    }
                }
            }
            // remaining rows zero (plane/tmp already zero-initialized)
        } else {
            for row in 0..h {
                if buf + alen > data.len() && buf + len > data.len() {
                    break;
                }
                let n = len.min(data.len() - buf.min(data.len()));
                if unpack_into_pal {
                    tmp[row * stride..row * stride + n].copy_from_slice(&data[buf..buf + n]);
                } else {
                    plane[row * w * bpp..row * w * bpp + n].copy_from_slice(&data[buf..buf + n]);
                }
                buf += alen;
            }
        }

        if unpack_into_pal {
            for row in 0..h {
                let src_row = &tmp[row * stride..row * stride + len];
                let dst = &mut plane[row * w..(row + 1) * w];
                if depth == 1 {
                    for (x, &b) in src_row.iter().enumerate() {
                        for bit in 0..8 {
                            let idx = 8 * x + bit;
                            if idx < w {
                                dst[idx] = (b >> (7 - bit)) & 1;
                            }
                        }
                    }
                } else {
                    for (x, &b) in src_row.iter().enumerate() {
                        if 2 * x < w {
                            dst[2 * x] = b >> 4;
                        }
                        if 2 * x + 1 < w {
                            dst[2 * x + 1] = b & 0xF;
                        }
                    }
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = (w * bpp) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
        }
        Ok(frame)
    }
}

impl Decoder for SunrastDecoder {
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
        AV_CODEC_ID_SUNRAST
    }

    fn name(&self) -> &'static str {
        "sunrast"
    }
}
