//! DirectDraw Surface decoder - port of dds.c (release/9.1).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DDS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn expand565(c: u16) -> (u32, u32, u32) {
    let r = ((c >> 11) & 0x1F) as u32;
    let g = ((c >> 5) & 0x3F) as u32;
    let b = (c & 0x1F) as u32;
    ((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2))
}

fn dxt1_block(dst: &mut [u8], stride: usize, block: &[u8]) {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let (r0, g0, b0) = expand565(c0);
    let (r1, g1, b1) = expand565(c1);
    let mut cols = [(r0, g0, b0, 255), (r1, g1, b1, 255), (0, 0, 0, 0), (0, 0, 0, 0)];
    if c0 > c1 {
        cols[2] = (((2 * r0 + r1) / 3), ((2 * g0 + g1) / 3), ((2 * b0 + b1) / 3), 255);
        cols[3] = (((r0 + 2 * r1) / 3), ((g0 + 2 * g1) / 3), ((b0 + 2 * b1) / 3), 255);
    } else {
        cols[2] = (((r0 + r1) / 2), ((g0 + g1) / 2), ((b0 + b1) / 2), 255);
        cols[3] = (0, 0, 0, 0);
    }
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    for i in 0..16 {
        let (r, g, b, a) = cols[((bits >> (2 * i)) & 3) as usize];
        let off = (i / 4) * stride + (i % 4) * 4;
        dst[off] = b as u8;
        dst[off + 1] = g as u8;
        dst[off + 2] = r as u8;
        dst[off + 3] = a as u8;
    }
}

#[derive(Debug, Default)]
pub struct DdsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl DdsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn run_postproc(kind: i32, dst: &mut [u8]) {
        match kind {
            1 => {
                // ALPHA_EXP
                for px in dst.chunks_exact_mut(4) {
                    let (r, g, b, a) = (px[0] as u32, px[1] as u32, px[2] as u32, px[3] as u32);
                    px[0] = (r * a / 255) as u8;
                    px[1] = (g * a / 255) as u8;
                    px[2] = (b * a / 255) as u8;
                    px[3] = 255;
                }
            }
            2 => {
                for px in dst.chunks_exact_mut(4) {
                    let x = px[0] as i32;
                    let y = px[1] as i32;
                    let d = (255 * 255 - x * x - y * y) / 2;
                    let z = if d > 0 { (d as f32).sqrt().round() as i32 } else { 127 };
                    px[0] = x as u8;
                    px[1] = y as u8;
                    px[2] = z.clamp(0, 255) as u8;
                    px[3] = 255;
                }
            }
            3 => {
                for px in dst.chunks_exact_mut(4) {
                    let a = px[0] as i32;
                    let cg = px[1] as i32 - 128;
                    let co = px[2] as i32 - 128;
                    let y = px[3] as i32;
                    px[0] = (y + co - cg).clamp(0, 255) as u8;
                    px[1] = (y + cg).clamp(0, 255) as u8;
                    px[2] = (y - co - cg).clamp(0, 255) as u8;
                    px[3] = a as u8;
                }
            }
            4 => {
                for px in dst.chunks_exact_mut(2) {
                    px.swap(0, 1);
                }
            }
            _ => {}
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 128 {
            return Err(AVERROR_INVALIDDATA);
        }
        let le32 = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        if le32(0) != mktag(b'D', b'D', b'S', b' ') as u32 || le32(4) != 124 {
            return Err(AVERROR_INVALIDDATA);
        }
        let height = le32(12) as i32;
        let width = le32(16) as i32;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // pixel format at offset 76 (after 12 reserved dwords from 44? C: skip12, gimp_tag, skip7 -> pf at 4+4+4+4+4+4+12...)
        // DDS header: magic(4) size(4) flags(4) height(4) width(4) pitch(4) depth(4) mipmaps(4) reserved1[11](44) -> pf starts at 76.
        let pf = 76usize;
        let gimp = le32(44);
        let alpha_exp = gimp == mktag(b'A', b'E', b'X', b'P') as u32;
        let ycocg1 = gimp == mktag(b'Y', b'C', b'G', b'1') as u32;
        if le32(pf) != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let flags = le32(pf + 4);
        let mut compressed = flags & 4 != 0;
        let mut paletted = flags & 0x20 != 0;
        let normal_map = flags & 0x8000_0000 != 0;
        let fourcc = le32(pf + 8);
        if compressed && paletted {
            paletted = false;
        }
        let bpp = le32(pf + 12) as i32;
        let (rm, gm, bm, am) = (le32(pf + 16), le32(pf + 20), le32(pf + 24), le32(pf + 28));
        let mut pos = 128usize;
        let mut fmt: i32;
        let mut tex_ratio = 0usize;
        let mut is_dxt1 = false;
        let mut postproc = 0i32;
        if compressed {
            fmt = 2; // BGRA placeholder RGBA-ish; refined below
            fmt = rustmpeg_util::av_pix_fmt_from_name("rgba").unwrap_or(2);
            match fourcc {
                x if x == mktag(b'D', b'X', b'T', b'1') as u32 => {
                    tex_ratio = 8;
                    is_dxt1 = true;
                }
                x if x == mktag(b'U', b'Y', b'V', b'Y') as u32 => {
                    compressed = false;
                    fmt = 15;
                }
                x if x == mktag(b'Y', b'U', b'Y', b'2') as u32 => {
                    compressed = false;
                    fmt = rustmpeg_util::av_pix_fmt_from_name("yuyv422").unwrap_or(-1);
                }
                x if x == mktag(b'P', b'8', b' ', b' ') as u32 => {
                    compressed = false;
                    paletted = true;
                    fmt = 11;
                }
                x if x == mktag(b'G', b'1', b' ', b' ') as u32 => {
                    compressed = false;
                    fmt = rustmpeg_util::av_pix_fmt_from_name("monoblack").unwrap_or(-1);
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        } else if paletted {
            if bpp != 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            fmt = 11;
        } else if bpp == 4 && rm == 0 && gm == 0 && bm == 0 && am == 0 {
            fmt = 11;
        } else if bpp == 8 && rm == 0xFF && gm == 0 && bm == 0 && am == 0 {
            fmt = 8;
        } else if bpp == 8 && rm == 0 && gm == 0 && bm == 0 && am == 0xFF {
            fmt = 8;
        } else if bpp == 16 && rm == 0xFF && gm == 0 && bm == 0 && am == 0xFF00 {
            let _ = am;
            fmt = rustmpeg_util::av_pix_fmt_from_name("ya8").unwrap_or(-1);
        } else if bpp == 16 && rm == 0xFF00 && gm == 0 && bm == 0 && am == 0xFF {
            fmt = rustmpeg_util::av_pix_fmt_from_name("ya8").unwrap_or(-1);
            postproc = 4;
        } else if bpp == 16 && rm == 0xFFFF && gm == 0 && bm == 0 && am == 0 {
            fmt = rustmpeg_util::av_pix_fmt_from_name("gray16le").unwrap_or(-1);
        } else if bpp == 16 && rm == 0x7C00 && gm == 0x03E0 && bm == 0x1F && (am == 0 || am == 0x8000) {
            fmt = rustmpeg_util::av_pix_fmt_from_name("rgb555le").unwrap_or(-1);
        } else if bpp == 16 && rm == 0xF800 && gm == 0x07E0 && bm == 0x1F && am == 0 {
            fmt = rustmpeg_util::av_pix_fmt_from_name("rgb565le").unwrap_or(-1);
        } else if bpp == 24 && rm == 0xFF0000 && gm == 0xFF00 && bm == 0xFF && am == 0 {
            fmt = 2;
        } else if bpp == 32 && rm == 0xFF0000 && gm == 0xFF00 && bm == 0xFF && am == 0 {
            fmt = rustmpeg_util::av_pix_fmt_from_name("bgr0").unwrap_or(-1);
        } else if bpp == 32 && rm == 0xFF && gm == 0xFF00 && bm == 0xFF0000 && am == 0 {
            fmt = rustmpeg_util::av_pix_fmt_from_name("rgb0").unwrap_or(-1);
        } else if bpp == 32 && rm == 0xFF0000 && gm == 0xFF00 && bm == 0xFF && am == 0xFF000000 {
            fmt = rustmpeg_util::av_pix_fmt_from_name("bgra").unwrap_or(-1);
        } else if bpp == 32 && rm == 0xFF && gm == 0xFF00 && bm == 0xFF0000 && am == 0xFF000000 {
            fmt = rustmpeg_util::av_pix_fmt_from_name("rgba").unwrap_or(-1);
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        if alpha_exp {
            postproc = 1;
        } else if normal_map {
            postproc = 2;
        } else if ycocg1 && !compressed {
            postproc = 3;
        }
        let coded_w = ((width + 3) / 4 * 4) as usize;
        let coded_h = ((height + 3) / 4 * 4) as usize;
        let mut palette = vec![0u8; 1024];
        let out: Vec<u8>;
        if compressed {
            if !is_dxt1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let need = (coded_h / 4) * (coded_w / 4) * tex_ratio;
            if data.len() - pos < need {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut plane = vec![0u8; coded_w * coded_h * 4];
            for by in 0..coded_h / 4 {
                for bx in 0..coded_w / 4 {
                    let bi = (by * (coded_w / 4) + bx) * 8;
                    let mut blk_dst = vec![0u8; 16 * 4];
                    dxt1_block(&mut blk_dst, 16, &data[pos + bi..pos + bi + 8]);
                    for r in 0..4 {
                        for c in 0..4 {
                            let so = r * 16 + c * 4;
                            let doff = ((by * 4 + r) * coded_w + bx * 4 + c) * 4;
                            plane[doff..doff + 4].copy_from_slice(&blk_dst[so..so + 4]);
                        }
                    }
                }
            }
            out = plane;
        } else if !paletted && bpp == 4 && fmt == 11 {
            if data.len() - pos < 64 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..16 {
                let o = pos + i * 4;
                let v = ((data[o + 2] as u32) << 0) | ((data[o + 1] as u32) << 8) | ((data[o] as u32) << 16) | ((data[o + 3] as u32) << 24);
                palette[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            pos += 64;
            if data.len() - pos < (width * height / 2) as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut plane = vec![0u8; (width * height) as usize];
            let mut src = pos;
            for y in 0..height as usize {
                for x in (0..width as usize).step_by(2) {
                    let val = data[src];
                    src += 1;
                    plane[y * width as usize + x] = val & 0xF;
                    if x + 1 < width as usize {
                        plane[y * width as usize + x + 1] = val >> 4;
                    }
                }
            }
            out = plane;
        } else {
            let line_bytes = (width * ((bpp + 7) / 8)) as usize;
            if paletted {
                if data.len() - pos < 1024 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..256 {
                    let o = pos + i * 4;
                    let v = ((data[o + 2] as u32) << 0) | ((data[o + 1] as u32) << 8) | ((data[o] as u32) << 16) | ((data[o + 3] as u32) << 24);
                    palette[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                pos += 1024;
            }
            if data.len() - pos < line_bytes * height as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            out = data[pos..pos + line_bytes * height as usize].to_vec();
        }
        let mut out = out;
        if postproc != 0 {
            Self::run_postproc(postproc, &mut out);
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        if fmt == 11 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
            frame.linesize[1] = 1024;
        }
        frame.linesize[0] = if compressed { coded_w as i32 * 4 } else { width * ((bpp + 7) / 8) };
        Ok(frame)
    }
}

impl Decoder for DdsDecoder {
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
        AV_CODEC_ID_DDS
    }
    fn name(&self) -> &'static str {
        "dds"
    }
}
