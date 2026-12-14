//! Autodesk Animator FLI/FLC decoder — port of
//! `libavcodec/flicvideo.c` (1bpp/8bpp/15-16bpp/24bpp paths,
//! persistent frame, palette chunks).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLIC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const FLI_256_COLOR: i32 = 4;
const FLI_DELTA: i32 = 7;
const FLI_COLOR: i32 = 11;
const FLI_LC: i32 = 12;
const FLI_BLACK: i32 = 13;
const FLI_BRUN: i32 = 15;
const FLI_COPY: i32 = 16;
const FLI_MINI: i32 = 18;
const FLI_DTA_BRUN: i32 = 25;
const FLI_DTA_COPY: i32 = 26;
const FLI_DTA_LC: i32 = 27;

const FLI_TYPE_CODE: i32 = 0xAF11;
const FLC_FLX_TYPE_CODE: i32 = 0xAF12;
const FLC_MC_TYPE_CODE: i32 = 0xAF13;

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn le16(&mut self) -> i32 {
        let v = i16::from_le_bytes([self.u8(), self.u8()]) as i32;
        v
    }
    fn le32u(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for i in 0..4 {
            b[i] = self.u8();
        }
        u32::from_le_bytes(b)
    }
    fn le24(&mut self) -> u32 {
        (self.u8() as u32) | ((self.u8() as u32) << 8) | ((self.u8() as u32) << 16)
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }
}

/// FLIC decoder.
#[derive(Debug)]
pub struct FlicDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    fli_type: i32,
    palette: [u32; 256],
    plane: Vec<u8>,
}

impl Default for FlicDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: -1,
            fli_type: 0,
            palette: [0; 256],
            plane: Vec::new(),
        }
    }
}

impl FlicDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn bpp_bytes(&self) -> usize {
        match self.pix_fmt {
            x if x == AV_PIX_FMT_RGB555 as i32 || x == AV_PIX_FMT_RGB565 as i32 => 2,
            x if x == AV_PIX_FMT_BGR24 as i32 => 3,
            _ => 1,
        }
    }

    fn check_ptr(ptr: usize, n: usize, hi: usize) -> bool {
        ptr + n <= hi
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let bpp = self.bpp_bytes();
        let stride = w * bpp;
        if self.plane.len() != stride * h {
            self.plane = vec![0u8; stride * h];
        }
        let hi = stride * h;
        let mut g = Reader::new(data);
        let mut frame_size = g.le32u() as usize;
        let _magic = g.le16();
        let mut num_chunks = g.le16();
        g.skip(8);
        if data.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        if frame_size > data.len() {
            frame_size = data.len();
        }
        if frame_size < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        frame_size -= 16;
        let plane = &mut self.plane;

        while frame_size >= 6 && num_chunks > 0 && g.left() >= 4 {
            let mut chunk_size = g.le32u() as usize;
            if chunk_size > frame_size {
                chunk_size = frame_size;
            }
            let after_chunk = g.pos - 4 + chunk_size;
            let chunk_type = g.le16();
            match chunk_type {
                FLI_256_COLOR | FLI_COLOR => {
                    if self.pix_fmt == AV_PIX_FMT_PAL8 {
                        let color_shift = if chunk_type == FLI_256_COLOR
                            && self.fli_type != FLC_MC_TYPE_CODE
                        {
                            0
                        } else {
                            2
                        };
                        let packets = g.le16();
                        let mut pptr = 0usize;
                        for _ in 0..packets {
                            pptr += g.u8() as usize;
                            let mut changes = g.u8() as usize;
                            if changes == 0 {
                                changes = 256;
                            }
                            if g.pos + changes * 3 > after_chunk {
                                break;
                            }
                            for _ in 0..changes {
                                if pptr >= 256 {
                                    pptr = 0;
                                }
                                let r = (g.u8() as u32) << color_shift;
                                let gg = (g.u8() as u32) << color_shift;
                                let b = (g.u8() as u32) << color_shift;
                                let mut entry = 0xFF00_0000 | (r << 16) | (gg << 8) | b;
                                if color_shift == 2 {
                                    entry |= (entry >> 6) & 0x0303_03;
                                }
                                self.palette[pptr] = entry;
                                pptr += 1;
                            }
                        }
                    } else {
                        g.skip(chunk_size.saturating_sub(6));
                    }
                }
                FLI_DELTA | FLI_DTA_LC => {
                    if self.pix_fmt == AV_PIX_FMT_PAL8 && chunk_type == FLI_DTA_LC {
                        // upstream 8bpp has no DTA_LC handler; fallthrough
                        // in C goes to default (log only). Skip chunk.
                    } else {
                        let mut y_ptr = 0usize;
                        let mut compressed = g.le16();
                        while compressed > 0 {
                            if g.pos + 2 > after_chunk {
                                break;
                            }
                            if !Self::check_ptr(y_ptr, 0, hi) {
                                break;
                            }
                            let mut lp = g.le16();
                            if self.pix_fmt == AV_PIX_FMT_PAL8 {
                                if (lp & 0xC000) == 0xC000 {
                                    lp = -lp;
                                    if lp as usize > h {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    y_ptr += lp as usize * stride;
                                    continue;
                                } else if (lp & 0xC000) == 0x4000 {
                                    // undefined opcode: logged, nothing else
                                    continue;
                                } else if (lp & 0xC000) == 0x8000 {
                                    let pp = y_ptr + stride - 1;
                                    if Self::check_ptr(pp, 0, hi) {
                                        plane[pp] = (lp & 0xFF) as u8;
                                    }
                                    continue;
                                }
                            } else if lp < 0 {
                                lp = -lp;
                                if lp as usize > h {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                y_ptr += lp as usize * stride;
                                continue;
                            }
                            compressed -= 1;
                            let mut pixel_ptr = y_ptr;
                            if !Self::check_ptr(pixel_ptr, 0, hi) {
                                break;
                            }
                            let mut countdown = w as i32;
                            for _ in 0..lp {
                                if g.pos + 2 > after_chunk {
                                    break;
                                }
                                let pskip = g.u8() as usize;
                                pixel_ptr += pskip * bpp;
                                countdown -= pskip as i32;
                                let mut br = g.u8() as i8 as i32;
                                if self.pix_fmt == AV_PIX_FMT_PAL8 {
                                    if br < 0 {
                                        br = -br;
                                        let p1 = g.u8();
                                        let p2 = g.u8();
                                        if !Self::check_ptr(pixel_ptr, br as usize * 2, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        for _ in 0..br {
                                            plane[pixel_ptr] = p1;
                                            plane[pixel_ptr + 1] = p2;
                                            pixel_ptr += 2;
                                            countdown -= 2;
                                        }
                                    } else {
                                        if !Self::check_ptr(pixel_ptr, br as usize * 2, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        if g.pos + br as usize * 2 > after_chunk {
                                            break;
                                        }
                                        for _ in 0..br * 2 {
                                            plane[pixel_ptr] = g.u8();
                                            pixel_ptr += 1;
                                            countdown -= 1;
                                        }
                                    }
                                } else if bpp == 2 {
                                    if br < 0 {
                                        br = -br;
                                        let px = [g.u8(), g.u8()];
                                        if !Self::check_ptr(pixel_ptr, 2 * br as usize, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        for _ in 0..br {
                                            plane[pixel_ptr] = px[0];
                                            plane[pixel_ptr + 1] = px[1];
                                            pixel_ptr += 2;
                                            countdown -= 2;
                                        }
                                    } else {
                                        if g.pos + 2 * br as usize > after_chunk {
                                            break;
                                        }
                                        if !Self::check_ptr(pixel_ptr, 2 * br as usize, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        for _ in 0..br {
                                            let px = [g.u8(), g.u8()];
                                            plane[pixel_ptr] = px[0];
                                            plane[pixel_ptr + 1] = px[1];
                                            pixel_ptr += 2;
                                            countdown -= 1;
                                        }
                                    }
                                } else {
                                    // 24bpp
                                    if br < 0 {
                                        br = -br;
                                        let px = g.le24();
                                        if !Self::check_ptr(pixel_ptr, 3 * br as usize, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        for _ in 0..br {
                                            plane[pixel_ptr..pixel_ptr + 3]
                                                .copy_from_slice(&px.to_le_bytes()[..3]);
                                            pixel_ptr += 3;
                                            countdown -= 1;
                                        }
                                    } else {
                                        if g.pos + 2 * br as usize > after_chunk {
                                            break;
                                        }
                                        if !Self::check_ptr(pixel_ptr, 3 * br as usize, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        for _ in 0..br {
                                            let px = g.le24();
                                            plane[pixel_ptr..pixel_ptr + 3]
                                                .copy_from_slice(&px.to_le_bytes()[..3]);
                                            pixel_ptr += 3;
                                            countdown -= 1;
                                        }
                                    }
                                }
                            }
                            y_ptr += stride;
                        }
                    }
                }
                FLI_LC => {
                    if self.pix_fmt == AV_PIX_FMT_PAL8 || self.pix_fmt == 9 {
                        let starting = g.le16() as usize;
                        if starting >= h {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut y_ptr = starting * stride;
                        let mut compressed = g.le16();
                        let row_px = if self.pix_fmt == 9 { (w + 7) >> 3 } else { w };
                        let elem = if self.pix_fmt == 9 { 1 } else { 1 };
                        while compressed > 0 {
                            let mut pixel_ptr = y_ptr;
                            if !Self::check_ptr(pixel_ptr, 0, hi) {
                                break;
                            }
                            let mut countdown = row_px as i32;
                            if g.pos + 1 > after_chunk {
                                break;
                            }
                            let packets = g.u8();
                            if packets > 0 {
                                for _ in 0..packets {
                                    if g.pos + 1 > after_chunk {
                                        break;
                                    }
                                    let pskip = g.u8() as usize;
                                    pixel_ptr += pskip * elem;
                                    countdown -= pskip as i32;
                                    let mut br = g.u8() as i8 as i32;
                                    if br > 0 {
                                        if !Self::check_ptr(pixel_ptr, br as usize * elem, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        if g.pos + br as usize * elem > after_chunk && self.pix_fmt != 9 {
                                            break;
                                        }
                                        for _ in 0..br {
                                            plane[pixel_ptr] = g.u8();
                                            pixel_ptr += elem;
                                            countdown -= 1;
                                        }
                                    } else if br < 0 {
                                        br = -br;
                                        let v = g.u8();
                                        if !Self::check_ptr(pixel_ptr, br as usize * elem, hi) {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        for _ in 0..br {
                                            plane[pixel_ptr] = v;
                                            pixel_ptr += elem;
                                            countdown -= 1;
                                        }
                                    }
                                }
                            }
                            y_ptr += stride;
                            compressed -= 1;
                        }
                    } else {
                        g.skip(chunk_size.saturating_sub(6));
                    }
                }
                FLI_BLACK => {
                    for b in plane.iter_mut() {
                        *b = 0;
                    }
                }
                FLI_BRUN => {
                    let mut y_ptr = 0usize;
                    for _line in 0..h {
                        let mut pixel_ptr = y_ptr;
                        g.skip(1);
                        let mut countdown = (w * bpp) as i32;
                        if self.pix_fmt == 9 {
                            countdown = ((w + 7) >> 3) as i32;
                        }
                        while countdown > 0 {
                            if g.pos + 1 > after_chunk {
                                break;
                            }
                            let mut br = g.u8() as i8 as i32;
                            if br == 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            if br > 0 {
                                let v = g.u8();
                                if !Self::check_ptr(pixel_ptr, br as usize, hi) {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                for _ in 0..br {
                                    plane[pixel_ptr] = v;
                                    pixel_ptr += 1;
                                    countdown -= 1;
                                }
                            } else {
                                br = -br;
                                if !Self::check_ptr(pixel_ptr, br as usize, hi) {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                if g.pos + br as usize > after_chunk {
                                    break;
                                }
                                for _ in 0..br {
                                    plane[pixel_ptr] = g.u8();
                                    pixel_ptr += 1;
                                    countdown -= 1;
                                }
                            }
                        }
                        y_ptr += stride;
                    }
                }
                FLI_DTA_BRUN => {
                    if bpp == 1 {
                        // 8bpp DTA_BRUN not handled upstream in 8BPP fn
                        // (falls to default log); skip via chunk resync.
                    } else {
                        let mut y_ptr = 0usize;
                        for _line in 0..h {
                            let mut pixel_ptr = y_ptr;
                            g.skip(1);
                            let mut countdown = w as i32;
                            while countdown > 0 {
                                if g.pos + 1 > after_chunk {
                                    break;
                                }
                                let mut br = g.u8() as i8 as i32;
                                if br > 0 {
                                    let pxbytes: Vec<u8> = if bpp == 2 {
                                        let v = g.le16();
                                        v.to_le_bytes().to_vec()
                                    } else {
                                        g.le24().to_le_bytes()[..3].to_vec()
                                    };
                                    if !Self::check_ptr(pixel_ptr, bpp * br as usize, hi) {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    for _ in 0..br {
                                        plane[pixel_ptr..pixel_ptr + bpp].copy_from_slice(&pxbytes);
                                        pixel_ptr += bpp;
                                        countdown -= 1;
                                    }
                                } else if br < 0 {
                                    br = -br;
                                    if g.pos + bpp * br as usize > after_chunk {
                                        break;
                                    }
                                    if !Self::check_ptr(pixel_ptr, bpp * br as usize, hi) {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    for _ in 0..br {
                                        let pxbytes: Vec<u8> = if bpp == 2 {
                                            g.le16().to_le_bytes().to_vec()
                                        } else {
                                            g.le24().to_le_bytes()[..3].to_vec()
                                        };
                                        plane[pixel_ptr..pixel_ptr + bpp].copy_from_slice(&pxbytes);
                                        pixel_ptr += bpp;
                                        countdown -= 1;
                                    }
                                } else {
                                    break;
                                }
                            }
                            y_ptr += stride;
                        }
                    }
                }
                FLI_COPY | FLI_DTA_COPY => {
                    if self.pix_fmt == AV_PIX_FMT_PAL8 && chunk_type == FLI_DTA_COPY {
                        // not handled in 8bpp upstream; resync handles skip
                    } else if self.pix_fmt == AV_PIX_FMT_PAL8 {
                        let align4 = (w + 3) / 4 * 4;
                        if chunk_size - 6 != align4 * h {
                            g.skip(chunk_size.saturating_sub(6));
                        } else {
                            let mut y_ptr = 0usize;
                            while Self::check_ptr(y_ptr, w, hi) {
                                let n = w.min(g.left());
                                plane[y_ptr..y_ptr + n].copy_from_slice(&data[g.pos..g.pos + n]);
                                g.pos += n;
                                if w & 3 != 0 {
                                    g.skip(4 - (w & 3));
                                }
                                y_ptr += stride;
                            }
                        }
                    } else if bpp == 2 {
                        if chunk_size - 6 > ((w + 1) / 2 * 2 * h) * 2 {
                            g.skip(chunk_size.saturating_sub(6));
                        } else {
                            if g.left() < 2 * w * h {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let mut y_ptr = 0usize;
                            while Self::check_ptr(y_ptr, 2 * w, hi) {
                                for _ in 0..w {
                                    let v = g.le16();
                                    plane[y_ptr..y_ptr + 2].copy_from_slice(&v.to_le_bytes());
                                    y_ptr += 2;
                                }
                                y_ptr += stride - 2 * w;
                                if w & 1 != 0 {
                                    g.skip(2);
                                }
                            }
                        }
                    } else {
                        if chunk_size - 6 > ((w + 1) / 2 * 2 * h) * 3 {
                            g.skip(chunk_size.saturating_sub(6));
                        } else {
                            let mut y_ptr = 0usize;
                            while Self::check_ptr(y_ptr, 3 * w, hi) {
                                let n = (3 * w).min(g.left());
                                plane[y_ptr..y_ptr + n].copy_from_slice(&data[g.pos..g.pos + n]);
                                g.pos += n;
                                if w & 1 != 0 {
                                    g.skip(3);
                                }
                                y_ptr += stride;
                            }
                        }
                    }
                }
                FLI_MINI => {}
                _ => {}
            }
            if (after_chunk as i64) - (g.pos as i64) >= 0 {
                g.skip(after_chunk - g.pos);
            } else {
                break;
            }
            frame_size = frame_size.saturating_sub(chunk_size);
            num_chunks -= 1;
        }

        let mut frame = AVFrame::new();
        frame.format = self.pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        if self.pix_fmt == AV_PIX_FMT_PAL8 {
            let mut pal = vec![0u8; 1024];
            for (i, v) in self.palette.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }
}

impl Decoder for FlicDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        match ed.len() {
            0 | 12 | 128 | 256 | 904 | 1024 => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }
        self.width = par.width;
        self.height = par.height;
        let depth;
        if ed.len() == 12 {
            self.fli_type = FLC_MC_TYPE_CODE;
            depth = 8;
        } else if ed.len() == 1024 {
            for i in 0..256 {
                self.palette[i] = u32::from_le_bytes(ed[i * 4..i * 4 + 4].try_into().unwrap());
            }
            depth = 8;
            self.fli_type = 0;
        } else if ed.is_empty() || ed.len() == 256 || ed.len() == 904 {
            self.fli_type = FLI_TYPE_CODE;
            depth = 8;
        } else {
            self.fli_type = i16::from_le_bytes([ed[4], ed[5]]) as i32;
            depth = i16::from_le_bytes([ed[12], ed[13]]) as i32;
        }
        let depth = if depth == 0 { 8 } else { depth };
        let depth = if self.fli_type == FLC_FLX_TYPE_CODE && depth == 16 { 15 } else { depth };
        self.pix_fmt = match depth {
            1 => 9, // MONOWHITE
            8 => AV_PIX_FMT_PAL8,
            15 => AV_PIX_FMT_RGB555,
            16 => AV_PIX_FMT_RGB565,
            24 => AV_PIX_FMT_BGR24,
            _ => return Err(AVERROR_INVALIDDATA),
        };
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
        self.plane.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FLIC
    }

    fn name(&self) -> &'static str {
        "flic"
    }
}
