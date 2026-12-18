//! Amazing Studio Packed Animation File video decoder - port of
//! `libavcodec/pafvideo.c`.
//!
//! Four rotating reference pictures (`frame[4]`) are kept; each packet
//! decodes 4x4 blocks with one of four modes (block-motion/VQ, raw,
//! reference copy, RLE) and the active picture is copied into a PAL8
//! output frame. The palette lives inside the picture plane and is
//! updated by `0x40` packets.
//!
//! Limits: the C decoder performs unchecked writes/reads on malformed
//! streams (UB); the port bounds-checks them (skipped writes, 0 reads) so
//! it never panics. The embedded FATE prefix covers the RLE mode; the
//! full 152-frame sample was verified in development and covers the
//! block-motion path too. Raw mode (case 1) is unit-tested only.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PAF_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const BLOCK_SEQUENCES: [[u8; 8]; 16] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [2, 0, 0, 0, 0, 0, 0, 0],
    [5, 7, 0, 0, 0, 0, 0, 0],
    [5, 0, 0, 0, 0, 0, 0, 0],
    [6, 0, 0, 0, 0, 0, 0, 0],
    [5, 7, 5, 7, 0, 0, 0, 0],
    [5, 7, 5, 0, 0, 0, 0, 0],
    [5, 7, 6, 0, 0, 0, 0, 0],
    [5, 5, 0, 0, 0, 0, 0, 0],
    [3, 0, 0, 0, 0, 0, 0, 0],
    [6, 6, 0, 0, 0, 0, 0, 0],
    [2, 4, 0, 0, 0, 0, 0, 0],
    [2, 4, 5, 7, 0, 0, 0, 0],
    [2, 4, 5, 0, 0, 0, 0, 0],
    [2, 4, 6, 0, 0, 0, 0, 0],
    [2, 4, 5, 7, 5, 7, 0, 0],
];

/// `GetByteContext` over the packet.
struct ByteCtx<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCtx<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> i32 {
        (self.buf.len() - self.pos) as i32
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn skip(&mut self, size: u32) {
        self.pos += (self.bytes_left() as u32).min(size) as usize;
    }

    fn skipu(&mut self, size: u32) {
        // C advances unchecked; clamp for the safe port (callers check).
        self.pos = (self.pos + size as usize).min(self.buf.len());
    }

    fn get_byte(&mut self) -> u8 {
        if self.bytes_left() < 1 {
            self.pos = self.buf.len();
            return 0;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        b
    }

    fn get_byteu(&mut self) -> u8 {
        // Callers guarantee availability; clamp for the safe port.
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos = (self.pos + 1).min(self.buf.len());
        b
    }

    fn get_be16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_be_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let size2 = (self.bytes_left() as usize).min(dst.len());
        dst[..size2].copy_from_slice(&self.buf[self.pos..self.pos + size2]);
        self.pos += size2;
        size2
    }

    fn get_bufferu(&mut self, dst: &mut [u8]) -> usize {
        // Callers guarantee availability; clamp for the safe port.
        let size2 = (self.bytes_left() as usize).min(dst.len());
        dst[..size2].copy_from_slice(&self.buf[self.pos..self.pos + size2]);
        self.pos += size2;
        size2
    }
}

/// `PAFVideoDecContext`.
#[derive(Debug)]
pub struct PafVideoDecoder {
    width: usize,
    height: usize,
    current_frame: usize,
    frames: [Vec<u8>; 4],
    dirty: [bool; 4],
    frame_size: usize,
    video_size: usize,
    pic_plane: Vec<u8>,
    pic_pal: Vec<u8>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PafVideoDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PafVideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            current_frame: 0,
            frames: std::array::from_fn(|_| Vec::new()),
            dirty: [false; 4],
            frame_size: 0,
            video_size: 0,
            pic_plane: Vec::new(),
            pic_pal: vec![0; 1024],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `set_src_position`: returns `(page, src, send)`.
    fn set_src_position(&self, gb: &mut ByteCtx) -> (usize, usize, usize) {
        let val = gb.get_be16() as usize;
        let page = val >> 14;
        let x = val & 0x7F;
        let y = (val >> 7) & 0x7F;
        (page, x * 2 + y * 2 * self.width, self.frame_size)
    }

    /// `read4x4block`.
    fn read4x4block(gb: &mut ByteCtx, frame: &mut [u8], mut dst: usize, width: usize) {
        for _ in 0..4 {
            if dst + 4 <= frame.len() {
                gb.get_buffer(&mut frame[dst..dst + 4]);
            } else {
                let mut tmp = [0u8; 4];
                gb.get_buffer(&mut tmp);
            }
            dst += width;
        }
    }

    /// `copy_color_mask`.
    fn copy_color_mask(frame: &mut [u8], dst: usize, width: usize, mask: u8, color: u8) {
        for i in 0..4 {
            if mask & (1 << (7 - i)) != 0 {
                if let Some(p) = frame.get_mut(dst + i) {
                    *p = color;
                }
            }
            if mask & (1 << (3 - i)) != 0 {
                if let Some(p) = frame.get_mut(dst + width + i) {
                    *p = color;
                }
            }
        }
    }

    /// `copy_src_mask` from `frames[page]` to `frames[cur]`. When both are
    /// the same picture the C element-by-element read/write order is
    /// preserved; otherwise a snapshot is exact.
    fn copy_src_mask(
        frames: &mut [Vec<u8>; 4],
        page: usize,
        cur: usize,
        dst: usize,
        width: usize,
        mask: u8,
        src: usize,
    ) {
        if page == cur {
            for i in 0..4 {
                if mask & (1 << (7 - i)) != 0 {
                    let v = frames[cur].get(src + i).copied();
                    if let (Some(v), Some(p)) = (v, frames[cur].get_mut(dst + i)) {
                        *p = v;
                    }
                }
                if mask & (1 << (3 - i)) != 0 {
                    let v = frames[cur].get(src + width + i).copied();
                    if let (Some(v), Some(p)) = (v, frames[cur].get_mut(dst + width + i)) {
                        *p = v;
                    }
                }
            }
        } else {
            let mut vals = [0u8; 8];
            for i in 0..4 {
                vals[i] = frames[page].get(src + i).copied().unwrap_or(0);
                vals[4 + i] = frames[page].get(src + width + i).copied().unwrap_or(0);
            }
            for i in 0..4 {
                if mask & (1 << (7 - i)) != 0 {
                    if let Some(p) = frames[cur].get_mut(dst + i) {
                        *p = vals[i];
                    }
                }
                if mask & (1 << (3 - i)) != 0 {
                    if let Some(p) = frames[cur].get_mut(dst + width + i) {
                        *p = vals[4 + i];
                    }
                }
            }
        }
    }

    /// `decode_0`.
    fn decode_0(&mut self, gb: &mut ByteCtx, pkt: &[u8], code: u8) -> Result<(), i32> {
        let width = self.width;
        let frame_size = self.frame_size;
        let mut mask = 0u8;
        let mut color = 0u8;

        let mut i = gb.get_byte() as i32;
        if i != 0 {
            if code & 0x10 != 0 {
                let align = gb.tell() & 3;
                if align != 0 {
                    gb.skip((4 - align) as u32);
                }
            }
            loop {
                let val = gb.get_be16() as usize;
                let page = val >> 14;
                let x = (val & 0x7F) * 2;
                let y = ((val >> 7) & 0x7F) * 2;
                let mut dst = x + y * width;
                let offset = (x & 0x7F) * 2;
                let j = (gb.get_le16() as u32).wrapping_add(offset as u32);
                let need = j.wrapping_sub(offset as u32).wrapping_mul(16);
                if (gb.bytes_left() as u32) < need {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.dirty[page] = true;
                let frame = &mut self.frames[page];
                let mut offset = offset as u32;
                loop {
                    offset = offset.wrapping_add(1);
                    if dst + 3 * width + 4 > frame_size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    Self::read4x4block(gb, frame, dst, width);
                    if (offset & 0x3F) == 0 {
                        dst += width * 3;
                    }
                    dst += 4;
                    if offset >= j {
                        break;
                    }
                }
                i -= 1;
                if i == 0 {
                    break;
                }
            }
        }

        let cur = self.current_frame;
        let mut dst = 0usize;
        let mut i = 0usize;
        let blocks = self.video_size / 16;
        loop {
            let (page, src, send) = self.set_src_position(gb);
            if src + 3 * width + 4 > send || dst + 3 * width + 4 > frame_size || gb.bytes_left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            // copy_block4(dst, src, width, width, 4): row by row, in order,
            // so overlapping rows behave exactly like the C memcpy chain.
            for r in 0..4 {
                let so = src + r * width;
                let do_ = dst + r * width;
                let row: [u8; 4] = self.frames[page][so..so + 4].try_into().unwrap();
                self.frames[cur][do_..do_ + 4].copy_from_slice(&row);
            }
            i += 1;
            if (i & 0x3F) == 0 {
                dst += width * 3;
            }
            dst += 4;
            if i >= blocks {
                break;
            }
        }

        let opcode_size = gb.get_le16() as usize;
        gb.skip(2);
        if (gb.bytes_left() as usize) < opcode_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let opcode_base = gb.tell();
        gb.skipu(opcode_size as u32);

        let mut op = 0usize;
        let mut dst = 0usize;
        let mut src = 0usize;
        let mut send = 0usize;
        let mut page = 0usize;
        for _i in (0..self.height).step_by(4) {
            for j in (0..width).step_by(4) {
                let mut k = 0usize;
                if op > opcode_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let opcode = if j & 4 != 0 {
                    let v = pkt.get(opcode_base + op).copied().unwrap_or(0) & 15;
                    op += 1;
                    v
                } else {
                    pkt.get(opcode_base + op).copied().unwrap_or(0) >> 4
                };
                while BLOCK_SEQUENCES[opcode as usize][k] != 0 {
                    let mut offset = width * 2;
                    let sub = BLOCK_SEQUENCES[opcode as usize][k];
                    k += 1;
                    match sub {
                        2 | 3 | 4 => {
                            if sub == 2 {
                                offset = 0;
                                color = gb.get_byte();
                            } else if sub == 3 {
                                color = gb.get_byte();
                            }
                            mask = gb.get_byte();
                            Self::copy_color_mask(
                                &mut self.frames[cur],
                                dst + offset,
                                width,
                                mask,
                                color,
                            );
                        }
                        5 | 6 | 7 => {
                            if sub == 5 {
                                offset = 0;
                            }
                            // C: only cases 5/6 fall through set_src_position;
                            // case 7 reuses the previous src/send.
                            if sub == 5 || sub == 6 {
                                let p = self.set_src_position(gb);
                                page = p.0;
                                src = p.1;
                                send = p.2;
                            }
                            if src + offset + width + 4 > send {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            mask = gb.get_byte();
                            Self::copy_src_mask(
                                &mut self.frames,
                                page,
                                cur,
                                dst + offset,
                                width,
                                mask,
                                src + offset,
                            );
                        }
                        _ => {}
                    }
                }
                dst += 4;
            }
            dst += width * 3;
        }

        Ok(())
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = ByteCtx::new(data);

        let code = gb.get_byte();
        if (code & 0xF) > 4 || (code & 0xF) == 3 {
            return Err(AVERROR_INVALIDDATA);
        }

        // discard_damaged_percentage is 0 by default.
        if (code & 0xF) == 0 && self.video_size as i64 / 32 - gb.bytes_left() as i64 > 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if code & 0x20 != 0 {
            self.pic_pal.iter_mut().for_each(|v| *v = 0);
            self.current_frame = 0;
        }

        if code & 0x40 != 0 {
            let index = gb.get_byte() as usize;
            let count = gb.get_byte() as usize + 1;
            if index + count > 256 {
                return Err(AVERROR_INVALIDDATA);
            }
            if gb.bytes_left() < (3 * count) as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..count {
                let mut r = gb.get_byteu() as u32;
                r = r << 2 | r >> 4;
                let mut g = gb.get_byteu() as u32;
                g = g << 2 | g >> 4;
                let mut b = gb.get_byteu() as u32;
                b = b << 2 | b >> 4;
                let v = (0xFFu32 << 24) | (r << 16) | (g << 8) | b;
                let o = (index + i) * 4;
                self.pic_pal[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        self.dirty[self.current_frame] = true;
        if code & 0x20 != 0 {
            for i in 0..4 {
                if self.dirty[i] {
                    self.frames[i].iter_mut().for_each(|v| *v = 0);
                }
                self.dirty[i] = false;
            }
        }

        match code & 0x0F {
            0 => self.decode_0(&mut gb, data, code)?,
            1 => {
                let cur = self.current_frame;
                gb.skip(2);
                if gb.bytes_left() < self.video_size as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let video_size = self.video_size;
                gb.get_bufferu(&mut self.frames[cur][..video_size]);
            }
            2 => {
                let frame = gb.get_byte() as usize;
                if frame > 3 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if frame != self.current_frame {
                    let src = self.frames[frame].clone();
                    self.frames[self.current_frame].copy_from_slice(&src);
                }
            }
            4 => {
                let end = self.video_size;
                let mut dst = 0usize;
                gb.skip(2);
                while dst < end {
                    if gb.bytes_left() < 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let c = gb.get_byteu() as i8;
                    let count = (c as i32).unsigned_abs() as usize + 1;
                    if dst + count > end {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let cur = self.current_frame;
                    if c < 0 {
                        let v = gb.get_byteu();
                        self.frames[cur][dst..dst + count].fill(v);
                    } else {
                        gb.get_buffer(&mut self.frames[cur][dst..dst + count]);
                    }
                    dst += count;
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let cur = self.current_frame;
        self.pic_plane
            .copy_from_slice(&self.frames[cur][..self.video_size]);
        self.current_frame = (self.current_frame + 1) & 3;

        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = self.width as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.pic_plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.pic_pal));
        Ok(frame)
    }
}

impl Decoder for PafVideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || (par.width & 3) != 0 || (par.height & 3) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        let aligned = (self.height + 255) & !255;
        self.frame_size = self.width * aligned;
        self.video_size = self.width * self.height;
        for f in &mut self.frames {
            *f = vec![0; self.frame_size];
        }
        self.pic_plane = vec![0; self.video_size];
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
                let f = self.decode_frame(pkt)?;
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
        AV_CODEC_ID_PAF_VIDEO
    }

    fn name(&self) -> &'static str {
        "paf_video"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn par(w: i32, h: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_PAF_VIDEO);
        p.width = w;
        p.height = h;
        p
    }

    #[test]
    fn raw_mode_copies_the_plane() {
        // Case 1 has no FATE sample packet; the raw copy is checked directly.
        let mut d = PafVideoDecoder::new();
        d.open(&par(16, 16)).unwrap();
        let raw: Vec<u8> = (0..256).map(|i| (i * 3) as u8).collect();
        let mut pkt = vec![0x21, 0xAA, 0xBB]; // key frame + raw mode
        pkt.extend_from_slice(&raw);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(&f.plane(0)[..256], &raw[..]);
    }

    #[test]
    fn reference_copy_and_palette_update() {
        let mut d = PafVideoDecoder::new();
        d.open(&par(16, 16)).unwrap();
        let raw = vec![7u8; 256];
        let mut pkt = vec![0x21, 0, 0];
        pkt.extend_from_slice(&raw);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let _ = d.receive_frame().unwrap();
        // Palette update (0x40) + reference copy of frame 0 (case 2).
        let pal_pkt = [0x42u8, 0, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        d.send_packet(Some(&AVPacket::new(&pal_pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(&f.plane(0)[..256], &raw[..]);
        // Palette entry 0 from rgb (1,2,3): each v -> v<<2 | v>>4.
        assert_eq!(&f.plane(1)[0..4], &[0x0C, 0x08, 0x04, 0xFF]);
    }

    #[test]
    fn invalid_mode_is_rejected() {
        let mut d = PafVideoDecoder::new();
        d.open(&par(16, 16)).unwrap();
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[0x03, 0, 0]))).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[0x05, 0, 0]))).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[0x00]))).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
