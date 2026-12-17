//! Westwood Studios VQA video decoder - port of `libavcodec/vqavideo.c`
//! (release/9.1).
//!
//! Handles VQA versions 1-3: PAL8 output (versions 1/2, split 12-bit vector
//! indices) and RGB555LE high-color output (version 3).  The 42-byte VQHD
//! payload is expected as extradata.  The output frame persists across
//! packets (`ff_reget_buffer` upstream).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WS_VQA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555};
use rustmpeg_util::{
    averror, AVBuffer, AVFrame, AVPacket, AVERROR_BUG, AVERROR_EOF, AVERROR_INVALIDDATA,
};
use std::collections::VecDeque;

const PALETTE_COUNT: usize = 256;
const VQA_HEADER_SIZE: usize = 0x2A;
const MAX_CODEBOOK_VECTORS: usize = 0xFF00;
const SOLID_PIXEL_VECTORS: usize = 0x100;
const MAX_VECTORS: usize = MAX_CODEBOOK_VECTORS + SOLID_PIXEL_VECTORS;
const MAX_CODEBOOK_SIZE: usize = MAX_VECTORS * 4 * 4 * 2;

const CBF0_TAG: u32 = u32::from_be_bytes(*b"CBF0");
const CBFZ_TAG: u32 = u32::from_be_bytes(*b"CBFZ");
const CBP0_TAG: u32 = u32::from_be_bytes(*b"CBP0");
const CBPZ_TAG: u32 = u32::from_be_bytes(*b"CBPZ");
const CPL0_TAG: u32 = u32::from_be_bytes(*b"CPL0");
const CPLZ_TAG: u32 = u32::from_be_bytes(*b"CPLZ");
const VPTZ_TAG: u32 = u32::from_be_bytes(*b"VPTZ");
const VPTR_TAG: u32 = u32::from_be_bytes(*b"VPTR");
const VPRZ_TAG: u32 = u32::from_be_bytes(*b"VPRZ");

/// `GetByteContext`: checked reads, past-the-end yields 0 / clamps.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn tell(&self) -> usize {
        self.pos
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn peek_u8(&self) -> u8 {
        self.data.get(self.pos).copied().unwrap_or(0)
    }
    fn get_be32(&mut self) -> u32 {
        ((self.get_u8() as u32) << 24)
            | ((self.get_u8() as u32) << 16)
            | ((self.get_u8() as u32) << 8)
            | self.get_u8() as u32
    }
    fn get_le16(&mut self) -> u16 {
        u16::from_le_bytes([self.get_u8(), self.get_u8()])
    }
    fn skip(&mut self, n: u32) {
        let n = (n as usize).min(self.left());
        self.pos += n;
    }
    fn seek(&mut self, pos: usize) {
        self.pos = pos.min(self.data.len());
    }
    /// `bytestream2_get_buffer`; returns the number of bytes copied.
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.left());
        dst[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

#[derive(Debug)]
pub struct VqaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: usize,
    height: usize,
    vector_width: usize,
    vector_height: usize,
    vqa_version: i32,
    pix_fmt: i32,
    codebook: Vec<u8>,
    next_codebook_buffer: Vec<u8>,
    next_codebook_buffer_index: usize,
    decode_buffer: Vec<u8>,
    partial_countdown: i32,
    partial_count: i32,
    palette: [u32; PALETTE_COUNT],
    /// Persistent output frame plane (`ff_reget_buffer` upstream).
    plane: Vec<u8>,
}

impl Default for VqaDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            vector_width: 0,
            vector_height: 0,
            vqa_version: 0,
            pix_fmt: -1,
            codebook: Vec::new(),
            next_codebook_buffer: Vec::new(),
            next_codebook_buffer_index: 0,
            decode_buffer: Vec::new(),
            partial_countdown: 0,
            partial_count: 0,
            palette: [0; PALETTE_COUNT],
            plane: Vec::new(),
        }
    }
}

impl VqaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn bytes_per_vector(&self) -> usize {
        4 * self.vector_height * 2
    }

    fn check_count(dest_index: i64, count: i64, dest_size: i64) -> Result<(), i32> {
        if dest_index + count > dest_size {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn check_copy(idx: i64, count: i64, dest_size: i64) -> Result<(), i32> {
        if idx < 0 || idx + count > dest_size {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `decode_format80`: RLE-ish expansion used for codebooks and tile maps.
    fn decode_format80(
        gb: &mut ByteReader,
        src_size: i32,
        dest: &mut [u8],
        check_size: bool,
    ) -> Result<(), i32> {
        let dest_size = dest.len() as i64;
        if src_size < 0 || src_size as usize > gb.left() {
            return Err(AVERROR_INVALIDDATA);
        }
        let relative = gb.peek_u8() == 0;
        if relative {
            let _ = gb.get_u8();
        }
        let start = gb.tell() as i64;
        let mut dest_index: i64 = 0;
        while gb.tell() as i64 - start < src_size as i64 {
            let opcode = gb.get_u8();
            if opcode == 0x80 {
                break;
            }
            if dest_index >= dest_size {
                return Err(AVERROR_INVALIDDATA);
            }
            if opcode == 0xFF {
                let count = gb.get_le16() as i64;
                let mut src_pos = gb.get_le16() as i64;
                if relative {
                    src_pos = dest_index - src_pos;
                }
                Self::check_count(dest_index, count, dest_size)?;
                Self::check_copy(src_pos, count, dest_size)?;
                for i in 0..count {
                    dest[(dest_index + i) as usize] = dest[(src_pos + i) as usize];
                }
                dest_index += count;
            } else if opcode == 0xFE {
                let count = gb.get_le16() as i64;
                let color = gb.get_u8();
                Self::check_count(dest_index, count, dest_size)?;
                dest[dest_index as usize..(dest_index + count) as usize].fill(color);
                dest_index += count;
            } else if opcode & 0xC0 == 0xC0 {
                let count = (opcode & 0x3F) as i64 + 3;
                let mut src_pos = gb.get_le16() as i64;
                if relative {
                    src_pos = dest_index - src_pos;
                }
                Self::check_count(dest_index, count, dest_size)?;
                Self::check_copy(src_pos, count, dest_size)?;
                for i in 0..count {
                    dest[(dest_index + i) as usize] = dest[(src_pos + i) as usize];
                }
                dest_index += count;
            } else if opcode > 0x80 {
                let count = (opcode & 0x3F) as i64;
                Self::check_count(dest_index, count, dest_size)?;
                let _ = gb.get_buffer(
                    &mut dest[dest_index as usize..(dest_index + count) as usize],
                );
                dest_index += count;
            } else {
                let count = ((opcode & 0x70) >> 4) as i64 + 3;
                let src_pos = gb.get_u8() as i64 | ((opcode & 0x0F) as i64) << 8;
                Self::check_count(dest_index, count, dest_size)?;
                Self::check_copy(dest_index - src_pos, count, dest_size)?;
                for i in 0..count {
                    dest[(dest_index + i) as usize] = dest[(dest_index - src_pos + i) as usize];
                }
                dest_index += count;
            }
        }
        if check_size && dest_index < dest_size {
            dest[dest_index as usize..].fill(0);
        }
        Ok(())
    }

    /// Scan the chunk list, returning the byte offset of each wanted chunk's
    /// size field (upstream records `bytestream2_tell` right after the tag).
    fn scan_chunks(
        gb: &mut ByteReader,
        wanted: &[u32],
        found: &mut [Option<usize>],
    ) {
        while gb.left() >= 8 {
            let chunk_type = gb.get_be32();
            let index = gb.tell();
            let chunk_size = gb.get_be32();
            if let Some(k) = wanted.iter().position(|&t| t == chunk_type) {
                found[k] = Some(index);
            }
            gb.skip(chunk_size.wrapping_add(chunk_size & 1));
        }
    }

    fn decode_frame_pal8(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut gb = ByteReader::new(data);
        let wanted = [
            CBF0_TAG, CBFZ_TAG, CBP0_TAG, CBPZ_TAG, CPL0_TAG, CPLZ_TAG, VPTZ_TAG,
        ];
        let mut found = [None; 7];
        Self::scan_chunks(&mut gb, &wanted, &mut found);
        let (cbf0, cbfz, cbp0, cbpz, cpl0, cplz, vptz) =
            (found[0], found[1], found[2], found[3], found[4], found[5], found[6]);

        if cpl0.is_some() && cplz.is_some() {
            return Err(AVERROR_INVALIDDATA);
        }
        // CPLZ decompression is "yet to be handled" upstream.
        if let Some(idx) = cpl0 {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as usize;
            if chunk_size / 3 > 256 || chunk_size > gb.left() {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..chunk_size / 3 {
                let r = gb.get_u8().wrapping_mul(4) as u32;
                let g = gb.get_u8().wrapping_mul(4) as u32;
                let b = gb.get_u8().wrapping_mul(4) as u32;
                self.palette[i] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                self.palette[i] |= (self.palette[i] >> 6) & 0x3_0303;
            }
        }

        if cbf0.is_some() && cbfz.is_some() {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(idx) = cbfz {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as i32;
            Self::decode_format80(&mut gb, chunk_size, &mut self.codebook, false)?;
        }
        if let Some(idx) = cbf0 {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as usize;
            if chunk_size > MAX_CODEBOOK_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let _ = gb.get_buffer(&mut self.codebook[..chunk_size]);
        }

        let idx = vptz.ok_or(AVERROR_INVALIDDATA)?;
        gb.seek(idx);
        let chunk_size = gb.get_be32() as i32;
        Self::decode_format80(&mut gb, chunk_size, &mut self.decode_buffer, true)?;

        let index_shift = if self.vector_height == 4 { 4 } else { 3 };
        let width = self.width;
        let height = self.height;
        let vh = self.vector_height;
        let stride = width;
        let mut lobytes = 0usize;
        let mut hibytes = self.decode_buffer.len() / 2;
        for y in (0..height).step_by(vh) {
            for x in (0..width).step_by(4) {
                let pixel_ptr = y * stride + x;
                let mut vector_index: i64;
                let mut lines: i64;
                match self.vqa_version {
                    1 => {
                        let lobyte = self
                            .decode_buffer
                            .get(lobytes * 2)
                            .copied()
                            .unwrap_or(0) as i64;
                        let hibyte = self
                            .decode_buffer
                            .get(lobytes * 2 + 1)
                            .copied()
                            .unwrap_or(0) as i64;
                        vector_index = ((hibyte << 8) | lobyte) >> 3;
                        vector_index <<= index_shift;
                        lines = vh as i64;
                        if hibyte == 0xFF {
                            let mut pp = pixel_ptr;
                            while lines > 0 {
                                for k in 0..4 {
                                    if let Some(p) = self.plane.get_mut(pp + k) {
                                        *p = 255 - lobyte as u8;
                                    }
                                }
                                pp += stride;
                                lines -= 1;
                            }
                            lines = 0;
                        }
                    }
                    2 => {
                        let lobyte = self
                            .decode_buffer
                            .get(lobytes)
                            .copied()
                            .unwrap_or(0) as i64;
                        let hibyte = self
                            .decode_buffer
                            .get(hibytes)
                            .copied()
                            .unwrap_or(0) as i64;
                        vector_index = (hibyte << 8) | lobyte;
                        vector_index <<= index_shift;
                        lines = vh as i64;
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
                lobytes += 1;
                hibytes += 1;
                let mut row = 0usize;
                while lines > 0 {
                    for k in 0..4 {
                        let v = if vector_index >= 0 {
                            self.codebook
                                .get(vector_index as usize + k)
                                .copied()
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        if let Some(p) = self.plane.get_mut(pixel_ptr + row * stride + k) {
                            *p = v;
                        }
                    }
                    vector_index += 4;
                    row += 1;
                    lines -= 1;
                }
            }
        }

        // handle partial codebook
        if cbp0.is_some() && cbpz.is_some() {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(idx) = cbp0 {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as usize;
            if chunk_size > MAX_CODEBOOK_SIZE - self.next_codebook_buffer_index {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = gb.get_buffer(
                &mut self.next_codebook_buffer[self.next_codebook_buffer_index
                    ..self.next_codebook_buffer_index + chunk_size],
            );
            if n != chunk_size {
                return Err(AVERROR_INVALIDDATA);
            }
            self.next_codebook_buffer_index += chunk_size;
            self.partial_countdown -= 1;
            if self.partial_countdown <= 0 {
                let n = self.next_codebook_buffer_index;
                self.codebook[..n].copy_from_slice(&self.next_codebook_buffer[..n]);
                self.next_codebook_buffer_index = 0;
                self.partial_countdown = self.partial_count;
            }
        }
        if let Some(idx) = cbpz {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as usize;
            if chunk_size > MAX_CODEBOOK_SIZE - self.next_codebook_buffer_index {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = gb.get_buffer(
                &mut self.next_codebook_buffer[self.next_codebook_buffer_index
                    ..self.next_codebook_buffer_index + chunk_size],
            );
            if n != chunk_size {
                return Err(AVERROR_INVALIDDATA);
            }
            self.next_codebook_buffer_index += chunk_size;
            self.partial_countdown -= 1;
            if self.partial_countdown <= 0 {
                let size = self.next_codebook_buffer_index as i32;
                let mut gb2 = ByteReader::new(&self.next_codebook_buffer);
                let res = Self::decode_format80(&mut gb2, size, &mut self.codebook, false);
                self.next_codebook_buffer_index = 0;
                self.partial_countdown = self.partial_count;
                res?;
            }
        }
        Ok(())
    }

    fn decode_frame_hicolor(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut gb = ByteReader::new(data);
        let wanted = [CBF0_TAG, CBFZ_TAG, VPTR_TAG, VPRZ_TAG];
        let mut found = [None; 4];
        Self::scan_chunks(&mut gb, &wanted, &mut found);
        let (cbf0, cbfz, vptr, vprz) = (found[0], found[1], found[2], found[3]);

        if cbf0.is_some() && cbfz.is_some() {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(idx) = cbfz {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as i32;
            Self::decode_format80(&mut gb, chunk_size, &mut self.codebook, false)?;
        }
        if let Some(idx) = cbf0 {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as usize;
            if chunk_size > MAX_CODEBOOK_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let _ = gb.get_buffer(&mut self.codebook[..chunk_size]);
        }

        if let Some(idx) = vptr {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as usize;
            if chunk_size > self.decode_buffer.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let _ = gb.get_buffer(&mut self.decode_buffer[..chunk_size]);
        } else if let Some(idx) = vprz {
            gb.seek(idx);
            let chunk_size = gb.get_be32() as i32;
            Self::decode_format80(&mut gb, chunk_size, &mut self.decode_buffer, false)?;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb_stream = ByteReader::new(&self.decode_buffer);
        let width = self.width;
        let height = self.height;
        let vh = self.vector_height;
        let stride = width * 2;
        let bpv = self.bytes_per_vector();
        for y_pos in (0..height).step_by(vh) {
            let mut x_pos = 0usize;
            while x_pos < width {
                if gb_stream.left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let code = gb_stream.get_le16();
                let ty = code >> 13;
                let code = (code & 0x1FFF) as i64;
                let vector_index_init: i64;
                let mut count: i64;
                if ty == 0 {
                    x_pos += 4 * code as usize;
                    continue;
                } else if ty < 3 {
                    vector_index_init = code & 0xFF;
                    count = ((code & 0x1F00) >> 7) + 1 + ty as i64;
                } else if ty < 5 {
                    vector_index_init = code;
                    count = 1;
                } else if ty < 7 {
                    vector_index_init = code;
                    count = gb_stream.get_u8() as i64;
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
                if count < 0 || count > ((width - x_pos) / 4) as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut vector_index = vector_index_init;
                while count > 0 && x_pos < width {
                    count -= 1;
                    if vector_index < 0 || vector_index as usize >= MAX_VECTORS {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let src_base = vector_index as usize * bpv;
                    let dst_base = y_pos * stride + 2 * x_pos;
                    for yy in 0..vh {
                        for k in 0..8 {
                            let v = self
                                .codebook
                                .get(src_base.wrapping_add(yy * 8 + k))
                                .copied()
                                .unwrap_or(0);
                            if let Some(p) = self.plane.get_mut(dst_base + yy * stride + k) {
                                *p = v;
                            }
                        }
                    }
                    if ty == 2 && count > 0 {
                        vector_index = gb_stream.get_u8() as i64;
                    }
                    x_pos += 4;
                }
                if count > 0 {
                    return Err(AVERROR_BUG);
                }
            }
        }
        Ok(())
    }

    fn make_frame(&self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = self.pix_fmt;
        let stride = if self.pix_fmt == AV_PIX_FMT_PAL8 {
            self.width
        } else {
            self.width * 2
        };
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        if self.pix_fmt == AV_PIX_FMT_PAL8 {
            let mut pal = Vec::with_capacity(1024);
            for v in self.palette {
                pal.extend_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        frame
    }
}

impl Decoder for VqaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() != VQA_HEADER_SIZE {
            return Err(averror(22));
        }
        self.vqa_version = ed[0] as i32;
        if !(1..=3).contains(&self.vqa_version) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = u16::from_le_bytes([ed[6], ed[7]]) as usize;
        self.height = u16::from_le_bytes([ed[8], ed[9]]) as usize;
        if self.width == 0 || self.height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.vector_width = ed[10] as usize;
        self.vector_height = ed[11] as usize;
        self.partial_count = ed[13] as i32;
        self.partial_countdown = self.partial_count;
        let colors = (ed[14] as i32) << 8 | ed[15] as i32;
        self.pix_fmt = if colors > 0 {
            AV_PIX_FMT_PAL8
        } else {
            AV_PIX_FMT_RGB555
        };
        if self.vector_width != 4 || (self.vector_height != 2 && self.vector_height != 4) {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width % self.vector_width != 0 || self.height % self.vector_height != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.codebook = vec![0u8; MAX_CODEBOOK_SIZE];
        self.next_codebook_buffer = vec![0u8; MAX_CODEBOOK_SIZE];
        self.decode_buffer =
            vec![0u8; (self.width / self.vector_width) * (self.height / self.vector_height) * 2];
        // initialize the solid-color vectors
        if self.vector_height == 4 {
            let mut codebook_index = 0xFF00 * 16;
            for i in 0..256usize {
                for _ in 0..16 {
                    self.codebook[codebook_index] = i as u8;
                    codebook_index += 1;
                }
            }
        } else {
            let mut codebook_index = 0xF00 * 8;
            for i in 0..256usize {
                for _ in 0..8 {
                    self.codebook[codebook_index] = i as u8;
                    codebook_index += 1;
                }
            }
        }
        self.next_codebook_buffer_index = 0;
        self.plane = vec![0u8; self.width * self.height * if self.pix_fmt == AV_PIX_FMT_PAL8 { 1 } else { 2 }];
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
                let data = pkt.data();
                if self.pix_fmt == AV_PIX_FMT_PAL8 {
                    self.decode_frame_pal8(data)?;
                } else if self.pix_fmt == AV_PIX_FMT_RGB555 {
                    self.decode_frame_hicolor(data)?;
                } else {
                    return Err(AVERROR_BUG);
                }
                let frame = self.make_frame();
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
        AV_CODEC_ID_WS_VQA
    }

    fn name(&self) -> &'static str {
        "vqavideo"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(version: u8, w: u16, h: u16, vw: u8, vh: u8, colors: u16) -> Vec<u8> {
        let mut e = vec![0u8; 42];
        e[0] = version;
        e[6..8].copy_from_slice(&w.to_le_bytes());
        e[8..10].copy_from_slice(&h.to_le_bytes());
        e[10] = vw;
        e[11] = vh;
        e[13] = 8;
        e[14..16].copy_from_slice(&colors.to_be_bytes());
        e
    }

    fn par(extra: Vec<u8>) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_WS_VQA);
        p.extradata = extra;
        p
    }

    #[test]
    fn open_validates_the_vqhd_header() {
        let mut d = VqaDecoder::new();
        assert_eq!(d.open(&par(vec![0u8; 41])).unwrap_err(), averror(22));
        assert_eq!(d.open(&par(header(0, 8, 8, 4, 2, 1))).unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(d.open(&par(header(2, 8, 8, 8, 2, 1))).unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(d.open(&par(header(2, 8, 8, 4, 3, 1))).unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(d.open(&par(header(2, 10, 8, 4, 2, 1))).unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(d.open(&par(header(2, 8, 6, 4, 4, 1))).unwrap_err(), AVERROR_INVALIDDATA);
        assert!(d.open(&par(header(2, 8, 8, 4, 2, 0))).is_ok());
    }

    #[test]
    fn format80_fill_copy_and_zero_pad() {
        let stream = [0xFE, 4, 0, 0xAB, 0xFF, 4, 0, 0, 0, 0x80];
        let mut gb = ByteReader::new(&stream);
        let mut dest = [0x55u8; 16];
        VqaDecoder::decode_format80(&mut gb, stream.len() as i32, &mut dest, true).unwrap();
        assert_eq!(
            dest,
            [0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn format80_relative_reference() {
        let stream = [0x00, 0xFE, 4, 0, 0x11, 0xC1, 2, 0, 0x80];
        let mut gb = ByteReader::new(&stream);
        let mut dest = [0u8; 8];
        VqaDecoder::decode_format80(&mut gb, stream.len() as i32, &mut dest, false).unwrap();
        assert_eq!(dest, [0x11; 8]);
    }

    #[test]
    fn format80_rejects_out_of_range_copy() {
        // 0xFF copy count=4 from pos 100 in a 8-byte destination
        let stream = [0xFF, 4, 0, 100, 0, 0x80];
        let mut gb = ByteReader::new(&stream);
        let mut dest = [0u8; 8];
        assert_eq!(
            VqaDecoder::decode_format80(&mut gb, stream.len() as i32, &mut dest, false)
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn solid_color_vectors_are_initialized() {
        let mut d = VqaDecoder::new();
        d.open(&par(header(2, 8, 8, 4, 4, 1))).unwrap();
        assert_eq!(d.codebook[0xFF00 * 16], 0);
        assert_eq!(d.codebook[(0xFF00 + 200) * 16], 200);
        assert_eq!(d.plane.len(), 64);

        let mut d = VqaDecoder::new();
        d.open(&par(header(2, 8, 8, 4, 2, 1))).unwrap();
        assert_eq!(d.codebook[(0xF00 + 200) * 8], 200);
    }

    #[test]
    fn vqa1_render_and_solid_fill() {
        let mut d = VqaDecoder::new();
        d.open(&par(header(1, 8, 8, 4, 2, 1))).unwrap();
        // CBF0: codebook[0..16], vectors 8 and 12.. hold the visible pattern.
        let mut cb = [0u8; 16];
        cb[8..12].copy_from_slice(&[10, 11, 12, 13]);
        cb[12..16].copy_from_slice(&[20, 21, 22, 23]);
        let mut pkt = Vec::new();
        pkt.extend_from_slice(b"CBF0");
        pkt.extend_from_slice(&16u32.to_be_bytes());
        pkt.extend_from_slice(&cb);
        // VPTZ: raw copy of 8 bytes then end.  Per block: lo, hi.
        // block0 -> vector 8, block1 -> vector 0,
        // block2 -> solid-fill hack (hi == 0xFF), block3 -> vector 0.
        pkt.extend_from_slice(b"VPTZ");
        pkt.extend_from_slice(&10u32.to_be_bytes());
        pkt.extend_from_slice(&[0x88, 8, 0, 0, 0, 5, 0xFF, 0, 0, 0x80]);
        let p = AVPacket::new(&pkt);
        d.send_packet(Some(&p)).unwrap();
        let f = d.receive_frame().unwrap();
        let y = f.plane(0);
        assert_eq!(&y[0..8], &[10, 11, 12, 13, 0, 0, 0, 0]);
        assert_eq!(&y[8..16], &[20, 21, 22, 23, 0, 0, 0, 0]);
        assert_eq!(&y[16..24], &[250, 250, 250, 250, 0, 0, 0, 0]);
        assert_eq!(&y[24..32], &[250, 250, 250, 250, 0, 0, 0, 0]);
    }

    #[test]
    fn cbpz_partial_codebook_is_decompressed() {
        let mut e = header(2, 8, 8, 4, 2, 1);
        e[13] = 1; // partial_count = 1: replace the codebook after one chunk
        let mut d = VqaDecoder::new();
        d.open(&par(e)).unwrap();
        let mut pkt = Vec::new();
        pkt.extend_from_slice(b"VPTZ");
        pkt.extend_from_slice(&2u32.to_be_bytes());
        pkt.extend_from_slice(&[0x80, 0x00]);
        pkt.extend_from_slice(b"CBPZ");
        // 0xFE run of 4 bytes 0x22, then end
        let payload = [0xFE, 4, 0, 0x22, 0x80];
        pkt.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        pkt.extend_from_slice(&payload);
        let p = AVPacket::new(&pkt);
        d.send_packet(Some(&p)).unwrap();
        assert_eq!(&d.codebook[0..4], &[0x22; 4]);
        assert_eq!(d.next_codebook_buffer_index, 0);
        assert_eq!(d.partial_countdown, 1);
    }

    #[test]
    fn every_prefix_never_panics() {
        // CBF0 (4 bytes) + VPTZ (8 bytes)
        let mut pkt = Vec::new();
        pkt.extend_from_slice(b"CBF0");
        pkt.extend_from_slice(&4u32.to_be_bytes());
        pkt.extend_from_slice(&[1, 2, 3, 4]);
        pkt.extend_from_slice(b"VPTZ");
        pkt.extend_from_slice(&8u32.to_be_bytes());
        pkt.extend_from_slice(&[0x81, 0x00, 0xFE, 0x3F, 0x1F, 0x00, 0xFE, 0x3F]);
        let mut d = VqaDecoder::new();
        d.open(&par(header(2, 8, 8, 4, 2, 1))).unwrap();
        for cut in 0..=pkt.len() {
            let p = AVPacket::new(&pkt[..cut]);
            let _ = d.send_packet(Some(&p));
            let _ = d.receive_frame();
        }
        // garbage bytes on a hicolor stream too
        let mut d = VqaDecoder::new();
        d.open(&par(header(3, 8, 8, 4, 2, 0))).unwrap();
        let mut seed = 0xDEAD_BEEFu32;
        for len in [0usize, 1, 2, 7, 8, 33, 128] {
            let buf: Vec<u8> = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 16) as u8
                })
                .collect();
            let p = AVPacket::new(&buf);
            let _ = d.send_packet(Some(&p));
            let _ = d.receive_frame();
        }
    }
}
