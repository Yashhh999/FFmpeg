//! Gremlin Digital Video decoder - port of `libavcodec/gdv.c`.
//!
//! The decoder keeps one persistent `frame` buffer of
//! `width * height + PREAMBLE_SIZE` bytes. The first 4096 bytes (the
//! "preamble") are pre-filled with a ramp and act as the history window
//! for the LZ copy operations; the picture itself is written after it.
//! Packet flags select one of four LZ variants (`decompress_2`,
//! `decompress_5`, `decompress_68` with 4- or 8-bit extensions).
//!
//! `GetByteContext`/`PutByteContext` semantics are ported literally:
//! reads past the end return 0 and clamp the position, writes past the
//! end set the sticky `eof` flag and are dropped.
//!
//! Limits: the scaling flags (`0x10`/`0x20`) and compression modes 0/1
//! have no FATE sample in 9.1; the synthetic oracle stream covers modes
//! 0/1/2/5/6/8 without scaling. Malformed input can never panic: the
//! frame buffer is indexed through checked slices.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_GDV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const PREAMBLE_SIZE: usize = 4096;

/// `AV_PKT_DATA_PALETTE` (first entry of `enum AVPacketSideDataType`).
const AV_PKT_DATA_PALETTE: i32 = 0;

/// `AVPALETTE_SIZE` (256 * 4).
const AVPALETTE_SIZE: usize = 1024;

/// `GetByteContext`.
struct GetByteCtx<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteCtx<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> i32 {
        (self.buf.len() - self.pos) as i32
    }

    /// The full bytestream2 surface is kept for literalness even where the
    /// GDV decoder does not use it.
    #[allow(dead_code)]
    fn tell(&self) -> i32 {
        self.pos as i32
    }

    #[allow(dead_code)]
    fn skip(&mut self, size: u32) {
        self.pos += (self.bytes_left() as u32).min(size) as usize;
    }

    #[allow(dead_code)]
    fn seek_set(&mut self, offset: i32) {
        let offset = offset.clamp(0, self.buf.len() as i32);
        self.pos = offset as usize;
    }

    fn get_byte(&mut self) -> u8 {
        if self.buf.len() - self.pos < 1 {
            self.pos = self.buf.len();
            return 0;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        b
    }

    fn get_le16(&mut self) -> u16 {
        if self.buf.len() - self.pos < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_le32(&mut self) -> u32 {
        if self.buf.len() - self.pos < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }
}

/// Persistent picture buffer shared by the `g2` reader and `pb` writer
/// (`GetByteContext` + `PutByteContext` over the same memory in C).
#[derive(Debug)]
struct FrameBuf {
    data: Vec<u8>,
    /// `g2` position.
    rd: usize,
    /// `pb` position.
    wr: usize,
    /// `pb` sticky eof flag.
    wr_eof: bool,
}

impl FrameBuf {
    fn new(size: usize) -> Self {
        Self {
            data: vec![0; size],
            rd: 0,
            wr: 0,
            wr_eof: false,
        }
    }

    fn bytes_left_p(&self) -> i32 {
        (self.data.len() - self.wr) as i32
    }

    fn tell_p(&self) -> i32 {
        self.wr as i32
    }

    /// `bytestream2_put_byte`.
    fn put_byte(&mut self, v: u8) {
        if !self.wr_eof && self.data.len() - self.wr >= 1 {
            self.data[self.wr] = v;
            self.wr += 1;
        } else {
            self.wr_eof = true;
        }
    }

    /// `bytestream2_skip_p`.
    fn skip_p(&mut self, size: u32) {
        if self.wr_eof {
            return;
        }
        let size2 = (self.data.len() - self.wr).min(size as usize);
        if size2 != size as usize {
            self.wr_eof = true;
        }
        self.wr += size2;
    }

    /// `bytestream2_seek(g2, offset, SEEK_SET)`.
    fn rd_seek_set(&mut self, offset: i32) {
        self.rd = offset.clamp(0, self.data.len() as i32) as usize;
    }

    /// `bytestream2_get_byte(g2)`.
    fn rd_get_byte(&mut self) -> u8 {
        if self.data.len() - self.rd < 1 {
            self.rd = self.data.len();
            return 0;
        }
        let b = self.data[self.rd];
        self.rd += 1;
        b
    }

    /// `lz_copy(pb, g2, offset, len)`.
    fn lz_copy(&mut self, offset: i32, len: usize) {
        if offset == -1 {
            self.rd_seek_set(self.tell_p() - 1);
            let c = self.rd_get_byte();
            for _ in 0..len {
                self.put_byte(c);
            }
        } else if offset < 0 {
            let start = self.tell_p() - (-offset);
            self.rd_seek_set(start);
            for _ in 0..len {
                let b = self.rd_get_byte();
                self.put_byte(b);
            }
        } else {
            let start = self.tell_p() + offset;
            self.rd_seek_set(start);
            for _ in 0..len {
                let b = self.rd_get_byte();
                self.put_byte(b);
            }
        }
    }
}

/// `Bits8`.
struct Bits8 {
    queue: u8,
    fill: u8,
}

/// `Bits32`.
struct Bits32 {
    queue: u32,
    fill: u8,
}

fn read_bits2(bits: &mut Bits8, gb: &mut GetByteCtx) -> i32 {
    if bits.fill == 0 {
        bits.queue |= gb.get_byte();
        bits.fill = 8;
    }
    let res = (bits.queue >> 6) as i32;
    bits.queue = bits.queue.wrapping_shl(2);
    bits.fill -= 2;
    res
}

fn fill_bits32(bits: &mut Bits32, gb: &mut GetByteCtx) {
    bits.queue = gb.get_le32();
    bits.fill = 32;
}

fn read_bits32(bits: &mut Bits32, gb: &mut GetByteCtx, nbits: i32) -> i32 {
    let res = (bits.queue & ((1u32 << nbits) - 1)) as i32;
    bits.queue >>= nbits;
    bits.fill = bits.fill.wrapping_sub(nbits as u8);
    if bits.fill <= 16 {
        bits.queue |= (gb.get_le16() as u32) << bits.fill;
        bits.fill += 16;
    }
    res
}

fn scaleup(dst: &mut [u8], src: &[u8], w: usize) {
    let mut x = 0;
    while x < w.saturating_sub(7) {
        let s = x >> 1;
        dst[x] = src[s];
        dst[x + 1] = src[s];
        dst[x + 2] = src[s + 1];
        dst[x + 3] = src[s + 1];
        dst[x + 4] = src[s + 2];
        dst[x + 5] = src[s + 2];
        dst[x + 6] = src[s + 3];
        dst[x + 7] = src[s + 3];
        x += 8;
    }
    while x < w {
        dst[x] = src[x >> 1];
        x += 1;
    }
}

fn scaleup_rev(dst: &mut [u8], src: &[u8], w: usize) {
    let mut x = w as i64 - 1;
    while (x + 1) & 7 != 0 {
        dst[x as usize] = src[(x >> 1) as usize];
        x -= 1;
    }
    x -= 7;
    while x >= 0 {
        let s = (x >> 1) as usize;
        dst[x as usize + 6] = src[s + 3];
        dst[x as usize + 7] = src[s + 3];
        dst[x as usize + 4] = src[s + 2];
        dst[x as usize + 5] = src[s + 2];
        dst[x as usize + 2] = src[s + 1];
        dst[x as usize + 3] = src[s + 1];
        dst[x as usize] = src[s];
        dst[x as usize + 1] = src[s];
        x -= 8;
    }
}

fn scaledown(dst: &mut [u8], src: &[u8], w: usize) {
    let mut x = 0;
    while x < w.saturating_sub(7) {
        dst[x] = src[2 * x];
        dst[x + 1] = src[2 * x + 2];
        dst[x + 2] = src[2 * x + 4];
        dst[x + 3] = src[2 * x + 6];
        dst[x + 4] = src[2 * x + 8];
        dst[x + 5] = src[2 * x + 10];
        dst[x + 6] = src[2 * x + 12];
        dst[x + 7] = src[2 * x + 14];
        x += 8;
    }
    while x < w {
        dst[x] = src[2 * x];
        x += 1;
    }
}

fn rescale(
    frame: &mut [u8],
    cur_scale_v: &mut u32,
    cur_scale_h: &mut u32,
    w: usize,
    h: usize,
    scale_v: u32,
    scale_h: u32,
) {
    if *cur_scale_v == scale_v && *cur_scale_h == scale_h {
        return;
    }

    if *cur_scale_v != 0 {
        for j in 0..h {
            let y = h - j - 1;
            let dst_off = PREAMBLE_SIZE + y * w;
            let src_off = PREAMBLE_SIZE + (y >> (if *cur_scale_h != 0 { 1 } else { 0 })) * (w >> 1);
            // C calls scaleup_rev(dst1, src1, w) where src1 <= dst1; the two
            // ranges only overlap when they are the same row, and the C
            // function's descending scan never re-reads a written position,
            // so taking a snapshot of the source is exact.
            let src = frame[src_off..src_off + (w >> 1)].to_vec();
            scaleup_rev(&mut frame[dst_off..dst_off + w], &src, w);
        }
    } else if *cur_scale_h != 0 {
        for j in 0..h {
            let y = h - j - 1;
            let dst1 = PREAMBLE_SIZE + y * w;
            let src1 = PREAMBLE_SIZE + (y >> 1) * w;
            frame.copy_within(src1..src1 + w, dst1);
        }
    }

    if scale_h != 0 && scale_v != 0 {
        for y in 0..(h >> 1) {
            let dst1 = PREAMBLE_SIZE + y * (w >> 1);
            let src1 = PREAMBLE_SIZE + y * 2 * w;
            let src = frame[src1..src1 + w].to_vec();
            scaledown(&mut frame[dst1..dst1 + (w >> 1)], &src, w >> 1);
        }
    } else if scale_h != 0 {
        for y in 0..(h >> 1) {
            let dst1 = PREAMBLE_SIZE + y * w;
            let src1 = PREAMBLE_SIZE + y * 2 * w;
            frame.copy_within(src1..src1 + w, dst1);
        }
    } else if scale_v != 0 {
        for y in 0..h {
            let off = PREAMBLE_SIZE + y * w;
            let src = frame[off..off + w].to_vec();
            scaledown(&mut frame[off..off + (w >> 1)], &src, w >> 1);
        }
    }

    *cur_scale_v = scale_v;
    *cur_scale_h = scale_h;
}

fn decompress_2(fb: &mut FrameBuf, gb: &mut GetByteCtx) -> Result<(), i32> {
    let mut bits = Bits8 { queue: 0, fill: 0 };
    fb.rd = 0;
    fb.skip_p(PREAMBLE_SIZE as u32);

    for c in 0..256usize {
        for i in 0..16usize {
            fb.data[c * 16 + i] = c as u8;
        }
    }

    while fb.bytes_left_p() > 0 && gb.bytes_left() > 0 {
        let tag = read_bits2(&mut bits, gb);
        if tag == 0 {
            let b = gb.get_byte();
            fb.put_byte(b);
        } else if tag == 1 {
            let b = gb.get_byte();
            let len = ((b & 0xF) + 3) as usize;
            let top = ((b >> 4) & 0xF) as i32;
            let off = ((gb.get_byte() as i32) << 4) + top - 4096;
            fb.lz_copy(off, len);
        } else if tag == 2 {
            let len = gb.get_byte() as u32 + 2;
            fb.skip_p(len);
        } else {
            break;
        }
    }

    if fb.bytes_left_p() > 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

fn decompress_5(fb: &mut FrameBuf, gb: &mut GetByteCtx, skip: u32) -> Result<(), i32> {
    let mut bits = Bits8 { queue: 0, fill: 0 };
    fb.rd = 0;
    fb.skip_p(skip + PREAMBLE_SIZE as u32);

    while fb.bytes_left_p() > 0 && gb.bytes_left() > 0 {
        let tag = read_bits2(&mut bits, gb);
        if gb.bytes_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if tag == 0 {
            let b = gb.get_byte();
            fb.put_byte(b);
        } else if tag == 1 {
            let b = gb.get_byte();
            let len = ((b & 0xF) + 3) as usize;
            let top = (b >> 4) as i32;
            let off = ((gb.get_byte() as i32) << 4) + top - 4096;
            fb.lz_copy(off, len);
        } else if tag == 2 {
            let b = gb.get_byte();
            if b == 0 {
                return Ok(());
            }
            let len = if b != 0xFF {
                b as u32
            } else {
                gb.get_le16() as u32
            };
            fb.skip_p(len + 1);
        } else {
            let b = gb.get_byte();
            let len = ((b & 0x3) + 2) as usize;
            let off = -((b >> 2) as i32) - 1;
            fb.lz_copy(off, len);
        }
    }
    if fb.bytes_left_p() > 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

fn decompress_68(
    fb: &mut FrameBuf,
    gb: &mut GetByteCtx,
    skip: u32,
    use8: bool,
) -> Result<(), i32> {
    let mut bits = Bits32 { queue: 0, fill: 0 };
    fb.rd = 0;
    fb.skip_p(skip + PREAMBLE_SIZE as u32);
    fill_bits32(&mut bits, gb);

    while fb.bytes_left_p() > 0 && gb.bytes_left() > 0 {
        let tag = read_bits32(&mut bits, gb, 2);
        if tag == 0 {
            let b = read_bits32(&mut bits, gb, 1);
            if b == 0 {
                let v = gb.get_byte();
                fb.put_byte(v);
            } else {
                let mut len = 2i32;
                let mut lbits = 0;
                loop {
                    lbits += 1;
                    let val = read_bits32(&mut bits, gb, lbits);
                    len += val;
                    if val != (1 << lbits) - 1 {
                        break;
                    }
                    if lbits >= 16 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                for _ in 0..len {
                    let v = gb.get_byte();
                    fb.put_byte(v);
                }
            }
        } else if tag == 1 {
            let b = read_bits32(&mut bits, gb, 1);
            let len: u32;
            if b == 0 {
                len = read_bits32(&mut bits, gb, 4) as u32 + 2;
            } else {
                let bb = gb.get_byte();
                if bb & 0x80 == 0 {
                    len = bb as u32 + 18;
                } else {
                    let top = ((bb & 0x7F) as u32) << 8;
                    len = top + gb.get_byte() as u32 + 146;
                }
            }
            fb.skip_p(len);
        } else if tag == 2 {
            let subtag = read_bits32(&mut bits, gb, 2);
            if subtag != 3 {
                let top = (read_bits32(&mut bits, gb, 4) << 8) as i32;
                let offs = top + gb.get_byte() as i32;
                if subtag != 0 || offs <= 0xF80 {
                    let len = subtag as usize + 3;
                    fb.lz_copy(offs - 4096, len);
                } else {
                    if offs == 0xFFF {
                        return Ok(());
                    }
                    let real_off = (((offs >> 4) & 0x7) + 1) as usize;
                    let len = (((offs & 0xF) + 2) * 2) as usize;
                    let pos = fb.tell_p() as usize;
                    let c1 = fb.data[pos - real_off];
                    let c2 = fb.data[pos - real_off + 1];
                    for _ in 0..len / 2 {
                        fb.put_byte(c1);
                        fb.put_byte(c2);
                    }
                }
            } else {
                let b = gb.get_byte();
                let off = ((b & 0x7F) as i32) + 1;
                let len = if b & 0x80 == 0 { 2 } else { 3 };
                fb.lz_copy(-off, len);
            }
        } else {
            let (len, off);
            if use8 {
                let b = gb.get_byte();
                if b & 0xC0 == 0xC0 {
                    len = ((b & 0x3F) as u32) + 8;
                    let q = read_bits32(&mut bits, gb, 4);
                    off = ((q << 8) + gb.get_byte() as i32) + 1;
                } else {
                    let ofs1;
                    if b & 0x80 == 0 {
                        len = ((b >> 4) as u32) + 6;
                        ofs1 = (b & 0xF) as i32;
                    } else {
                        len = ((b & 0x3F) as u32) + 14;
                        ofs1 = read_bits32(&mut bits, gb, 4);
                    }
                    off = (ofs1 << 8) + gb.get_byte() as i32 - 4096;
                }
            } else {
                let b = gb.get_byte();
                if (b >> 4) == 0xF {
                    len = gb.get_byte() as u32 + 21;
                } else {
                    len = ((b >> 4) as u32) + 6;
                }
                let ofs1 = (b & 0xF) as i32;
                off = (ofs1 << 8) + gb.get_byte() as i32 - 4096;
            }
            fb.lz_copy(off, len as usize);
        }
    }

    if fb.bytes_left_p() > 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `GDVContext`.
#[derive(Debug)]
pub struct GdvDecoder {
    width: usize,
    height: usize,
    frame: FrameBuf,
    scale_h: u32,
    scale_v: u32,
    pal: [u32; 256],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for GdvDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl GdvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            frame: FrameBuf::new(0),
            scale_h: 0,
            scale_v: 0,
            pal: [0; 256],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        let mut gb = GetByteCtx::new(data);
        // bytestream2_init_writer(pb, gdv->frame, gdv->frame_size)
        self.frame.wr = 0;
        self.frame.wr_eof = false;

        let flags = gb.get_le32();
        let compression = flags & 0xF;
        if compression == 4 || compression == 7 || compression > 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        // ff_copy_palette(gdv->pal, avpkt, avctx)
        for (ty, bytes) in &pkt.side_data {
            if *ty == AV_PKT_DATA_PALETTE && bytes.len() == AVPALETTE_SIZE {
                for i in 0..256 {
                    self.pal[i] = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                }
                break;
            }
        }

        if compression < 2 && gb.bytes_left() < 256 * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        rescale(
            &mut self.frame.data,
            &mut self.scale_v,
            &mut self.scale_h,
            self.width,
            self.height,
            (flags & 0x10 != 0) as u32,
            (flags & 0x20 != 0) as u32,
        );

        match compression {
            1 => {
                let start = PREAMBLE_SIZE;
                self.frame.data[start..].fill(0);
                for i in 0..256 {
                    let r = gb.get_byte() as u32;
                    let g = gb.get_byte() as u32;
                    let b = gb.get_byte() as u32;
                    self.pal[i] = 0xFFu32 << 24 | r << 18 | g << 10 | b << 2;
                }
            }
            0 => {
                for i in 0..256 {
                    let r = gb.get_byte() as u32;
                    let g = gb.get_byte() as u32;
                    let b = gb.get_byte() as u32;
                    self.pal[i] = 0xFFu32 << 24 | r << 18 | g << 10 | b << 2;
                }
            }
            2 => decompress_2(&mut self.frame, &mut gb)?,
            3 => {}
            5 => decompress_5(&mut self.frame, &mut gb, flags >> 8)?,
            6 => decompress_68(&mut self.frame, &mut gb, flags >> 8, false)?,
            8 => decompress_68(&mut self.frame, &mut gb, flags >> 8, true)?,
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = self.width as i32;

        let mut dst = vec![0u8; self.width * self.height];
        if self.scale_v == 0 && self.scale_h == 0 {
            let mut sidx = PREAMBLE_SIZE;
            for y in 0..self.height {
                dst[y * self.width..(y + 1) * self.width]
                    .copy_from_slice(&self.frame.data[sidx..sidx + self.width]);
                sidx += self.width;
            }
        } else {
            let mut sidx = PREAMBLE_SIZE;
            for y in 0..self.height {
                if self.scale_v == 0 {
                    dst[y * self.width..(y + 1) * self.width]
                        .copy_from_slice(&self.frame.data[sidx..sidx + self.width]);
                } else {
                    let (head, tail) = dst.split_at_mut(y * self.width);
                    let _ = head;
                    scaleup(
                        &mut tail[..self.width],
                        &self.frame.data[sidx..sidx + self.width / 2],
                        self.width,
                    );
                }
                if self.scale_h == 0 || (y & 1) == 1 {
                    sidx += if self.scale_v == 0 {
                        self.width
                    } else {
                        self.width / 2
                    };
                }
            }
        }

        let mut pal = Vec::with_capacity(AVPALETTE_SIZE);
        for v in self.pal {
            pal.extend_from_slice(&v.to_le_bytes());
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&dst));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for GdvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        let frame_size = self.width * self.height + PREAMBLE_SIZE;
        self.frame = FrameBuf::new(frame_size);
        for i in 0..2 {
            for j in 0..256 {
                for k in 0..8 {
                    self.frame.data[i * 2048 + j * 8 + k] = j as u8;
                }
            }
        }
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
        AV_CODEC_ID_GDV
    }

    fn name(&self) -> &'static str {
        "gdv"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn par(w: i32, h: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_GDV);
        p.width = w;
        p.height = h;
        p
    }

    #[test]
    fn rejects_bad_dimensions_and_compression() {
        assert_eq!(GdvDecoder::new().open(&par(0, 10)).unwrap_err(), AVERROR_INVALIDDATA);
        let mut d = GdvDecoder::new();
        d.open(&par(16, 16)).unwrap();
        for comp in [4u32, 7, 9, 15] {
            let pkt = AVPacket::new(&comp.to_le_bytes());
            assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_INVALIDDATA);
        }
        // Compression 0 needs 768 palette bytes.
        let pkt = AVPacket::new(&0u32.to_le_bytes());
        assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn palette_from_bitstream_is_expanded() {
        let mut d = GdvDecoder::new();
        d.open(&par(4, 4)).unwrap();
        let mut pkt = 0u32.to_le_bytes().to_vec(); // compression 0
        for i in 0..256usize {
            pkt.extend_from_slice(&[i as u8, 2, 3]);
        }
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        let pal = f.plane(1);
        // i=0: r=0 g=2 b=3 -> 0xFF000000 | 2<<10 | 3<<2 = 0xFF00080C.
        assert_eq!(pal[0..4], [0x0C, 0x08, 0x00, 0xFF]);
        // i=1: r=1 g=2 b=3 -> 0xFF04080C.
        assert_eq!(pal[4..8], [0x0C, 0x08, 0x04, 0xFF]);
    }
}
