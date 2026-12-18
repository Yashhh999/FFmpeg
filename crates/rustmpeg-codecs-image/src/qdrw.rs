//! QuickDraw (PICT) decoder — port of `libavcodec/qdrw.c`.
//!
//! Handles the PICT v2 opcodes used by the FATE sample and the palette /
//! direct-bits / PackBits pixel layouts upstream supports (PAL8, RGB555,
//! RGB24, ARGB).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QDRAW;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;

const CLIP: u16 = 0x0001;
const PACKBITSRECT: u16 = 0x0098;
const PACKBITSRGN: u16 = 0x0099;
const DIRECTBITSRECT: u16 = 0x009A;
const DIRECTBITSRGN: u16 = 0x009B;
const LONGCOMMENT: u16 = 0x00A1;

/// `GetByteContext` subset (reads past the end yield 0, skips clamp).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn get_byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    fn get_be16(&mut self) -> u16 {
        u16::from_be_bytes([self.get_byte(), self.get_byte()])
    }

    fn get_be32(&mut self) -> u32 {
        u32::from_be_bytes([
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
        ])
    }

    fn skip(&mut self, n: usize) {
        self.pos += n.min(self.bytes_left());
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn buffer(&self) -> &'a [u8] {
        &self.data[self.pos.min(self.data.len())..]
    }
}

fn check_header(buf: &[u8]) -> u32 {
    if buf.len() < 40 {
        return 0;
    }
    let w = u16::from_be_bytes([buf[6], buf[7]]);
    let h = u16::from_be_bytes([buf[8], buf[9]]);
    let v0 = u16::from_be_bytes([buf[10], buf[11]]);
    let v1 = u16::from_be_bytes([buf[12], buf[13]]);

    if w == 0 || h == 0 {
        return 0;
    }
    if v0 == 0x1101 {
        return 1;
    }
    if v0 == 0x0011 && v1 == 0x02FF {
        return 2;
    }
    0
}

fn alloc_zeroed(n: usize) -> Result<Vec<u8>, i32> {
    let mut v = Vec::new();
    if v.try_reserve_exact(n).is_err() {
        return Err(-12); // AVERROR(ENOMEM)
    }
    v.resize(n, 0);
    Ok(v)
}

/// QuickDraw decoder.
#[derive(Debug)]
pub struct QdrwDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for QdrwDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl QdrwDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn parse_palette(
        pal: &mut [u8; AVPALETTE_SIZE],
        gbc: &mut ByteReader<'_>,
        colors: i32,
        pixmap: bool,
        pix_fmt: i32,
    ) -> Result<(), i32> {
        for i in 0..=colors {
            let idx = gbc.get_be16() as usize;
            if idx > 255 && !pixmap {
                gbc.skip(6);
                continue;
            }
            if pix_fmt != AV_PIX_FMT_PAL8 {
                return Err(AVERROR_INVALIDDATA);
            }
            let r = gbc.get_byte();
            gbc.skip(1);
            let g = gbc.get_byte();
            gbc.skip(1);
            let b = gbc.get_byte();
            gbc.skip(1);
            let slot = if pixmap { i as usize } else { idx };
            pal[slot * 4] = b;
            pal[slot * 4 + 1] = g;
            pal[slot * 4 + 2] = r;
            pal[slot * 4 + 3] = 0xFF;
        }
        Ok(())
    }

    fn decode_rle_bpp2(
        width: usize,
        height: usize,
        outdata: &mut [u8],
        ls: usize,
        gbc: &mut ByteReader<'_>,
    ) -> Result<(), i32> {
        let offset = width;
        for i in 0..height {
            let out = &mut outdata[i * ls..i * ls + ls];
            let mut pos = 0usize;
            // size of packed line
            let size = if offset / 4 > 200 {
                gbc.get_be16() as i32
            } else {
                gbc.get_byte() as i32
            };
            let mut left = size;
            if (gbc.bytes_left() as i64) < size as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            while left > 0 {
                let code = gbc.get_byte() as i32;
                if code & 0x80 != 0 {
                    // run
                    let pix = gbc.get_byte();
                    for _ in 0..(257 - code) {
                        if pos < offset {
                            out[pos] = (pix & 0xC0) >> 6;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = (pix & 0x30) >> 4;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = (pix & 0x0C) >> 2;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = pix & 0x03;
                            pos += 1;
                        }
                    }
                    left -= 2;
                } else {
                    // copy
                    for _ in 0..(code + 1) {
                        let pix = gbc.get_byte();
                        if pos < offset {
                            out[pos] = (pix & 0xC0) >> 6;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = (pix & 0x30) >> 4;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = (pix & 0x0C) >> 2;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = pix & 0x03;
                            pos += 1;
                        }
                    }
                    left -= 1 + (code + 1);
                }
            }
        }
        Ok(())
    }

    fn decode_rle_bpp4(
        width: usize,
        height: usize,
        outdata: &mut [u8],
        ls: usize,
        gbc: &mut ByteReader<'_>,
    ) -> Result<(), i32> {
        let offset = width;
        for i in 0..height {
            let out = &mut outdata[i * ls..i * ls + ls];
            let mut pos = 0usize;
            let size = gbc.get_be16() as i32;
            let mut left = size;
            if (gbc.bytes_left() as i64) < size as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            while left > 0 {
                let code = gbc.get_byte() as i32;
                if code & 0x80 != 0 {
                    let pix = gbc.get_byte();
                    for _ in 0..(257 - code) {
                        if pos < offset {
                            out[pos] = (pix & 0xF0) >> 4;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = pix & 0xF;
                            pos += 1;
                        }
                    }
                    left -= 2;
                } else {
                    for _ in 0..(code + 1) {
                        let pix = gbc.get_byte();
                        if pos < offset {
                            out[pos] = (pix & 0xF0) >> 4;
                            pos += 1;
                        }
                        if pos < offset {
                            out[pos] = pix & 0xF;
                            pos += 1;
                        }
                    }
                    left -= 1 + (code + 1);
                }
            }
        }
        Ok(())
    }

    fn decode_rle16(
        width: usize,
        height: usize,
        outdata: &mut [u8],
        ls: usize,
        gbc: &mut ByteReader<'_>,
    ) -> Result<(), i32> {
        let offset = width;
        for i in 0..height {
            let out = &mut outdata[i * ls..i * ls + ls];
            let mut pos = 0usize;
            let size = gbc.get_be16() as i32;
            let mut left = size;
            if (gbc.bytes_left() as i64) < size as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            while left > 0 {
                let code = gbc.get_byte() as i32;
                if code & 0x80 != 0 {
                    let pix = gbc.get_be16();
                    for _ in 0..(257 - code) {
                        if pos < offset {
                            let at = pos * 2;
                            out[at..at + 2].copy_from_slice(&pix.to_ne_bytes());
                            pos += 1;
                        }
                    }
                    left -= 3;
                } else {
                    for _ in 0..(code + 1) {
                        if pos < offset {
                            let pix = gbc.get_be16();
                            let at = pos * 2;
                            out[at..at + 2].copy_from_slice(&pix.to_ne_bytes());
                            pos += 1;
                        } else {
                            gbc.skip(2);
                        }
                    }
                    left -= 1 + (code + 1) * 2;
                }
            }
        }
        Ok(())
    }

    fn decode_rle(
        width: usize,
        height: usize,
        outdata: &mut [u8],
        ls: usize,
        gbc: &mut ByteReader<'_>,
        step: usize,
    ) -> Result<(), i32> {
        let offset = width * step;
        for i in 0..height {
            let out = &mut outdata[i * ls..i * ls + ls];
            let mut pos = 0usize;
            let size = gbc.get_be16() as i32;
            let mut left = size;
            if (gbc.bytes_left() as i64) < size as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            while left > 0 {
                let code = gbc.get_byte() as i32;
                if code & 0x80 != 0 {
                    let pix = gbc.get_byte();
                    for _ in 0..(257 - code) {
                        if pos < offset {
                            out[pos] = pix;
                        }
                        pos += step;
                        if pos >= offset && step > 1 {
                            pos -= offset;
                            pos += 1;
                        }
                    }
                    left -= 2;
                } else {
                    for _ in 0..(code + 1) {
                        let pix = gbc.get_byte();
                        if pos < offset {
                            out[pos] = pix;
                        }
                        pos += step;
                        if pos >= offset && step > 1 {
                            pos -= offset;
                            pos += 1;
                        }
                    }
                    left -= 2 + code;
                }
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gbc = ByteReader::new(data);
        if gbc.bytes_left() >= 552 && check_header(&data[512..]) != 0 {
            gbc.skip(512);
        }

        let ver = check_header(gbc.buffer());

        // smallest PICT header
        if gbc.bytes_left() < 40 {
            return Err(AVERROR_INVALIDDATA);
        }

        gbc.skip(6);
        let mut h = gbc.get_be16() as i32;
        let mut w = gbc.get_be16() as i32;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if ver == 1 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        } else if ver != 2 {
            let _ = gbc.get_be32();
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }

        gbc.skip(4 + 26);

        let mut got_frame = false;
        let mut pix_fmt = -1i32;
        let mut plane: Vec<u8> = Vec::new();
        let mut pal = [0u8; AVPALETTE_SIZE];

        while gbc.bytes_left() >= 4 {
            let opcode = gbc.get_be16();

            match opcode {
                CLIP => {
                    gbc.skip(10);
                }
                PACKBITSRECT | PACKBITSRGN => {
                    let flags = gbc.get_be16() & 0xC000;
                    gbc.skip(28);
                    let bppcnt = gbc.get_be16();
                    let bpp = gbc.get_be16();

                    if bppcnt == 1 && bpp == 8 {
                        pix_fmt = AV_PIX_FMT_PAL8;
                    } else if bppcnt == 1 && (bpp == 4 || bpp == 2) {
                        pix_fmt = AV_PIX_FMT_PAL8;
                    } else if bppcnt == 3 && bpp == 5 {
                        pix_fmt = AV_PIX_FMT_RGB555;
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    // jump to palette
                    gbc.skip(18);
                    let colors = gbc.get_be16() as i32;

                    if !(0..=255).contains(&colors) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if (gbc.bytes_left() as i64) < (colors as i64 + 1) * 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    let ls = w as usize * if pix_fmt == AV_PIX_FMT_RGB555 { 2 } else { 1 };
                    plane = alloc_zeroed(ls * h as usize)?;

                    Self::parse_palette(&mut pal, &mut gbc, colors, flags & 0x8000 != 0, pix_fmt)?;

                    // jump to image data
                    gbc.skip(18);

                    if opcode == PACKBITSRGN {
                        gbc.skip(2 + 8); // size + rect
                    }

                    if pix_fmt == AV_PIX_FMT_RGB555 {
                        Self::decode_rle16(w as usize, h as usize, &mut plane, ls, &mut gbc)?;
                    } else if bpp == 2 {
                        Self::decode_rle_bpp2(w as usize, h as usize, &mut plane, ls, &mut gbc)?;
                    } else if bpp == 4 {
                        Self::decode_rle_bpp4(w as usize, h as usize, &mut plane, ls, &mut gbc)?;
                    } else {
                        Self::decode_rle(
                            w as usize,
                            h as usize,
                            &mut plane,
                            ls,
                            &mut gbc,
                            bppcnt as usize,
                        )?;
                    }
                    got_frame = true;
                }
                DIRECTBITSRECT | DIRECTBITSRGN => {
                    gbc.skip(4);
                    let rowbytes = gbc.get_be16() & 0x3FFF;
                    if rowbytes <= 250 {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    }

                    gbc.skip(4);
                    h = gbc.get_be16() as i32;
                    w = gbc.get_be16() as i32;
                    gbc.skip(2);
                    if w <= 0 || h <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    let mut pack_type = gbc.get_be16() as i32;

                    gbc.skip(16);
                    let bppcnt = gbc.get_be16();
                    let bpp = gbc.get_be16();

                    if bppcnt == 3 && bpp == 8 {
                        pix_fmt = AV_PIX_FMT_RGB24;
                    } else if (bppcnt == 3 && bpp == 5) || (bppcnt == 2 && bpp == 8) {
                        pix_fmt = AV_PIX_FMT_RGB555;
                    } else if bppcnt == 4 && bpp == 8 {
                        pix_fmt = AV_PIX_FMT_ARGB;
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    if pack_type == 0 {
                        pack_type = bppcnt as i32;
                    }
                    if pack_type != 3 && pack_type != 4 {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    }
                    if gbc.bytes_left() < 30 {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    let bytes_pp = match pix_fmt {
                        AV_PIX_FMT_RGB24 => 3,
                        AV_PIX_FMT_ARGB => 4,
                        _ => 2,
                    };
                    let ls = w as usize * bytes_pp;
                    plane = alloc_zeroed(ls * h as usize)?;

                    // jump to data
                    gbc.skip(30);

                    if opcode == DIRECTBITSRGN {
                        gbc.skip(2 + 8);
                    }

                    if pix_fmt == AV_PIX_FMT_RGB555 {
                        Self::decode_rle16(w as usize, h as usize, &mut plane, ls, &mut gbc)?;
                    } else {
                        Self::decode_rle(
                            w as usize,
                            h as usize,
                            &mut plane,
                            ls,
                            &mut gbc,
                            bppcnt as usize,
                        )?;
                    }
                    got_frame = true;
                }
                LONGCOMMENT => {
                    gbc.get_be16();
                    let n = gbc.get_be16() as usize;
                    gbc.skip(n);
                }
                _ => {}
            }

            if got_frame {
                // re-align to a word
                let rem = gbc.bytes_left() % 2;
                gbc.skip(rem);
                let _eop = gbc.get_be16();
                let _trail = gbc.bytes_left();
                break;
            }
        }

        if !got_frame {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w;
        frame.height = h;
        frame.linesize[0] = (w as usize
            * match pix_fmt {
                AV_PIX_FMT_RGB24 => 3,
                AV_PIX_FMT_ARGB => 4,
                AV_PIX_FMT_RGB555 => 2,
                _ => 1,
            }) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
            frame.linesize[1] = AVPALETTE_SIZE as i32;
        }
        frame.pict_type = rustmpeg_util::frame::picture_type::I;
        Ok(frame)
    }
}

impl Decoder for QdrwDecoder {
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
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_QDRAW
    }

    fn name(&self) -> &'static str {
        "qdraw"
    }
}
