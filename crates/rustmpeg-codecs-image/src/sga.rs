//! SGA codec — port of `libavcodec/sga.c` (Digital Pictures SGA Video
//! decoder).
//!
//! Packets carry a tiled, palettized frame. Depending on the packet type the
//! tile/palette/map sections are stored raw, nibble-packed, or LZSS-compressed
//! (with a 12/13-bit displacement split selected by the type byte), and some
//! types concatenate several LZSS segments behind 16-bit size fields.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SGA_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const PALDATA_FOLLOWS_TILEDATA: u32 = 4;
#[allow(dead_code)]
const HAVE_COMPRESSED_TILEMAP: u32 = 32;
const HAVE_TILEMAP: u32 = 128;

/// `GetByteContext` with upstream's clamping semantics.
struct ByteStream<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteStream<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// `bytestream2_seek(g, offset, SEEK_SET)`.
    fn seek_abs(&mut self, offset: i64) {
        self.pos = offset.clamp(0, self.buf.len() as i64) as usize;
    }

    fn skip(&mut self, size: usize) {
        self.pos = self.pos.saturating_add(size).min(self.buf.len());
    }

    fn get_byte(&mut self) -> u8 {
        match self.buf.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => {
                self.pos = self.buf.len();
                0
            }
        }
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

    fn get_buffer(&mut self, dst: &mut [u8], size: usize) -> usize {
        let n = self.bytes_left().min(size).min(dst.len());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        n
    }

    /// `init_get_bits8(&gb, g->buffer, size)`.
    fn bits(&self, size: usize) -> GetBitContext<'_> {
        let end = self.pos.saturating_add(size).min(self.buf.len());
        GetBitContext::init_get_bits(&self.buf[self.pos..end])
    }
}

/// `SGAVideoContext`.
#[derive(Debug)]
struct SgaContext {
    metadata_size: usize,
    tiledata_size: usize,
    tiledata_offset: i64,
    tilemapdata_size: usize,
    tilemapdata_offset: i64,
    paldata_size: usize,
    paldata_offset: i64,
    palmapdata_offset: i64,
    palmapdata_size: usize,
    flags: u32,
    nb_pal: usize,
    nb_tiles: usize,
    tiles_w: usize,
    tiles_h: usize,
    shift: u32,
    plus: u32,
    swap: bool,
    pal: [u32; 256],
    tileindex_data: Vec<u8>,
    palmapindex_data: Vec<u8>,
    uncompressed: Vec<u8>,
}

impl Default for SgaContext {
    fn default() -> Self {
        Self {
            metadata_size: 0,
            tiledata_size: 0,
            tiledata_offset: 0,
            tilemapdata_size: 0,
            tilemapdata_offset: 0,
            paldata_size: 0,
            paldata_offset: 0,
            palmapdata_offset: 0,
            palmapdata_size: 0,
            flags: 0,
            nb_pal: 0,
            nb_tiles: 0,
            tiles_w: 0,
            tiles_h: 0,
            shift: 0,
            plus: 0,
            swap: false,
            pal: [0; 256],
            tileindex_data: Vec::new(),
            palmapindex_data: Vec::new(),
            uncompressed: vec![0u8; 65536],
        }
    }
}

/// `decode_palette()`: 3 bit-planes of 16 entries for R, G and B.
fn decode_palette(gb: &mut ByteStream, pal: &mut [u32]) -> Result<(), i32> {
    if gb.bytes_left() < 18 {
        return Err(AVERROR_INVALIDDATA);
    }
    for p in pal.iter_mut().take(16) {
        *p = 0;
    }
    let mut gbit = gb.bits(18);

    for rgb_index in 0..3 {
        for index in 0..16 {
            let color = gbit.get_bits1() << rgb_index;
            pal[15 - index] |= color << (5 + 16);
        }
    }
    for rgb_index in 0..3 {
        for index in 0..16 {
            let color = gbit.get_bits1() << rgb_index;
            pal[15 - index] |= color << (5 + 8);
        }
    }
    for rgb_index in 0..3 {
        for index in 0..16 {
            let color = gbit.get_bits1() << rgb_index;
            pal[15 - index] |= color << 5;
        }
    }
    for p in pal.iter_mut().take(16) {
        *p = (0xFFu32 << 24) | *p | (*p >> 3);
    }
    gb.skip(18);
    Ok(())
}

impl SgaContext {
    /// `decode_index_palmap()`.
    fn decode_index_palmap(&self, data: &mut [u8], linesize: usize) {
        let mut tt = 0usize;
        for y in 0..self.tiles_h {
            for x in 0..self.tiles_w {
                let pal_idx = self.palmapindex_data[y * self.tiles_w + x].wrapping_mul(16);
                let mut dst = y * 8 * linesize + x * 8;
                for _yy in 0..8 {
                    for xx in 0..8 {
                        let v = self.tileindex_data.get(tt + xx).copied().unwrap_or(0);
                        if let Some(s) = data.get_mut(dst + xx) {
                            *s = pal_idx.wrapping_add(v);
                        }
                    }
                    tt += 8;
                    dst += linesize;
                }
            }
        }
    }

    /// `decode_index_tilemap()`.
    fn decode_index_tilemap(
        &mut self,
        gb: &ByteStream,
        data: &mut [u8],
        linesize: usize,
    ) -> Result<(), i32> {
        let mut gb2 = ByteStream {
            buf: gb.buf,
            pos: gb.pos,
        };
        gb2.seek_abs(self.tilemapdata_offset);
        if gb2.bytes_left() < self.tilemapdata_size {
            return Err(AVERROR_INVALIDDATA);
        }

        for y in 0..self.tiles_h {
            for x in 0..self.tiles_w {
                let mut tile = [0u8; 64];
                let tilemap = gb2.get_be16() as i32;
                let flip_x = (tilemap >> 11) & 1;
                let flip_y = (tilemap >> 12) & 1;
                // av_clip((tilemap & 511) - 1, 0, nb_tiles - 1); upstream's
                // clamp is undefined for nb_tiles == 0, guard it here.
                let tindex = (tilemap & 511) - 1;
                let nb_tiles = self.nb_tiles.max(1) as i32;
                let tindex = tindex.clamp(0, nb_tiles - 1) as usize;
                let tt = &self.tileindex_data[tindex * 64..tindex * 64 + 64];
                let pal_idx = (((tilemap >> 13) & 3) * 16) as u8;
                let mut dst = y * 8 * linesize + x * 8;

                if flip_x == 0 && flip_y == 0 {
                    tile.copy_from_slice(tt);
                } else if flip_x == 1 && flip_y == 1 {
                    for i in 0..8 {
                        for j in 0..8 {
                            tile[i * 8 + j] = tt[(7 - i) * 8 + 7 - j];
                        }
                    }
                } else if flip_x == 1 {
                    for i in 0..8 {
                        for j in 0..8 {
                            tile[i * 8 + j] = tt[i * 8 + 7 - j];
                        }
                    }
                } else {
                    for i in 0..8 {
                        for j in 0..8 {
                            tile[i * 8 + j] = tt[(7 - i) * 8 + j];
                        }
                    }
                }

                for yy in 0..8 {
                    for xx in 0..8 {
                        if let Some(s) = data.get_mut(dst + xx) {
                            *s = pal_idx.wrapping_add(tile[xx + yy * 8]);
                        }
                    }
                    dst += linesize;
                }
            }
        }
        Ok(())
    }

    /// `decode_index()`.
    fn decode_index(&self, data: &mut [u8], linesize: usize, width: usize, height: usize) {
        let src = &self.tileindex_data;
        let mut sp = 0usize;
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                for yy in 0..8 {
                    for xx in 0..8 {
                        let v = src.get(sp + xx).copied().unwrap_or(0);
                        if let Some(s) = data.get_mut(x + xx + (y + yy) * linesize) {
                            *s = v;
                        }
                    }
                    sp += 8;
                }
            }
        }
    }

    /// `lzss_decompress()`.
    fn lzss_decompress(
        gb: &mut ByteStream,
        dst: &mut [u8],
        dst_size: usize,
        shift: u32,
        plus: u32,
    ) -> Result<usize, i32> {
        let mut oi = 0usize;

        while gb.bytes_left() > 0 && oi < dst_size {
            let mut header = gb.get_be16();

            for _ in 0..16 {
                match header >> 15 {
                    0 => {
                        if oi + 2 < dst_size {
                            let a = gb.get_byte();
                            let b = gb.get_byte();
                            if oi < dst.len() {
                                dst[oi] = a;
                            }
                            oi += 1;
                            if oi < dst.len() {
                                dst[oi] = b;
                            }
                            oi += 1;
                        }
                    }
                    1 => {
                        let displace = gb.get_be16() as u32;
                        let mut count = displace >> shift;
                        let mut offset = displace & ((1u32 << shift) - 1);

                        if displace == 0 {
                            while gb.bytes_left() > 0 && oi < dst_size {
                                let b = gb.get_byte();
                                if oi < dst.len() {
                                    dst[oi] = b;
                                }
                                oi += 1;
                            }
                            return Ok(oi);
                        }

                        count += plus;

                        if offset == 0 {
                            offset = 1;
                        }
                        let count = count as usize;
                        let offset = offset as usize;
                        if oi < offset || oi + count * 2 > dst_size {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        for _ in 0..count * 2 {
                            let v = dst.get(oi - offset).copied().unwrap_or(0);
                            if oi < dst.len() {
                                dst[oi] = v;
                            }
                            oi += 1;
                        }
                    }
                    _ => unreachable!(),
                }
                header <<= 1;
            }
        }

        Err(AVERROR_INVALIDDATA)
    }

    /// `decode_palmapdata()`.
    fn decode_palmapdata(&mut self, gb: &ByteStream) -> Result<(), i32> {
        let bits = ((self.nb_pal + 1) / 2) as i32;
        let mut gb2 = ByteStream {
            buf: gb.buf,
            pos: gb.pos,
        };
        gb2.seek_abs(self.palmapdata_offset);
        if gb2.bytes_left() < self.palmapdata_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pm = gb2.bits(self.palmapdata_size);

        for y in 0..self.tiles_h {
            let base = y * self.tiles_w;
            for x in 0..self.tiles_w {
                let v = pm.get_bits(bits) as u8;
                if let Some(s) = self.palmapindex_data.get_mut(base + x) {
                    *s = v;
                }
            }
        }
        Ok(())
    }

    /// `decode_tiledata()` (nibble-packed tiles, then optional byte swap).
    fn decode_tiledata(&mut self, gb: &ByteStream) -> Result<(), i32> {
        let mut gb2 = ByteStream {
            buf: gb.buf,
            pos: gb.pos,
        };
        gb2.seek_abs(self.tiledata_offset);
        if gb2.bytes_left() < self.tiledata_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut tm = gb2.bits(self.tiledata_size);

        for n in 0..self.nb_tiles {
            let mut dst = n * 64;
            for _yy in 0..8 {
                for xx in 0..8 {
                    let v = tm.get_bits(4) as u8;
                    if let Some(s) = self.tileindex_data.get_mut(dst + xx) {
                        *s = v;
                    }
                }
                dst += 8;
            }
        }

        if self.swap {
            for i in 0..self.nb_tiles {
                let base = i * 64;
                let mut j = 8;
                while j < 64 {
                    for k in (0..8).step_by(2) {
                        self.tileindex_data.swap(base + j + k, base + j + k + 1);
                    }
                    j += 16;
                }
            }
        }
        Ok(())
    }
}

/// SGA decoder.
#[derive(Debug)]
pub struct SgaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    s: SgaContext,
}

impl Default for SgaDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            s: SgaContext::default(),
        }
    }
}

impl SgaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `sga_decode_frame()`.
    #[allow(unused_assignments)]
    fn decode_frame_inner(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        if pkt.len() <= 14 {
            return Err(AVERROR_INVALIDDATA);
        }

        let s = &mut self.s;
        s.flags = pkt[8] as u32;
        s.nb_pal = pkt[9] as usize;
        s.tiles_w = pkt[10] as usize;
        s.tiles_h = pkt[11] as usize;

        if s.nb_pal > 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        if s.tiles_w == 0 || s.tiles_h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let width = s.tiles_w * 8;
        let height = s.tiles_h * 8;
        self.width = width as i32;
        self.height = height as i32;

        // av_fast_padded_malloc: keep the old contents, grow geometrically.
        // New bytes are zeroed here (C leaves them uninitialized).
        fn fast_grow(buf: &mut Vec<u8>, min_size: usize) {
            let padded = min_size.saturating_add(64);
            if padded > buf.len() {
                let new_size = padded + padded / 16 + 32;
                buf.resize(new_size, 0);
            }
        }
        fast_grow(&mut s.tileindex_data, width * height);
        fast_grow(&mut s.palmapindex_data, s.tiles_w * s.tiles_h);

        let mut data = vec![0u8; width * height];
        let linesize = width;

        let mut gb = ByteStream::new(pkt);

        let ty = gb.get_byte();
        s.metadata_size = 12 + if s.flags & HAVE_TILEMAP != 0 { 2 } else { 0 };
        s.nb_tiles = if s.flags & HAVE_TILEMAP != 0 {
            u16::from_be_bytes([pkt[12], pkt[13]]) as usize
        } else {
            s.tiles_w * s.tiles_h
        };
        if s.nb_tiles > s.tiles_w * s.tiles_h {
            return Err(AVERROR_INVALIDDATA);
        }

        match ty {
            0xE7 | 0xCB | 0xCD => {
                s.swap = true;
                s.shift = 12;
                s.plus = 1;
            }
            0xC9 => {
                s.swap = true;
                s.shift = 13;
                s.plus = 1;
            }
            0xC8 => {
                s.swap = true;
                s.shift = 13;
                s.plus = 0;
            }
            0xC7 => {
                s.swap = false;
                s.shift = 13;
                s.plus = 1;
            }
            0xC6 => {
                s.swap = false;
                s.shift = 13;
                s.plus = 0;
            }
            _ => {}
        }

        let mut unc_data: Vec<u8> = Vec::new();

        if ty == 0xE7 {
            let mut offset = s.metadata_size;
            gb.seek_abs(s.metadata_size as i64);

            let mut sizes = [0u16; 3];
            for size in &mut sizes {
                *size = gb.get_be16();
            }

            for &size_field in &sizes {
                let mut size = size_field as usize;
                let raw = size >> 15;
                size &= (1 << 15) - 1;

                if raw != 0 {
                    if gb.bytes_left() < size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if 65536 - offset < size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let src = &gb.buf[gb.pos..gb.pos + size];
                    s.uncompressed[offset..offset + size].copy_from_slice(src);
                    gb.skip(size);
                } else {
                    if gb.bytes_left() < size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut gb2 = ByteStream::new(&gb.buf[gb.pos..gb.pos + size]);
                    let ret = SgaContext::lzss_decompress(
                        &mut gb2,
                        &mut s.uncompressed[offset..],
                        65536 - offset,
                        s.shift,
                        s.plus,
                    )?;
                    gb.skip(size);
                    size = ret;
                }

                offset += size;
            }

            let left = gb.bytes_left();
            if 65536 - offset < left {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut tmp = vec![0u8; left];
            gb.get_buffer(&mut tmp, left);
            s.uncompressed[offset..offset + left].copy_from_slice(&tmp);
            offset += left;
            unc_data = s.uncompressed[..offset].to_vec();
            gb = ByteStream::new(&unc_data);
        }

        let mut unc_len = 0usize;
        if matches!(ty, 0xCD | 0xCB | 0xC9 | 0xC8 | 0xC7 | 0xC6) {
            gb.seek_abs(s.metadata_size as i64);
            let ret = SgaContext::lzss_decompress(
                &mut gb,
                &mut s.uncompressed[s.metadata_size..],
                65536 - s.metadata_size,
                s.shift,
                s.plus,
            )?;
            unc_len = ret + s.metadata_size;
        }

        match ty {
            0xCD | 0xCB | 0xC9 | 0xC8 | 0xC7 | 0xC6 => {
                unc_data = s.uncompressed[..unc_len].to_vec();
                gb = ByteStream::new(&unc_data);
                // fall through to the shared body below
            }
            0xE7 | 0xC1 => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }

        s.tiledata_size = s.nb_tiles * 32;
        s.paldata_size = s.nb_pal * 18;
        s.tiledata_offset = if s.flags & PALDATA_FOLLOWS_TILEDATA != 0 {
            s.metadata_size as i64
        } else {
            (s.metadata_size + s.paldata_size) as i64
        };
        s.paldata_offset = if s.flags & PALDATA_FOLLOWS_TILEDATA != 0 {
            (s.metadata_size + s.tiledata_size) as i64
        } else {
            s.metadata_size as i64
        };
        s.palmapdata_offset = if s.flags & HAVE_TILEMAP != 0 {
            -1
        } else {
            s.paldata_offset + s.paldata_size as i64
        };
        s.palmapdata_size = if s.flags & HAVE_TILEMAP != 0 || s.nb_pal < 2 {
            0
        } else {
            (s.tiles_w * s.tiles_h * ((s.nb_pal + 1) / 2) + 7) / 8
        };
        s.tilemapdata_size = if s.flags & HAVE_TILEMAP != 0 {
            s.tiles_w * s.tiles_h * 2
        } else {
            0
        };
        s.tilemapdata_offset = if s.flags & HAVE_TILEMAP != 0 {
            s.paldata_offset + s.paldata_size as i64
        } else {
            -1
        };

        {
            let mut gb2 = ByteStream {
                buf: gb.buf,
                pos: gb.pos,
            };
            gb2.seek_abs(s.paldata_offset);
            for n in 0..s.nb_pal {
                decode_palette(&mut gb2, &mut s.pal[16 * n..16 * n + 16])?;
            }
        }

        if s.tiledata_size > 0 {
            s.decode_tiledata(&gb)?;
        }

        if s.palmapdata_size > 0 {
            s.decode_palmapdata(&gb)?;
        }

        if s.palmapdata_size > 0 && s.tiledata_size > 0 {
            s.decode_index_palmap(&mut data, linesize);
        } else if s.tilemapdata_size > 0 && s.tiledata_size > 0 {
            s.decode_index_tilemap(&gb, &mut data, linesize)?;
        } else if s.tiledata_size > 0 {
            s.decode_index(&mut data, linesize, width, height);
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&data));
        let mut pal = [0u8; 1024];
        for (i, v) in s.pal.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.linesize[1] = 1024;
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        frame.pict_type = 1;
        Ok(frame)
    }
}

impl Decoder for SgaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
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
        AV_CODEC_ID_SGA_VIDEO
    }

    fn name(&self) -> &'static str {
        "sga"
    }
}
