//! innoHeim/Rsupport Screen Capture Codec (RSCC/ISCC) decoder — port of
//! `libavcodec/rscc.c`.
//!
//! Packets carry a tile table (optionally deflated) followed by pixel data for
//! those tiles (raw or deflated). Tiles are copied bottom-up into a persistent
//! reference frame; the decoder outputs a reference to it once enough of the
//! surface has been updated. Supported pixel formats: PAL8, RGB555LE, BGR24,
//! BGR0 (RSCC) and BGRA/BGR24 (ISCC, selected by extradata bit 1).

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RSCC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_BGRA, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555LE,
};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AV_PIX_FMT_BGR0` (packed BGR with an unused alpha byte) has no named
/// constant in `rustmpeg_util::pixfmt`.
const AV_PIX_FMT_BGR0: i32 = 121;

/// `AV_PKT_DATA_PALETTE`.
const AV_PKT_DATA_PALETTE: i32 = 0;

/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;

const TILE_SIZE: i32 = 8;

fn alloc_zeroed(n: usize) -> Result<Vec<u8>, i32> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| -12)?;
    v.resize(n, 0);
    Ok(v)
}

/// `MKTAG` on a little-endian host: first char in the low byte.
const fn tag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const TAG_ISCC: u32 = tag(b'I', b'S', b'C', b'C');
const TAG_RSCC: u32 = tag(b'R', b'S', b'C', b'C');

/// `GetByteContext` with upstream clamping semantics.
#[derive(Clone)]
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

    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_le24(&mut self) -> u32 {
        if self.bytes_left() < 3 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = (self.buf[self.pos] as u32)
            | ((self.buf[self.pos + 1] as u32) << 8)
            | ((self.buf[self.pos + 2] as u32) << 16);
        self.pos += 3;
        v
    }

    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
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

#[derive(Clone, Copy, Default, Debug)]
struct Tile {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

/// RSCC/ISCC decoder.
pub struct RsccDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    component_size: usize,
    pix_fmt: i32,
    inflated_size: usize,
    reference: Vec<u8>,
    palette: [u8; AVPALETTE_SIZE],
    valid_pixels: usize,
    discard_damaged_percentage: i32,
}

impl std::fmt::Debug for RsccDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RsccDecoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pix_fmt", &self.pix_fmt)
            .finish()
    }
}

impl Default for RsccDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            component_size: 0,
            pix_fmt: 0,
            inflated_size: 0,
            reference: Vec::new(),
            palette: [0; AVPALETTE_SIZE],
            valid_pixels: 0,
            discard_damaged_percentage: 0,
        }
    }
}

impl RsccDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVCodecContext.discard_damaged_percentage` (default 0).
    pub fn set_discard_damaged_percentage(&mut self, p: i32) {
        self.discard_damaged_percentage = p;
    }

    fn linesize(&self) -> usize {
        (self.width as usize).saturating_mul(self.component_size)
    }

    fn copy_side_data_palette(pkt: &AVPacket, dst: &mut [u8; AVPALETTE_SIZE]) {
        for (type_, data) in &pkt.side_data {
            if *type_ == AV_PKT_DATA_PALETTE {
                if data.len() == AVPALETTE_SIZE {
                    dst.copy_from_slice(data);
                }
                break;
            }
        }
    }

    fn decode_packet(&mut self, pkt: &AVPacket) -> Result<Option<AVFrame>, i32> {
        let data = pkt.data();
        let mut gbc = ByteStream::new(data);
        if gbc.bytes_left() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }

        let tiles_nb = gbc.get_le16() as usize;
        if tiles_nb == 0 {
            return Ok(None);
        }

        let tile_bytes = tiles_nb.checked_mul(8).ok_or(AVERROR_INVALIDDATA)?;
        let mut tiles: Vec<Tile> = Vec::new();
        if tiles.try_reserve_exact(tiles_nb).is_err() {
            return Err(-12);
        }
        tiles.resize(tiles_nb, Tile::default());

        let mut inflated_tiles: Option<Vec<u8>> = None;
        if tiles_nb > 5 {
            let packed_tiles_size = if tiles_nb < 32 {
                gbc.get_byte() as usize
            } else {
                gbc.get_le16() as usize
            };
            if packed_tiles_size as i64 != tiles_nb as i64 * i64::from(TILE_SIZE) {
                if gbc.bytes_left() < packed_tiles_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = gbc.pos;
                let comp = data.get(start..start + packed_tiles_size).unwrap_or(&[]);
                let raw = inflate_zlib(comp).map_err(|_| AVERROR_UNKNOWN)?;
                if raw.len() > tile_bytes {
                    return Err(AVERROR_UNKNOWN);
                }
                gbc.skip(packed_tiles_size);
                inflated_tiles = Some(raw);
            }
        }

        // Fill in array of tiles, tracking how many pixels are updated.
        // Without tile inflation the main reader consumes the table; with
        // inflation a separate reader walks the uncompressed bytes while the
        // main reader already skipped the compressed section.
        let mut tiles_inflated_reader;
        let tiles_reader: &mut ByteStream = match &inflated_tiles {
            Some(raw) => {
                tiles_inflated_reader = ByteStream::new(raw);
                &mut tiles_inflated_reader
            }
            None => &mut gbc,
        };
        let mut pixel_size: i64 = 0;
        for i in 0..tiles_nb {
            let t = Tile {
                x: tiles_reader.get_le16() as i32,
                w: tiles_reader.get_le16() as i32,
                y: tiles_reader.get_le16() as i32,
                h: tiles_reader.get_le16() as i32,
            };
            tiles[i] = t;
            let area = i64::from(t.w)
                .saturating_mul(i64::from(t.h))
                .saturating_mul(self.component_size as i64);
            if pixel_size.saturating_add(area) > i32::MAX as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            pixel_size += area;
            if t.w == 0 || t.h == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if t.x.saturating_add(t.w) > self.width || t.y.saturating_add(t.h) > self.height {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mut pixel_size = pixel_size as usize;

        // Main reader position is unchanged when tiles were raw; when they
        // were inflated the compressed section was skipped above.
        let mut pixels_stream = gbc.clone();

        let packed_size = if (pixel_size as i64) < 0x100 {
            pixels_stream.get_byte() as i32
        } else if (pixel_size as i64) < 0x1_0000 {
            pixels_stream.get_le16() as i32
        } else if (pixel_size as i64) < 0x100_0000 {
            pixels_stream.get_le24() as i32
        } else {
            pixels_stream.get_le32() as i32
        };
        if packed_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let packed_size = packed_size as usize;

        let pixels: Vec<u8>;
        if pixel_size == packed_size {
            if pixels_stream.bytes_left() < pixel_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = pixels_stream.pos;
            pixels = data
                .get(start..start + pixel_size)
                .ok_or(AVERROR_INVALIDDATA)?
                .to_vec();
        } else {
            if pixels_stream.bytes_left() < packed_size {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.inflated_size < pixel_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = pixels_stream.pos;
            let comp = data.get(start..start + packed_size).unwrap_or(&[]);
            let mut raw = inflate_zlib(comp).map_err(|_| AVERROR_UNKNOWN)?;
            if raw.len() > self.inflated_size {
                return Err(AVERROR_UNKNOWN);
            }
            if raw.len() < pixel_size {
                // C warns, zero-fills the tail and clamps pixel_size to the
                // actually decompressed length.
                let len = raw.len();
                raw.resize(pixel_size, 0);
                pixel_size = len;
            }
            pixels = raw;
        }

        if self.reference.len() != self.inflated_size {
            self.reference = alloc_zeroed(self.inflated_size)?;
        }
        let linesize = self.linesize();
        let comp = self.component_size;

        let mut raw = 0usize;
        for t in &tiles {
            let tw = t.w as usize;
            let th = t.h as usize;
            let tile_row = tw.saturating_mul(comp);
            for r in 0..th {
                let dst_row = self
                    .height
                    .wrapping_sub(1)
                    .wrapping_sub(t.y)
                    .wrapping_sub(r as i32);
                if dst_row < 0 {
                    continue;
                }
                let d = (dst_row as usize)
                    .saturating_mul(linesize)
                    .saturating_add((t.x as usize).saturating_mul(comp));
                let s = raw.saturating_add(r.saturating_mul(tile_row));
                let Some(src) = pixels.get(s..s + tile_row) else {
                    break;
                };
                if let Some(dst) = self.reference.get_mut(d..d + tile_row) {
                    dst.copy_from_slice(src);
                }
            }
            raw = raw.saturating_add(tile_row.saturating_mul(th));
        }

        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.reference));

        Self::copy_side_data_palette(pkt, &mut self.palette);
        if self.pix_fmt == AV_PIX_FMT_PAL8 {
            frame.linesize[1] = AVPALETTE_SIZE as i32;
            frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette));
        }

        let mut got_frame = false;
        if pixel_size == self.inflated_size {
            frame.pict_type = rustmpeg_util::frame::picture_type::I;
            frame.flags |= rustmpeg_util::frame_flag::KEY;
        } else {
            frame.pict_type = rustmpeg_util::frame::picture_type::P;
        }

        if self.valid_pixels < self.inflated_size {
            self.valid_pixels = self.valid_pixels.saturating_add(pixel_size);
        }
        if self.valid_pixels as i64
            >= self.inflated_size as i64 * (100 - self.discard_damaged_percentage as i64) / 100
        {
            got_frame = true;
        }
        Ok(if got_frame { Some(frame) } else { None })
    }
}

impl Decoder for RsccDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = par.width as i64;
        let h = par.height as i64;
        if (w + 128) * (h + 128) > i32::MAX as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;

        if par.codec_tag == TAG_ISCC {
            if !par.extradata.is_empty() && par.extradata.len() == 4 {
                if (par.extradata[0] >> 1) & 1 != 0 {
                    self.pix_fmt = AV_PIX_FMT_BGRA;
                    self.component_size = 4;
                } else {
                    self.pix_fmt = AV_PIX_FMT_BGR24;
                    self.component_size = 3;
                }
            } else {
                self.pix_fmt = AV_PIX_FMT_BGRA;
                self.component_size = 4;
            }
        } else if par.codec_tag == TAG_RSCC {
            self.component_size = (par.bits_per_coded_sample / 8).max(0) as usize;
            match par.bits_per_coded_sample {
                8 => self.pix_fmt = AV_PIX_FMT_PAL8,
                16 => self.pix_fmt = AV_PIX_FMT_RGB555LE,
                24 => self.pix_fmt = AV_PIX_FMT_BGR24,
                32 => self.pix_fmt = AV_PIX_FMT_BGR0,
                _ => return Err(AVERROR_INVALIDDATA),
            }
        } else {
            self.pix_fmt = AV_PIX_FMT_BGR0;
            self.component_size = 4;
        }

        let inflated = (w * h)
            .checked_mul(self.component_size as i64)
            .ok_or(AVERROR_INVALIDDATA)?;
        if inflated <= 0 || inflated > (1 << 30) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.inflated_size = inflated as usize;
        self.reference = alloc_zeroed(self.inflated_size)?;
        self.valid_pixels = 0;
        self.palette = [0; AVPALETTE_SIZE];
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
                if let Some(frame) = self.decode_packet(pkt)? {
                    self.queue.push_back(frame);
                }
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
        self.valid_pixels = 0;
        if let Ok(v) = alloc_zeroed(self.inflated_size) {
            self.reference = v;
        }
        self.palette = [0; AVPALETTE_SIZE];
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RSCC
    }

    fn name(&self) -> &'static str {
        "rscc"
    }
}
