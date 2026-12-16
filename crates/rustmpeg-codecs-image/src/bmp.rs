//! BMP decoder — subset port of `libavcodec/bmp.c` (`bmp_decode_frame`).
//!
//! Scope: `BITMAPFILEHEADER` + `BITMAPINFOHEADER` family (`ihsize`
//! 40/56/64/108/124, plus OS/2 v1 12), `BI_RGB` (uncompressed) only,
//! depths 24/32/8-bit paletted (1/4-bit paletted unpacking included,
//! mirroring the upstream switch), bottom-up (`height > 0`) and
//! top-down (`height < 0`) row order. `BMP_BITFIELDS` / `BMP_RLE4` /
//! `BMP_RLE8` and other bit depths are rejected with
//! `AVERROR_INVALIDDATA` (upstream supports them; out of this subset).
//!
//! Output pix_fmt mapping mirrors upstream exactly (verified against
//! system ffmpeg 9.1 `ffprobe`: BMP24 reports `bgr24`, not `rgb24`):
//! 24-bit -> `BGR24`, 32-bit `BI_RGB` -> `BGRA` (downgraded to `BGR0`
//! when every alpha byte is zero, as upstream does), 8/4/1-bit with a
//! palette -> `PAL8` (palette in plane 1 as LE32 `0xFFRRGGBB` words,
//! i.e. `[B,G,R,0xFF]` bytes, exactly as upstream writes them),
//! 8-bit without palette -> `GRAY8`.
//!
//! Linesizes are tight (`av_image_get_linesize` with align 1), like
//! `png.rs`: `width * bytes_per_pixel` with no trailing padding, even
//! though BMP file rows are padded to a multiple of 4 bytes. The file
//! row padding is skipped on copy; the upstream "missing line
//! alignment" fallback (unpadded row size) is replicated too.
//!
//! Encoder: literal port of `libavcodec/bmpenc.c` (release/9.1). It writes
//! `BITMAPFILEHEADER` + `BITMAPINFOHEADER` + optional palette, bottom-up
//! rows with 4-byte stride padding. Accepted `CODEC_PIXFMTS` are exactly
//! upstream's: `bgra bgr24 rgb565le rgb555le rgb444le rgb8 bgr8 rgb4_byte
//! bgr4_byte gray8 pal8 monoblack`. 9.1 has no BMP RLE encoder and no `dpi`
//! option (both are absent from bmpenc.c); the only compression values
//! written are `BI_RGB` and `BI_BITFIELDS` (the latter for rgb565/rgb444,
//! with 3 color masks as "palette" entries).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

/// `AV_PIX_FMT_BGR0` (121) — not exported as a const by `rustmpeg-util`.
const AV_PIX_FMT_BGR0: i32 = 121;

/// `BiCompression` values (libavcodec/bmp.h).
pub const BMP_RGB: u32 = 0;
pub const BMP_RLE8: u32 = 1;
pub const BMP_RLE4: u32 = 2;
pub const BMP_BITFIELDS: u32 = 3;

fn le16(data: &[u8], off: usize) -> Result<u16, i32> {
    let b = data.get(off..off + 2).ok_or(AVERROR_INVALIDDATA)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn le32(data: &[u8], off: usize) -> Result<u32, i32> {
    let b = data.get(off..off + 4).ok_or(AVERROR_INVALIDDATA)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn le32s(data: &[u8], off: usize) -> Result<i32, i32> {
    Ok(le32(data, off)? as i32)
}

/// BMP decoder (first frame only, like the PNG still decoder).
#[derive(Debug)]
pub struct BmpDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    done: bool,
}

impl BmpDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            done: false,
        }
    }

    fn decode_all(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        // bmp_decode_frame, field offsets per BITMAPFILEHEADER layout.
        if data.len() < 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        if &data[0..2] != b"BM" {
            return Err(AVERROR_INVALIDDATA);
        }
        let buf_size = data.len() as u64;
        let mut fsize = le32(data, 2)? as u64;
        if buf_size < fsize {
            // upstream: "not enough data, trying to decode anyway"
            fsize = buf_size;
        }
        let hsize = le32(data, 10)? as u64; // bfOffBits: offset of pixel data
        let ihsize = le32(data, 14)? as u64; // biSize
        if ihsize + 14 > hsize {
            return Err(AVERROR_INVALIDDATA);
        }
        if fsize == 14 || fsize == ihsize + 14 {
            fsize = buf_size - 2;
        }
        if fsize <= hsize {
            return Err(AVERROR_INVALIDDATA);
        }

        // BITMAPINFOHEADER variants (upstream switch on ihsize).
        let (width, height, planes_off): (i32, i32, usize) = match ihsize {
            40 | 56 | 64 | 108 | 124 => (le32s(data, 18)?, le32s(data, 22)?, 26),
            12 => (i32::from(le16(data, 18)?), i32::from(le16(data, 20)?), 22),
            _ => return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME),
        };
        if le16(data, planes_off)? != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let depth = le16(data, planes_off + 2)?;
        let comp: u32 = if ihsize >= 40 {
            le32(data, planes_off + 4)?
        } else {
            BMP_RGB
        };
        if comp != BMP_RGB {
            // Subset: BITFIELDS/RLE4/RLE8 unsupported (upstream decodes them).
            return Err(AVERROR_INVALIDDATA);
        }

        // ff_set_dimensions(avctx, width, abs(height))
        if width <= 0 || height == 0 || height == i32::MIN {
            return Err(AVERROR_INVALIDDATA);
        }
        let height_abs = height.unsigned_abs() as i32;
        let pal_present = hsize > ihsize + 14;

        let pix_fmt: i32 = match depth {
            32 => AV_PIX_FMT_BGRA,
            24 => AV_PIX_FMT_BGR24,
            8 => {
                if pal_present {
                    AV_PIX_FMT_PAL8
                } else {
                    AV_PIX_FMT_GRAY8
                }
            }
            1 | 4 => {
                if pal_present {
                    AV_PIX_FMT_PAL8
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };

        if hsize > buf_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let hsize_usize = hsize as usize;
        let dsize = buf_size - hsize;

        // File row size: multiple of 4 bytes, with the upstream
        // "assuming missing line alignment" fallback.
        let depth64 = u64::from(depth);
        let mut n = ((u64::from(width as u32) * depth64 + 31) / 8) & !3;
        let h_abs64 = u64::from(height_abs as u32);
        if n.saturating_mul(h_abs64) > dsize {
            n = (u64::from(width as u32) * depth64 + 7) / 8;
            if n.saturating_mul(h_abs64) > dsize {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let row_stride_file = n as usize;

        // Allocate tight-packed output planes (png.rs convention).
        let linesize0 =
            av_image_get_linesize(pix_fmt, width, 0).map_err(|_| AVERROR_INVALIDDATA)?;
        if linesize0 <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let total0 = (linesize0 as usize)
            .checked_mul(height_abs as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height_abs;
        frame.format = pix_fmt;
        frame.linesize[0] = linesize0;
        let mut out = vec![0u8; total0];

        if pix_fmt == AV_PIX_FMT_PAL8 {
            let palette = decode_palette(data, ihsize as usize, hsize_usize, depth)?;
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
            frame.linesize[1] = 1024;
            let _ = &palette;
        }

        let top_down = height < 0;
        let w = width as usize;
        let h = height_abs as usize;
        let stride0 = linesize0 as usize;
        for src_row in 0..h {
            let dst_row = if top_down { src_row } else { h - 1 - src_row };
            let src_off = hsize_usize + src_row * row_stride_file;
            let dst_off = dst_row * stride0;
            match depth {
                8 | 24 | 32 => {
                    let row_bytes = w * (usize::from(depth) / 8);
                    let src = data
                        .get(src_off..src_off + row_bytes)
                        .ok_or(AVERROR_INVALIDDATA)?;
                    out[dst_off..dst_off + row_bytes].copy_from_slice(src);
                }
                4 => {
                    for x in 0..w {
                        let b = *data.get(src_off + x / 2).ok_or(AVERROR_INVALIDDATA)?;
                        out[dst_off + x] = if x % 2 == 0 { b >> 4 } else { b & 0xF };
                    }
                }
                1 => {
                    for x in 0..w {
                        let b = *data.get(src_off + x / 8).ok_or(AVERROR_INVALIDDATA)?;
                        out[dst_off + x] = (b >> (7 - (x % 8))) & 1;
                    }
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));

        // Upstream: BGRA with all-zero alpha is downgraded to BGR0.
        if frame.format == AV_PIX_FMT_BGRA && out.chunks_exact(4).all(|px| px[3] == 0) {
            frame.format = AV_PIX_FMT_BGR0;
        }

        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BMP);
        par.width = frame.width;
        par.height = frame.height;
        par.format = frame.format;
        if let Some(p) = &mut self.par {
            *p = par;
        } else {
            self.par = Some(par);
        }
        Ok(frame)
    }
}

/// Palette plane fill, mirroring upstream `AV_PIX_FMT_PAL8` handling:
/// 1024 zeroed bytes, entries written as LE32 `0xFFRRGGBB` (`[B,G,R,FF]`
/// in memory). `biClrUsed` (file offset 46) is honored for `ihsize >= 36`.
fn decode_palette(data: &[u8], ihsize: usize, hsize: usize, depth: u16) -> Result<[u8; 1024], i32> {
    let mut pal = [0u8; 1024];
    let pal_start = 14 + ihsize;
    let pal_avail = hsize - pal_start;
    let max_colors = 1usize << depth;
    let mut colors = max_colors;
    if ihsize >= 36 {
        let t = le32s(data, 46)?;
        if t < 0 || t as usize > max_colors {
            // upstream logs and keeps the default color count
        } else if t > 0 {
            colors = t as usize;
        }
    } else {
        colors = (pal_avail / 3).min(256);
    }
    let mut pos = pal_start;
    if pal_avail < (colors << 2) {
        // OS/2 3-byte entries (B,G,R)
        if pal_avail < colors * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        for entry in pal[..colors * 4].chunks_exact_mut(4) {
            entry[0] = *data.get(pos).ok_or(AVERROR_INVALIDDATA)?;
            entry[1] = *data.get(pos + 1).ok_or(AVERROR_INVALIDDATA)?;
            entry[2] = *data.get(pos + 2).ok_or(AVERROR_INVALIDDATA)?;
            entry[3] = 0xFF;
            pos += 3;
        }
    } else {
        for entry in pal[..colors * 4].chunks_exact_mut(4) {
            entry[0] = *data.get(pos).ok_or(AVERROR_INVALIDDATA)?;
            entry[1] = *data.get(pos + 1).ok_or(AVERROR_INVALIDDATA)?;
            entry[2] = *data.get(pos + 2).ok_or(AVERROR_INVALIDDATA)?;
            entry[3] = 0xFF; // reserved byte overwritten, as upstream ORs 0xFF<<24
            pos += 4;
        }
    }
    Ok(pal)
}

impl Default for BmpDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for BmpDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.done {
                    return Ok(());
                }
                let frame = self.decode_all(pkt.data())?;
                self.queue.push_back(frame);
                self.done = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed || self.done {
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
        self.done = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_BMP
    }

    fn name(&self) -> &'static str {
        "bmp"
    }
}

/// One-shot decode helper (tests/CLI).
pub fn decode_bmp(data: &[u8]) -> Result<AVFrame, i32> {
    let mut d = BmpDecoder::new();
    d.decode_all(data)
}

// ---------------------------------------------------------------------------
// Encoder (libavcodec/bmpenc.c)
// ---------------------------------------------------------------------------

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// Pixel formats not exported as consts by `rustmpeg-util::pixfmt` (values
// from the upstream enum; `_LE` is the native alias on this little-endian
// target, matching bmpenc's `AV_PIX_FMT_RGB444`).
const AV_PIX_FMT_BGR8: i32 = 17;
const AV_PIX_FMT_BGR4_BYTE: i32 = 19;
const AV_PIX_FMT_RGB8: i32 = 20;
const AV_PIX_FMT_RGB4_BYTE: i32 = 22;
const AV_PIX_FMT_RGB444LE: i32 = 52;

/// `monoblack_pal[]` (bmpenc.c): black, white.
const MONOBLACK_PAL: [u32; 2] = [0x00_0000, 0xFF_FFFF];
/// `rgb565_masks[]` (bmpenc.c): R, G, B.
const RGB565_MASKS: [u32; 3] = [0xF800, 0x07E0, 0x001F];
/// `rgb444_masks[]` (bmpenc.c): R, G, B.
const RGB444_MASKS: [u32; 3] = [0x0F00, 0x00F0, 0x000F];

/// `avpriv_set_systematic_pal2` for the formats bmpenc reaches. The RGBA word
/// is `0xAARRGGBB` in native (little-endian) storage order.
fn set_systematic_pal2(pal: &mut [u32; 256], pix_fmt: i32) -> Result<(), i32> {
    for (i, entry) in pal.iter_mut().enumerate() {
        let i = i as u32;
        let (r, g, b);
        match pix_fmt {
            x if x == AV_PIX_FMT_RGB8 => {
                r = (i >> 5) * 36;
                g = ((i >> 2) & 7) * 36;
                b = (i & 3) * 85;
            }
            x if x == AV_PIX_FMT_BGR8 => {
                b = (i >> 6) * 85;
                g = ((i >> 3) & 7) * 36;
                r = (i & 7) * 36;
            }
            x if x == AV_PIX_FMT_RGB4_BYTE => {
                r = (i >> 3) * 255;
                g = ((i >> 1) & 3) * 85;
                b = (i & 1) * 255;
            }
            x if x == AV_PIX_FMT_BGR4_BYTE => {
                b = (i >> 3) * 255;
                g = ((i >> 1) & 3) * 85;
                r = (i & 1) * 255;
            }
            x if x == AV_PIX_FMT_GRAY8 => {
                r = i;
                g = i;
                b = i;
            }
            _ => return Err(AVERROR_EINVAL),
        }
        // C computes this in 32-bit int.
        *entry = b
            .wrapping_add(g << 8)
            .wrapping_add(r << 16)
            .wrapping_add(0xFF << 24);
    }
    Ok(())
}

/// BMP encoder (`libavcodec/bmpenc.c`).
#[derive(Debug)]
pub struct BmpEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    /// `avctx->bits_per_coded_sample` as set by `bmp_encode_init`.
    bit_count: i32,
}

impl Default for BmpEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl BmpEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: -1,
            bit_count: 0,
        }
    }

    /// `bmp_encode_frame`.
    fn encode_frame(&mut self, p: &AVFrame) -> Result<Vec<u8>, i32> {
        let bit_count = self.bit_count;
        let mut palette256 = [0u32; 256];
        let mut pal: Option<&[u32]> = None;
        let mut pal_entries: usize = 0;
        let mut compression = BMP_RGB;

        match self.pix_fmt {
            x if x == AV_PIX_FMT_RGB444LE => {
                compression = BMP_BITFIELDS;
                pal = Some(&RGB444_MASKS);
                pal_entries = 3;
            }
            x if x == AV_PIX_FMT_RGB565 => {
                compression = BMP_BITFIELDS;
                pal = Some(&RGB565_MASKS);
                pal_entries = 3;
            }
            x if x == AV_PIX_FMT_RGB8
                || x == AV_PIX_FMT_BGR8
                || x == AV_PIX_FMT_RGB4_BYTE
                || x == AV_PIX_FMT_BGR4_BYTE
                || x == AV_PIX_FMT_GRAY8 =>
            {
                set_systematic_pal2(&mut palette256, x)?;
                pal = Some(&palette256);
            }
            x if x == AV_PIX_FMT_PAL8 => {
                let src = p.plane(1);
                if src.len() < 1024 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for (i, entry) in palette256.iter_mut().enumerate() {
                    *entry = u32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap());
                }
                pal = Some(&palette256);
            }
            x if x == AV_PIX_FMT_MONOBLACK => {
                pal = Some(&MONOBLACK_PAL);
            }
            _ => {}
        }
        if pal.is_some() && pal_entries == 0 {
            pal_entries = 1usize << bit_count;
        }

        let width = self.width;
        let height = self.height;
        // n_bytes_per_row = ((int64_t)width * bit_count + 7) >> 3
        let n_bytes_per_row = (((i64::from(width) * i64::from(bit_count)) + 7) >> 3) as usize;
        // pad_bytes_per_row = (4 - n_bytes_per_row) & 3, done without the C
        // int underflow (identical result mod 4).
        let pad_bytes_per_row = (4 - (n_bytes_per_row & 3)) & 3;
        let n_bytes_image = (height as usize)
            .checked_mul(n_bytes_per_row + pad_bytes_per_row)
            .ok_or(AVERROR_INVALIDDATA)?;

        // SIZE_BITMAPFILEHEADER + SIZE_BITMAPINFOHEADER + palette
        let hsize = 14 + 40 + (pal_entries << 2);
        let n_bytes = n_bytes_image
            .checked_add(hsize)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut out = Vec::with_capacity(n_bytes);

        out.extend_from_slice(b"BM"); // BITMAPFILEHEADER.bfType
        out.extend_from_slice(&(n_bytes as u32).to_le_bytes()); // bfSize
        out.extend_from_slice(&0u16.to_le_bytes()); // bfReserved1
        out.extend_from_slice(&0u16.to_le_bytes()); // bfReserved2
        out.extend_from_slice(&(hsize as u32).to_le_bytes()); // bfOffBits
        out.extend_from_slice(&40u32.to_le_bytes()); // biSize
        out.extend_from_slice(&(width as u32).to_le_bytes()); // biWidth
        out.extend_from_slice(&(height as u32).to_le_bytes()); // biHeight
        out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
        out.extend_from_slice(&(bit_count as u16).to_le_bytes()); // biBitCount
        out.extend_from_slice(&compression.to_le_bytes()); // biCompression
        out.extend_from_slice(&(n_bytes_image as u32).to_le_bytes()); // biSizeImage
        out.extend_from_slice(&0u32.to_le_bytes()); // biXPelsPerMeter
        out.extend_from_slice(&0u32.to_le_bytes()); // biYPelsPerMeter
        out.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
        out.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant
        if let Some(pal) = pal {
            for entry in &pal[..pal_entries] {
                out.extend_from_slice(&(entry & 0xFF_FFFF).to_le_bytes());
            }
        }
        debug_assert_eq!(out.len(), hsize);

        // BMP files are bottom-to-top: start from the last row.
        let ls = p.linesize[0] as isize;
        if ls == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let buf = p.buf[0].as_ref().ok_or(AVERROR_INVALIDDATA)?;
        let src = buf.as_slice();
        let base = p.data_offset[0] as isize;
        let h = height as isize;
        for i in 0..h {
            let off = base + (h - 1 - i) * ls;
            if off < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = off as usize;
            let end = start
                .checked_add(n_bytes_per_row)
                .ok_or(AVERROR_INVALIDDATA)?;
            let row = src.get(start..end).ok_or(AVERROR_INVALIDDATA)?;
            if cfg!(target_endian = "big") && bit_count == 16 {
                // HAVE_BIGENDIAN: store 16-bit samples little-endian.
                for px in row.chunks_exact(2) {
                    let v = u16::from_ne_bytes([px[0], px[1]]);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                out.extend_from_slice(row);
            }
            out.resize(out.len() + pad_bytes_per_row, 0);
        }
        Ok(out)
    }
}

impl Encoder for BmpEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // bmp_encode_init: bits_per_coded_sample per pixel format; the
        // CODEC_PIXFMTS list is enforced by avcodec_open2 upstream.
        self.bit_count = match par.format {
            x if x == AV_PIX_FMT_BGRA => 32,
            x if x == AV_PIX_FMT_BGR24 => 24,
            x if x == AV_PIX_FMT_RGB555 || x == AV_PIX_FMT_RGB565 || x == AV_PIX_FMT_RGB444LE => 16,
            x if x == AV_PIX_FMT_RGB8
                || x == AV_PIX_FMT_BGR8
                || x == AV_PIX_FMT_RGB4_BYTE
                || x == AV_PIX_FMT_BGR4_BYTE
                || x == AV_PIX_FMT_GRAY8
                || x == AV_PIX_FMT_PAL8 =>
            {
                8
            }
            x if x == AV_PIX_FMT_MONOBLACK => 1,
            _ => return Err(AVERROR_EINVAL),
        };
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
        AV_CODEC_ID_BMP
    }

    fn name(&self) -> &'static str {
        "bmp"
    }
}

/// One-shot encode helper (tests/CLI): `par` carries width/height/format.
pub fn encode_bmp(frame: &AVFrame, par: &AVCodecParameters) -> Result<AVPacket, i32> {
    let mut e = BmpEncoder::new();
    e.open(par)?;
    e.send_frame(Some(frame))?;
    e.receive_packet()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal BI_RGB BMP (BITMAPINFOHEADER, bottom-up unless
    /// `top_down`). `palette` entries are `[B,G,R,res]` quads written
    /// verbatim after the info header; `file_rows` are raw padded rows
    /// in file order (first row in file first).
    fn make_bmp(
        width: i32,
        height: i32,
        depth: u16,
        palette: &[[u8; 4]],
        file_rows: &[&[u8]],
        top_down: bool,
    ) -> Vec<u8> {
        let ihsize: u32 = 40;
        let hsize = 14 + ihsize + (palette.len() as u32) * 4;
        let file_row_bytes = ((width as u32 * u32::from(depth) + 31) / 8) & !3;
        let fsize = hsize + file_row_bytes * (file_rows.len() as u32);
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&fsize.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]); // reserved
        out.extend_from_slice(&hsize.to_le_bytes());
        out.extend_from_slice(&ihsize.to_le_bytes());
        out.extend_from_slice(&width.to_le_bytes());
        let signed_h = if top_down { -height } else { height };
        out.extend_from_slice(&signed_h.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&depth.to_le_bytes());
        out.extend_from_slice(&BMP_RGB.to_le_bytes()); // BI_RGB
        out.extend_from_slice(&[0u8; 20]); // size/resolution/colors-used..
        for e in palette {
            out.extend_from_slice(e);
        }
        for row in file_rows {
            let mut padded = row.to_vec();
            padded.resize(file_row_bytes as usize, 0);
            out.extend_from_slice(&padded);
        }
        out
    }

    #[test]
    fn bmp24_bottom_up() {
        // file rows bottom-to-top: row0 = bottom (blue,green), row1 = top (red,white) in BGR bytes
        let bottom = [255u8, 0, 0, 0, 255, 0]; // BGR: blue, green
        let top = [0u8, 0, 255, 255, 255, 255]; // BGR: red, white
        let data = make_bmp(2, 2, 24, &[], &[&bottom, &top], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!((f.width, f.height, f.format), (2, 2, AV_PIX_FMT_BGR24));
        assert_eq!(f.linesize[0], 6);
        let mut expect = top.to_vec();
        expect.extend_from_slice(&bottom);
        assert_eq!(f.plane(0), &expect[..]);
    }

    #[test]
    fn bmp24_top_down_matches_bottom_up() {
        let bottom = [255u8, 0, 0, 0, 255, 0];
        let top = [0u8, 0, 255, 255, 255, 255];
        let up = make_bmp(2, 2, 24, &[], &[&bottom, &top], false);
        let down = make_bmp(2, 2, 24, &[], &[&top, &bottom], true);
        let a = decode_bmp(&up).unwrap();
        let b = decode_bmp(&down).unwrap();
        assert_eq!(a.plane(0), b.plane(0));
    }

    #[test]
    fn bmp24_odd_width_padding_skipped() {
        // 5 px * 3 = 15 bytes/row, padded to 16 in file.
        let r0 = [1u8; 15];
        let r1 = [2u8; 15];
        let data = make_bmp(5, 2, 24, &[], &[&r0, &r1], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.linesize[0], 15);
        let mut expect = r1.to_vec();
        expect.extend_from_slice(&r0);
        assert_eq!(f.plane(0), &expect[..]);
    }

    #[test]
    fn bmp32_alpha_downgrade_and_kept() {
        // One file row holding both BGRA pixels (file order B,G,R,A).
        let opaque_row = [10u8, 20, 30, 255, 40, 50, 60, 255];
        let data = make_bmp(2, 1, 32, &[], &[&opaque_row], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BGRA);
        assert_eq!(f.plane(0), &opaque_row[..]);

        let clear_row = [10u8, 20, 30, 0, 40, 50, 60, 0];
        let data = make_bmp(2, 1, 32, &[], &[&clear_row], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BGR0);
    }

    #[test]
    fn bmp8_paletted() {
        let mut palette = vec![[0u8; 4]; 256];
        palette[1] = [10, 20, 30, 99]; // B,G,R,res(res ignored -> 0xFF)
        palette[2] = [1, 2, 3, 0];
        // 3px row padded to 4 bytes
        let row = [1u8, 2, 1];
        let data = make_bmp(3, 1, 8, &palette, &[&row], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!(f.linesize[0], 3);
        assert_eq!(f.linesize[1], 1024);
        assert_eq!(f.plane(0), &[1u8, 2, 1][..]);
        let pal = f.plane(1);
        assert_eq!(&pal[4..8], &[10u8, 20, 30, 0xFF][..]);
        assert_eq!(&pal[8..12], &[1u8, 2, 3, 0xFF][..]);
        assert_eq!(&pal[0..4], &[0u8, 0, 0, 0xFF][..]); // entry 0 written too
    }

    #[test]
    fn bmp_rejected_inputs() {
        assert_eq!(decode_bmp(b"BM").unwrap_err(), AVERROR_INVALIDDATA);
        let mut bad = make_bmp(2, 1, 24, &[], &[&[0u8; 6]], false);
        bad[0] = b'X';
        assert_eq!(decode_bmp(&bad).unwrap_err(), AVERROR_INVALIDDATA);
        // RLE8 compression (offset 30) unsupported in this subset
        let mut rle = make_bmp(2, 1, 24, &[], &[&[0u8; 6]], false);
        rle[30..34].copy_from_slice(&BMP_RLE8.to_le_bytes());
        assert_eq!(decode_bmp(&rle).unwrap_err(), AVERROR_INVALIDDATA);
        // truncated pixel data (a 4-byte truncation is still decodable
        // via upstream's unaligned-row fallback; truncate past that)
        let mut trunc = make_bmp(2, 2, 24, &[], &[&[0u8; 6], &[0u8; 6]], false);
        trunc.truncate(trunc.len() - 10);
        assert!(decode_bmp(&trunc).is_err());
    }

    // -- encoder (bmpenc.c) --

    fn enc_par(w: i32, h: i32, fmt: i32) -> AVCodecParameters {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BMP);
        par.width = w;
        par.height = h;
        par.format = fmt;
        par
    }

    fn enc_frame(w: i32, h: i32, fmt: i32, stride: i32, data: &[u8]) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = fmt;
        f.linesize[0] = stride;
        f.buf[0] = Some(AVBuffer::from_bytes(data));
        f
    }

    #[test]
    fn bmp_encoder_bgr24_header_bottom_up_padding() {
        // 3x2 BGR24: 9-byte rows padded to 12 in the file.
        let top = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let bottom = [10u8, 11, 12, 13, 14, 15, 16, 17, 18];
        let mut raw = top.to_vec();
        raw.extend_from_slice(&bottom);
        let f = enc_frame(3, 2, AV_PIX_FMT_BGR24, 9, &raw);
        let pkt = encode_bmp(&f, &enc_par(3, 2, AV_PIX_FMT_BGR24)).unwrap();
        let d = pkt.data();
        assert_eq!(d.len(), 54 + 24);
        assert_eq!(&d[0..2], b"BM");
        assert_eq!(u32::from_le_bytes(d[2..6].try_into().unwrap()), 78); // bfSize
        assert_eq!(u32::from_le_bytes(d[10..14].try_into().unwrap()), 54); // bfOffBits
        assert_eq!(u32::from_le_bytes(d[18..22].try_into().unwrap()), 3); // width
        assert_eq!(u32::from_le_bytes(d[22..26].try_into().unwrap()), 2); // height
        assert_eq!(u16::from_le_bytes(d[28..30].try_into().unwrap()), 24); // bpp
        assert_eq!(u32::from_le_bytes(d[34..38].try_into().unwrap()), 24); // biSizeImage
        // bottom row first, each padded with 3 zero bytes
        let mut expect = bottom.to_vec();
        expect.extend_from_slice(&[0; 3]);
        expect.extend_from_slice(&top);
        expect.extend_from_slice(&[0; 3]);
        assert_eq!(&d[54..], &expect[..]);
    }

    #[test]
    fn bmp_encoder_monob_palette() {
        // 2x1 monob: one byte, 2-entry black/white palette, 3 pad bytes.
        let f = enc_frame(2, 1, AV_PIX_FMT_MONOBLACK, 1, &[0x80]);
        let pkt = encode_bmp(&f, &enc_par(2, 1, AV_PIX_FMT_MONOBLACK)).unwrap();
        let d = pkt.data();
        assert_eq!(d.len(), 54 + 8 + 4);
        assert_eq!(u32::from_le_bytes(d[10..14].try_into().unwrap()), 62);
        assert_eq!(u16::from_le_bytes(d[28..30].try_into().unwrap()), 1);
        assert_eq!(&d[54..62], &[0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0]); // & 0xFFFFFF
        assert_eq!(&d[62..], &[0x80, 0, 0, 0]);
    }

    #[test]
    fn bmp_encoder_rgb565_bitfields_masks() {
        let f = enc_frame(1, 1, AV_PIX_FMT_RGB565, 2, &[0x34, 0x12]);
        let pkt = encode_bmp(&f, &enc_par(1, 1, AV_PIX_FMT_RGB565)).unwrap();
        let d = pkt.data();
        assert_eq!(d.len(), 54 + 12 + 4);
        assert_eq!(
            u32::from_le_bytes(d[30..34].try_into().unwrap()),
            BMP_BITFIELDS
        );
        assert_eq!(
            &d[54..66],
            &[0x00, 0xF8, 0, 0, 0xE0, 0x07, 0, 0, 0x1F, 0, 0, 0]
        );
        assert_eq!(&d[66..], &[0x34, 0x12, 0, 0]);
    }

    #[test]
    fn bmp_encoder_negative_linesize_flipped() {
        // data_offset points at the last row (data[0]), linesize negative:
        // C starts at data[0] + (h-1)*ls = buffer start and walks forward.
        let raw = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut f = enc_frame(4, 2, AV_PIX_FMT_GRAY8, -4, &raw);
        f.data_offset[0] = 4;
        let pkt = encode_bmp(&f, &enc_par(4, 2, AV_PIX_FMT_GRAY8)).unwrap();
        // gray8 writes a 256-entry systematic palette then rows bottom-up;
        // here the "bottom" row (i=0) is at data[0]+ls = raw[0..4].
        assert_eq!(&pkt.data()[54 + 1024..], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn bmp_encoder_pal8_palette_masked_to_24_bits() {
        let mut f = enc_frame(1, 1, AV_PIX_FMT_PAL8, 1, &[7]);
        let mut pal = [0u8; 1024];
        pal[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0xFF]);
        f.linesize[1] = 1024;
        f.buf[1] = Some(AVBuffer::from_bytes(&pal));
        let pkt = encode_bmp(&f, &enc_par(1, 1, AV_PIX_FMT_PAL8)).unwrap();
        let d = pkt.data();
        assert_eq!(&d[54..58], &[0x11, 0x22, 0x33, 0x00]);
        assert_eq!(d[54 + 1024], 7);
    }
}
