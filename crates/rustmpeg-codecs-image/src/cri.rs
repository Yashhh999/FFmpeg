//! Cintel RAW (CRI) image decoder - literal port of `libavcodec/cri.c`
//! (release/9.1).
//!
//! The packet is a chunked key/length stream: `DVCC` magic, dimensions and
//! colour model (key 100), optional tile sizes (key 119), optional
//! `cintel_craw` marker (key 102, compressed), flips (105/106) and the raw
//! payload (key 103). Uncompressed payloads are either bit-packed samples
//! (`bps` = 10/12/16, MSB-first, shifted up to 16 bits) or, for colour
//! model 45, a 4-byte-word 10-bit unpacker. Compressed payloads are four
//! JPEG tiles delegated to the MJPEG decoder and stitched into the bayer
//! frame.
//!
//! Colour models map to bayer 16-bit pixel formats exactly like upstream
//! (`AV_PIX_FMT_BAYER_*16`, native endian). The display-matrix side data
//! for hflip/vflip is not exported (pixels are unaffected).
//!
//! Limit: the compressed path needs the nested MJPEG decoder to output
//! `AV_PIX_FMT_GRAY16`; the crate MJPEG decoder currently outputs 8-bit
//! gray, so like upstream with a JPEG error this port returns no frame
//! (unless the caller asked for explode, which is not modeled).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_CRI, AV_CODEC_ID_MJPEG};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_codecs_video::mjpeg::MjpegDecoder;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

// AV_PIX_FMT_BAYER_*16LE numeric values (pixfmt.h); rustmpeg-util exports
// no named constants for them.
const BAYER_BGGR16LE: i32 = 143;
const BAYER_RGGB16LE: i32 = 145;
const BAYER_GBRG16LE: i32 = 147;
const BAYER_GRBG16LE: i32 = 149;
const AV_PIX_FMT_GRAY16: i32 = 30;

fn align32(v: usize) -> usize {
    (v + 31) & !31
}

/// `av_image_check_size`: positive dimensions and
/// `(w + 128) * (h + 128) < INT_MAX / 8`.
fn image_check_size(w: i32, h: i32) -> bool {
    let (w, h) = (i64::from(w), i64::from(h));
    w > 0 && h > 0 && (w + 128) * (h + 128) < i64::from(i32::MAX / 8)
}

/// `GetByteContext` with FFmpeg's checked access semantics.
struct Gbc<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Gbc<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn get_byte(&mut self) -> u8 {
        if self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn get_le32(&mut self) -> u32 {
        u32::from(self.get_byte())
            | (u32::from(self.get_byte()) << 8)
            | (u32::from(self.get_byte()) << 16)
            | (u32::from(self.get_byte()) << 24)
    }

    fn get_le64(&mut self) -> u64 {
        u64::from(self.get_le32()) | (u64::from(self.get_le32()) << 32)
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.buf.len());
    }

    fn get_buffer(&mut self, n: usize) -> &'a [u8] {
        let avail = self.bytes_left().min(n);
        let s = &self.buf[self.pos..self.pos + avail];
        self.pos += avail;
        s
    }
}

fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from(a) | (u32::from(b) << 8) | (u32::from(c) << 16) | (u32::from(d) << 24)
}

/// `unpack_10bit`: 4 LE32 words -> 9 10-bit samples per group.
fn unpack_10bit(gb: &mut Gbc<'_>, dst: &mut [u16], shift: i32, w: usize, h: usize, stride: usize) {
    let mut count = (w * h) as i64;
    let mut pos = 0usize;
    let mut row = 0usize;

    macro_rules! store {
        ($v:expr) => {{
            let v = ($v as u32) << shift;
            if let Some(d) = dst.get_mut(row * stride + pos) {
                *d = v as u16;
            }
        }};
    }
    macro_rules! advance {
        ($k:expr) => {{
            pos += 1;
            if pos >= w {
                if count == $k {
                    break;
                }
                row += 1;
                pos = 0;
            }
        }};
    }

    while count > 0 {
        if gb.bytes_left() < 4 {
            break;
        }
        let a0 = gb.get_le32();
        let a1 = gb.get_le32();
        let a2 = gb.get_le32();
        let a3 = gb.get_le32();
        store!(((a0 >> 1) & 0xE00) | (a0 & 0x1FF));
        advance!(1);
        store!(((a0 >> 13) & 0x3F) | ((a0 >> 14) & 0xFC0));
        advance!(2);
        store!(((a0 >> 26) & 7) | ((a1 & 0x1FF) << 3));
        advance!(3);
        store!(((a1 >> 10) & 0x1FF) | ((a1 >> 11) & 0xE00));
        advance!(4);
        store!(((a1 >> 23) & 0x3F) | ((a2 & 0x3F) << 6));
        advance!(5);
        store!(((a2 >> 7) & 0xFF8) | ((a2 >> 6) & 7));
        advance!(6);
        store!(((a3 & 7) << 9) | ((a2 >> 20) & 0x1FF));
        advance!(7);
        store!(((a3 >> 4) & 0xFC0) | ((a3 >> 3) & 0x3F));
        advance!(8);
        store!(((a3 >> 16) & 7) | ((a3 >> 17) & 0xFF8));
        advance!(9);

        count -= 9;
    }
}

/// CRI decoder (`ff_cri_decoder`).
pub struct CriDecoder {
    jpeg: MjpegDecoder,
    width: i32,
    height: i32,
    color_model: i32,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVFrame>,
}

impl Default for CriDecoder {
    fn default() -> Self {
        Self {
            jpeg: MjpegDecoder::new(),
            width: 0,
            height: 0,
            color_model: 0,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
        }
    }
}

impl CriDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<Option<AVFrame>, i32> {
        let mut gb = Gbc::new(pkt);
        let mut data: &[u8] = &[];
        let mut compressed = false;
        let mut hflip = false;
        let mut vflip = false;
        let mut tile_size = [0u64; 4];

        while gb.bytes_left() > 8 {
            let key = gb.get_le32();
            let mut length = gb.get_le32() as usize;

            match key {
                1 => {
                    if length != 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if gb.get_le32() != mktag(b'D', b'V', b'C', b'C') {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                100 => {
                    if length < 16 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let width = gb.get_le32() as i32;
                    let height = gb.get_le32() as i32;
                    self.color_model = gb.get_le32() as i32;
                    if gb.get_le32() != 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.width = width;
                    self.height = height;
                    length -= 16;
                    gb.skip(length);
                }
                101 => {
                    if length != 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if gb.get_le32() != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                102 => {
                    let read_len = length.min(1023);
                    let name = gb.get_buffer(read_len);
                    if name.len() != read_len {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    length -= read_len;
                    // strncmp(codec_name, "cintel_craw", read_len)
                    let matches = name
                        .iter()
                        .zip(b"cintel_craw\0")
                        .all(|(a, b)| a == b)
                        && name.get(11).is_none_or(|&b| b == 0);
                    if !matches {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    compressed = true;
                    gb.skip(length);
                }
                103 => {
                    if gb.bytes_left() < length {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let start = gb.pos;
                    data = &pkt[start..start + length];
                    gb.skip(length);
                }
                105 => {
                    if length == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    hflip = gb.get_byte() != 0;
                    length -= 1;
                    gb.skip(length);
                }
                106 => {
                    if length == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    vflip = gb.get_byte() != 0;
                    length -= 1;
                    gb.skip(length);
                }
                107 => {
                    if length != 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let _framerate = f32::from_bits(gb.get_le32());
                    // avctx->framerate = { framerate * 1000, 1000 }
                }
                119 => {
                    if length != 32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for t in &mut tile_size {
                        *t = gb.get_le64();
                    }
                }
                _ => {
                    gb.skip(length);
                }
            }
        }

        if !image_check_size(self.width, self.height) {
            // ff_set_dimensions / ff_thread_get_buffer reject invalid sizes.
            return Err(AVERROR_INVALIDDATA);
        }

        let bps = match self.color_model {
            45 => 10,
            76 | 77 | 78 | 79 => 12,
            88 | 89 | 90 | 91 => 16,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        if compressed {
            for t in tile_size {
                if t >= data.len() as u64 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if tile_size.iter().sum::<u64>() != data.len() as u64 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let ls = align32(width * 2);
        let mut plane = vec![0u8; ls * height];

        let pix_fmt = match self.color_model {
            76 | 88 => BAYER_BGGR16LE,
            77 | 89 => BAYER_GBRG16LE,
            78 | 90 => BAYER_RGGB16LE,
            45 | 79 | 91 => BAYER_GRBG16LE,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let _ = (hflip, vflip);

        if !compressed && self.color_model == 45 {
            let mut g = Gbc::new(data);
            let mut dst = vec![0u16; ls / 2 * height];
            unpack_10bit(&mut g, &mut dst, 4, width, height, ls / 2);
            for (i, v) in dst.iter().enumerate() {
                plane[i * 2] = *v as u8;
                plane[i * 2 + 1] = (*v >> 8) as u8;
            }
        } else if !compressed {
            let mut gbit = GetBitContext::init_get_bits(data);
            let shift = 16 - bps;
            for y in 0..height {
                if gbit.bits_left() < (width * bps as usize) as i32 {
                    break;
                }
                for x in 0..width {
                    // cri.c defines BITSTREAM_READER_LE.
                    let v = gbit.get_bits_le(bps) << shift;
                    let o = y * ls + x * 2;
                    plane[o] = v as u8;
                    plane[o + 1] = (v >> 8) as u8;
                }
            }
        } else {
            // Four JPEG tiles, stitched 2x2 into the bayer frame.
            let mut off = 0usize;
            let mut tile_ok = true;
            for tile in 0..4 {
                let size = tile_size[tile] as usize;
                let tile_data = &data[off..off + size];
                off += size;
                let p = AVPacket::new(tile_data);
                if self.jpeg.send_packet(Some(&p)).is_err() {
                    tile_ok = false;
                    break;
                }
                let jf = match self.jpeg.receive_frame() {
                    Ok(f) => f,
                    Err(_) => {
                        tile_ok = false;
                        break;
                    }
                };
                let jw = jf.width.max(0) as usize;
                let jh = jf.height.max(0) as usize;
                if jf.format != AV_PIX_FMT_GRAY16
                    || jw * 2 != width
                    || jh * 2 != height
                {
                    tile_ok = false;
                    break;
                }
                let hw = jw / 2;
                let jls = jf.linesize[0].max(0) as usize;
                let src = jf.plane(0);
                for y in 0..jh {
                    for r in 0..2 {
                        let dy = y * 2 + r;
                        let do_ = dy * ls + tile * hw * 2;
                        let so = y * jls + r * hw * 2;
                        for b in 0..hw * 2 {
                            if let (Some(d), Some(&s)) =
                                (plane.get_mut(do_ + b), src.get(so + b))
                            {
                                *d = s;
                            }
                        }
                    }
                }
            }
            if !tile_ok {
                // Upstream logs and returns 0 (no frame) when explode is off.
                return Ok(None);
            }
        }

        let mut f = AVFrame::new();
        f.width = self.width;
        f.height = self.height;
        f.format = pix_fmt;
        f.linesize[0] = ls as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(Some(f))
    }
}

impl Decoder for CriDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.jpeg
            .open(&AVCodecParameters::new(0, AV_CODEC_ID_MJPEG))?;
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
                if let Some(f) = self.decode_packet(pkt.data())? {
                    self.queue.push_back(f);
                }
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
        AV_CODEC_ID_CRI
    }

    fn name(&self) -> &'static str {
        "cri"
    }
}
