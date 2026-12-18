//! IFF ACBM/ANIM/DEEP/ILBM/PBM/RGB8/RGBN bitmap decoder — literal port
//! of `libavcodec/iff.c`.
//!
//! The decoder receives the BODY payload as packet and the IFF header
//! fields (BMHD/CMAP/CAMG/TVDC) as extradata, exactly like the upstream
//! demuxer lays them out: `u16 be palette_offset`, then compression,
//! bpp, ham, flags, transparency, masking, `tvdc[16]` and finally the
//! CMAP bytes.
//!
//! Host-endianness note: upstream uses native-endian stores
//! (`AV_WN*`, `uint32_t *`) all over the place. This port uses
//! `to_ne_bytes`/`from_ne_bytes`, so it is endian-faithful.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_IFF_ILBM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGRA, AV_PIX_FMT_GRAY8, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGBA,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// Pixel formats not exported by `rustmpeg_util::pixfmt` (values from
// libavutil/pixfmt.h of the ported release; the `AV_PIX_FMT_*32` aliases
// are resolved for a little-endian host like upstream's AV_PIX_FMT_NE).
/// `AV_PIX_FMT_RGB32` = `AV_PIX_FMT_NE(ARGB, BGRA)` = BGRA on LE.
const AV_PIX_FMT_RGB32: i32 = AV_PIX_FMT_BGRA;
/// `AV_PIX_FMT_BGR32` = `AV_PIX_FMT_NE(ABGR, RGBA)` = RGBA on LE.
const AV_PIX_FMT_BGR32: i32 = AV_PIX_FMT_RGBA;
/// `AV_PIX_FMT_0BGR32` = `AV_PIX_FMT_NE(0BGR, RGB0)` = RGB0 on LE.
const AV_PIX_FMT_0BGR32: i32 = 166;
/// `AV_PIX_FMT_RGB444` = `AV_PIX_FMT_NE(RGB444BE, RGB444LE)` = LE on LE.
const AV_PIX_FMT_RGB444: i32 = 55;

const MASK_NONE: u32 = 0;
const MASK_HAS_MASK: u32 = 1;
const MASK_HAS_TRANSPARENT_COLOR: u32 = 2;

const AVERROR_PATCHWELCOME: i32 = -0x4557_4150; // -MKTAG('P','A','W','E')
const AVERROR_ENOMEM: i32 = -12;

/// `AV_INPUT_BUFFER_PADDING_SIZE` reads upstream rely on; our slices are
/// bounds-checked instead.
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn get_byte(&mut self) -> u8 {
        match self.buf.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }

    fn get_be16(&mut self) -> u16 {
        ((self.get_byte() as u16) << 8) | self.get_byte() as u16
    }

    fn get_be24(&mut self) -> u32 {
        ((self.get_be16() as u32) << 8) | self.get_byte() as u32
    }

    fn get_be32(&mut self) -> u32 {
        ((self.get_be16() as u32) << 16) | self.get_be16() as u32
    }

    fn get_le24(&mut self) -> u32 {
        let a = self.get_byte() as u32;
        let b = self.get_byte() as u32;
        let c = self.get_byte() as u32;
        a | (b << 8) | (c << 16)
    }

    fn get_le32(&mut self) -> u32 {
        let a = self.get_byte() as u32;
        let b = self.get_byte() as u32;
        let c = self.get_byte() as u32;
        let d = self.get_byte() as u32;
        a | (b << 8) | (c << 16) | (d << 24)
    }

    fn get_be16_at(&self, at: usize) -> u16 {
        let a = self.buf.get(at).copied().unwrap_or(0) as u16;
        let b = self.buf.get(at + 1).copied().unwrap_or(0) as u16;
        (a << 8) | b
    }

    /// `bytestream2_get_buffer`.
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

/// `PutByteContext` state helpers with upstream `eof`/clamping
/// semantics.
fn w_seek(dst: &[u8], pos: &mut usize, eof: &mut bool, offset: i64) {
    *eof = false;
    let size = dst.len() as i64;
    if offset > size {
        *eof = true;
    }
    *pos = offset.clamp(0, size) as usize;
}

fn w_left(dst: &[u8], pos: usize) -> usize {
    dst.len() - pos
}

fn w_put_byte(dst: &mut [u8], pos: &mut usize, eof: &mut bool, v: u8) {
    if *eof || w_left(dst, *pos) < 1 {
        *eof = true;
        return;
    }
    dst[*pos] = v;
    *pos += 1;
}

fn w_put_be16(dst: &mut [u8], pos: &mut usize, eof: &mut bool, v: u16) {
    if *eof || w_left(dst, *pos) < 2 {
        *eof = true;
        return;
    }
    dst[*pos..*pos + 2].copy_from_slice(&v.to_be_bytes());
    *pos += 2;
}

fn w_put_be32(dst: &mut [u8], pos: &mut usize, eof: &mut bool, v: u32) {
    if *eof || w_left(dst, *pos) < 4 {
        *eof = true;
        return;
    }
    dst[*pos..*pos + 4].copy_from_slice(&v.to_be_bytes());
    *pos += 4;
}

fn w_skip(dst: &[u8], pos: &mut usize, eof: &mut bool, n: usize) {
    if *eof {
        return;
    }
    let n = n.min(w_left(dst, *pos));
    *pos += n;
}

#[inline]
fn get_u32(buf: &[u8], off: usize) -> u32 {
    let mut b = [0u8; 4];
    for (k, x) in b.iter_mut().enumerate() {
        *x = buf.get(off + k).copied().unwrap_or(0);
    }
    u32::from_ne_bytes(b)
}

#[inline]
fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    let b = v.to_ne_bytes();
    for (k, x) in b.iter().enumerate() {
        if let Some(d) = buf.get_mut(off + k) {
            *d = *x;
        }
    }
}

/// `AV_LE2NE64C`: identity on little-endian, byte-swap on big-endian.
#[inline]
const fn le2ne64(v: u64) -> u64 {
    if cfg!(target_endian = "little") {
        v
    } else {
        v.swap_bytes()
    }
}

/// Build `plane8_lut` exactly like the upstream `LUT8`/`LUT8_PART`
/// macros: entry `idx = group*16 + part` is
/// `AV_LE2NE64C((HI[part] << 32) | V[group]) << plane`, where both the
/// group and part lists are the same 16-value progression.
fn build_plane8_lut() -> [[u64; 256]; 8] {
    const V: [u64; 16] = [
        0x0000000, 0x1000000, 0x0010000, 0x1010000, 0x0000100, 0x1000100, 0x0010100, 0x1010100,
        0x0000001, 0x1000001, 0x0010001, 0x1010001, 0x0000101, 0x1000101, 0x0010101, 0x1010101,
    ];
    let mut lut = [[0u64; 256]; 8];
    for (plane, entries) in lut.iter_mut().enumerate() {
        for group in 0..16usize {
            for part in 0..16usize {
                entries[group * 16 + part] = le2ne64((V[part] << 32) | V[group]) << plane;
            }
        }
    }
    lut
}

/// Build `plane32_lut` exactly like the upstream `LUT32` macro: the
/// 64 literals are `1 << plane` at positions where the 4-bit MSB-first
/// binary of the 16-entry group has a set bit.
fn build_plane32_lut() -> [[u32; 16 * 4]; 32] {
    let mut lut = [[0u32; 16 * 4]; 32];
    for (plane, entries) in lut.iter_mut().enumerate() {
        for g in 0..16usize {
            for r in 0..4usize {
                if (g >> (3 - r)) & 1 != 0 {
                    entries[g * 4 + r] = 1 << plane;
                }
            }
        }
    }
    lut
}

/// `decodeplane8`: OR one bit plane into an 8bpp destination row.
fn decodeplane8(dst: &mut [u8], buf: &[u8], buf_size: usize, plane: usize, lut: &[[u64; 256]; 8]) {
    if plane >= 8 {
        return;
    }
    let table = &lut[plane];
    let mut d = 0usize;
    for &b in buf.iter().take(buf_size) {
        let mut cur = [0u8; 8];
        if let Some(s) = dst.get(d..d + 8) {
            cur.copy_from_slice(s);
        }
        let v = u64::from_ne_bytes(cur) | table[b as usize];
        let bytes = v.to_ne_bytes();
        for (k, &x) in bytes.iter().enumerate() {
            if let Some(p) = dst.get_mut(d + k) {
                *p = x;
            }
        }
        d += 8;
    }
}

/// `decodeplane32`: OR one bit plane into a 32bpp destination row.
fn decodeplane32(
    dst: &mut [u8],
    buf: &[u8],
    buf_size: usize,
    plane: usize,
    lut: &[[u32; 16 * 4]; 32],
) {
    let table = &lut[plane];
    let mut d = 0usize;
    for &b in buf.iter().take(buf_size) {
        let mut mask = ((b >> 2) & !3u8) as usize;
        for k in 0..4 {
            let v = get_u32(dst, d + 4 * k) | table[mask];
            put_u32(dst, d + 4 * k, v);
            mask += 1;
        }
        mask = ((b as usize) << 2) & 0x3f;
        for k in 0..4 {
            let v = get_u32(dst, d + 16 + 4 * k) | table[mask];
            put_u32(dst, d + 16 + 4 * k, v);
            mask += 1;
        }
        d += 32;
    }
}

/// `decode_ham_plane32`: HAM6/HAM8 chunky to 32bpp.
fn decode_ham_plane32(dst: &mut [u8], buf: &[u8], pal: &[u32], buf_size: usize) {
    let mut delta = pal[1];
    let mut b = 0usize;
    let mut d = 0usize;
    for _ in 0..buf_size {
        let mut first = (buf[b] as usize) << 1;
        let mut second = (buf[b + 1] as usize) << 1;
        delta &= pal[first];
        first += 1;
        delta |= pal[first];
        put_u32(dst, d, delta);
        delta &= pal[second];
        second += 1;
        delta |= pal[second];
        put_u32(dst, d + 4, delta);

        first = (buf[b + 2] as usize) << 1;
        second = (buf[b + 3] as usize) << 1;
        delta &= pal[first];
        first += 1;
        delta |= pal[first];
        put_u32(dst, d + 8, delta);
        delta &= pal[second];
        second += 1;
        delta |= pal[second];
        put_u32(dst, d + 12, delta);

        first = (buf[b + 4] as usize) << 1;
        second = (buf[b + 5] as usize) << 1;
        delta &= pal[first];
        first += 1;
        delta |= pal[first];
        put_u32(dst, d + 16, delta);
        delta &= pal[second];
        second += 1;
        delta |= pal[second];
        put_u32(dst, d + 20, delta);

        first = (buf[b + 6] as usize) << 1;
        second = (buf[b + 7] as usize) << 1;
        delta &= pal[first];
        first += 1;
        delta |= pal[first];
        put_u32(dst, d + 24, delta);
        delta &= pal[second];
        second += 1;
        delta |= pal[second];
        put_u32(dst, d + 28, delta);

        b += 8;
        d += 32;
    }
}

/// `decode_byterun`: one byterun1 line. Returns `bytestream2_tell`.
fn decode_byterun(dst: &mut [u8], dst_size: usize, gb: &mut ByteReader) -> usize {
    let mut x = 0usize;
    while x < dst_size && gb.bytes_left() > 0 {
        let value = gb.get_byte() as i8;
        let length;
        if value >= 0 {
            let want = value as usize + 1;
            let avail = gb.bytes_left();
            length = want.min(dst_size - x).min(avail);
            gb.get_buffer(&mut dst[x..x + length]);
            if length < want {
                gb.skip(want - length);
            }
        } else if value > -128 {
            let v = -value;
            length = (v as usize + 1).min(dst_size - x);
            let fill = gb.get_byte();
            for b in &mut dst[x..x + length] {
                *b = fill;
            }
        } else {
            continue;
        }
        x += length;
    }
    // Callers ignore the tail-zeroing (the plane buffer is zeroed once
    // and reused exactly like upstream).
    gb.tell()
}

/// `decode_byterun2` (ILBM compression 2).
fn decode_byterun2(dst: &mut [u8], height: usize, line_size: usize, gb: &mut ByteReader) -> usize {
    if gb.get_be32() != u32::from_be_bytes(*b"VDAT") {
        return 0;
    }
    gb.skip(4);
    let count = gb.get_be16() as i32 - 2;
    if count < 0 || gb.bytes_left() < count as usize {
        return 0;
    }
    let start = gb.tell();
    let mut cmds = ByteReader::new(&gb.buf[start..start + count as usize]);
    gb.skip(count as usize);
    let mut y_pos = 0usize;
    let mut x_pos = 0usize;
    for _ in 0..count {
        if x_pos >= line_size {
            break;
        }
        let cmd = cmds.get_byte() as i8;
        if cmd == 0 {
            let mut l = gb.get_be16() as i32;
            while l > 0 && x_pos < line_size {
                l -= 1;
                let a = gb.get_byte();
                let b = gb.get_byte();
                if let Some(p) = dst.get_mut(x_pos + y_pos * line_size) {
                    *p = a;
                }
                if let Some(p) = dst.get_mut(x_pos + y_pos * line_size + 1) {
                    *p = b;
                }
                y_pos += 1;
                if y_pos >= height {
                    y_pos = 0;
                    x_pos += 2;
                }
            }
        } else if cmd < 0 {
            let mut l = -(cmd as i32);
            while l > 0 && x_pos < line_size {
                l -= 1;
                let a = gb.get_byte();
                let b = gb.get_byte();
                if let Some(p) = dst.get_mut(x_pos + y_pos * line_size) {
                    *p = a;
                }
                if let Some(p) = dst.get_mut(x_pos + y_pos * line_size + 1) {
                    *p = b;
                }
                y_pos += 1;
                if y_pos >= height {
                    y_pos = 0;
                    x_pos += 2;
                }
            }
        } else {
            let (mut l, r) = if cmd == 1 {
                (gb.get_be16() as i32, gb.get_be16())
            } else {
                (cmd as i32, gb.get_be16())
            };
            while l > 0 && x_pos < line_size {
                l -= 1;
                if let Some(p) = dst.get_mut(x_pos + y_pos * line_size) {
                    *p = (r >> 8) as u8;
                }
                if let Some(p) = dst.get_mut(x_pos + y_pos * line_size + 1) {
                    *p = r as u8;
                }
                y_pos += 1;
                if y_pos >= height {
                    y_pos = 0;
                    x_pos += 2;
                }
            }
        }
    }
    gb.tell()
}

/// `DECODE_RGBX_COMMON` body shared by decode_rgb8/rgbn.
macro_rules! decode_rgbx_common {
    ($gb:expr, $dst:expr, $width:expr, $height:expr, $linesize:expr, $x:expr, $y:expr, $length:expr, $pixel:expr, $word:expr, $put:expr) => {{
        let mut length = $length;
        if length == 0 {
            length = $gb.get_byte() as i32;
            if length == 0 {
                length = $gb.get_be16() as i32;
                if length == 0 {
                    return;
                }
            }
        }
        let mut i = 0;
        while i < length {
            if $x < $width && $y < $height {
                $put($dst, $y * $linesize + $x * $word, $pixel);
            }
            $x += 1;
            if $x >= $width {
                $y += 1;
                if $y >= $height {
                    return;
                }
                $x = 0;
            }
            i += 1;
        }
    }};
}

/// `decode_rgb8`: RGB8 (32bpp output).
fn decode_rgb8(gb: &mut ByteReader, dst: &mut [u8], width: usize, height: usize, linesize: usize) {
    let mut x = 0usize;
    let mut y = 0usize;
    while gb.bytes_left() >= 4 {
        let pixel = 0xFF00_0000u32 | gb.get_be24();
        let length = (gb.get_byte() & 0x7F) as i32;
        decode_rgbx_common!(
            gb, dst, width, height, linesize, x, y, length, pixel, 4usize,
            |dst: &mut [u8], off: usize, v: u32| put_u32(dst, off, v)
        );
    }
}

/// `decode_rgbn`: RGBN (16bpp output).
fn decode_rgbn(gb: &mut ByteReader, dst: &mut [u8], width: usize, height: usize, linesize: usize) {
    let mut x = 0usize;
    let mut y = 0usize;
    while gb.bytes_left() >= 2 {
        let mut pixel = gb.get_be16() as u32;
        let length = (pixel & 0x7) as i32;
        pixel >>= 4;
        decode_rgbx_common!(
            gb, dst, width, height, linesize, x, y, length, pixel, 2usize,
            |dst: &mut [u8], off: usize, v: u32| {
                let b = (v as u16).to_ne_bytes();
                if let Some(d) = dst.get_mut(off) {
                    *d = b[0];
                }
                if let Some(d) = dst.get_mut(off + 1) {
                    *d = b[1];
                }
            }
        );
    }
}

/// `decode_deep_rle32`.
fn decode_deep_rle32(
    dst: &mut [u8],
    src: &[u8],
    width: usize,
    height: usize,
    linesize: usize,
) {
    let mut pos = 0usize;
    let src_end = src.len();
    let mut x = 0usize;
    let mut y = 0usize;
    while src_end - pos >= 5 {
        let opcode = src[pos] as i8 as i32;
        pos += 1;
        if opcode >= 0 {
            let size = opcode as usize + 1;
            let mut i = 0usize;
            while i < size {
                let length = (size - i).min(width - x);
                if src_end - pos < length * 4 {
                    return;
                }
                let doff = y * linesize + x * 4;
                let n = (length * 4).min(dst.len().saturating_sub(doff));
                if doff <= dst.len() {
                    dst[doff..doff + n].copy_from_slice(&src[pos..pos + n]);
                }
                pos += length * 4;
                x += length;
                i += length;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height {
                        return;
                    }
                }
                // upstream `for (i = 0; i < size; i++)` post-increment
                i += 1;
            }
        } else {
            let size = (-opcode) as usize + 1;
            let pixel = get_u32(src, pos);
            for _ in 0..size {
                put_u32(dst, y * linesize + x * 4, pixel);
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height {
                        return;
                    }
                }
            }
            pos += 4;
        }
    }
}

/// `decode_deep_tvdc32`.
fn decode_deep_tvdc32(
    dst: &mut [u8],
    src: &[u8],
    width: usize,
    height: usize,
    linesize: usize,
    tvdc: &[i16; 16],
) {
    let mut x = 0usize;
    let mut y = 0usize;
    let mut plane = 0usize;
    let mut pixel: u8 = 0;
    let src_size = src.len();
    let mut i = 0usize;
    while i < src_size * 2 {
        let nib = if i & 1 == 1 {
            src[i >> 1] & 0xF
        } else {
            src[i >> 1] >> 4
        };
        let mut d = tvdc[nib as usize] as i32;
        i += 1;
        if d != 0 {
            pixel = pixel.wrapping_add(d as u8);
            if let Some(p) = dst.get_mut(y * linesize + x * 4 + plane) {
                *p = pixel;
            }
            x += 1;
        } else {
            if i >= src_size * 2 {
                return;
            }
            let nib2 = if i & 1 == 1 {
                src[i >> 1] & 0xF
            } else {
                src[i >> 1] >> 4
            };
            d = nib2 as i32 + 1;
            i += 1;
            let d = (d as usize).min(width - x);
            for _ in 0..d {
                if let Some(p) = dst.get_mut(y * linesize + x * 4 + plane) {
                    *p = pixel;
                }
                x += 1;
            }
        }
        if x >= width {
            plane += 1;
            if plane >= 4 {
                y += 1;
                if y >= height {
                    return;
                }
                plane = 0;
            }
            x = 0;
            pixel = 0;
            i = (i + 1) & !1;
        }
    }
}

/// Persistent decoder state (`IffContext`).
#[derive(Debug)]
struct Ctx {
    compression: u32,
    is_short: bool,
    is_interlaced: bool,
    is_brush: bool,
    bpp: u32,
    ham: u32,
    flags: u32,
    transparency: u32,
    masking: u32,
    init: bool,
    planesize: usize,
    tvdc: [i16; 16],
    video_size: usize,
    video: [Vec<u8>; 2],
    pal: [u32; 256],
    ham_palbuf: Vec<u32>,
    mask_palbuf: Vec<u32>,
    planebuf: Vec<u8>,
    ham_buf: Vec<u8>,
    mask_buf: Vec<u8>,
}

/// IFF/ILBM decoder (`iff_ilbm`).
#[derive(Debug)]
pub struct IffDecoder {
    width: i32,
    height: i32,
    codec_tag: u32,
    bits_per_coded_sample: i32,
    pix_fmt: i32,
    extradata: Vec<u8>,
    ctx: Ctx,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for IffDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            codec_tag: 0,
            bits_per_coded_sample: 0,
            pix_fmt: -1,
            extradata: Vec::new(),
            ctx: Ctx {
                compression: 0,
                is_short: false,
                is_interlaced: false,
                is_brush: false,
                bpp: 0,
                ham: 0,
                flags: 0,
                transparency: 0,
                masking: 0,
                init: false,
                planesize: 0,
                tvdc: [0; 16],
                video_size: 0,
                video: [Vec::new(), Vec::new()],
                pal: [0; 256],
                ham_palbuf: Vec::new(),
                mask_palbuf: Vec::new(),
                planebuf: Vec::new(),
                ham_buf: Vec::new(),
                mask_buf: Vec::new(),
            },
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

/// `gray2rgb`.
#[inline]
fn gray2rgb(x: u32) -> u32 {
    (x << 16) | (x << 8) | x
}

/// `cmap_read_palette`.
fn cmap_read_palette(
    flags: u32,
    masking: u32,
    transparency: u32,
    extradata: &[u8],
    bits: i32,
    pal: &mut [u32],
) -> Result<(), i32> {
    if bits > 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let off = if extradata.len() >= 2 {
        u16::from_be_bytes([extradata[0], extradata[1]]) as usize
    } else {
        0
    };
    let palette = extradata.get(off..).unwrap_or(&[]);
    let palette_size = palette.len();
    let mut count = 1usize << bits;
    count = (palette_size / 3).min(count);
    if count > 0 {
        for i in 0..count {
            let r = palette[i * 3] as u32;
            let g = palette[i * 3 + 1] as u32;
            let b = palette[i * 3 + 2] as u32;
            pal[i] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
        }
        if flags != 0 && count >= 32 {
            for i in 0..32 {
                let r = palette[i * 3] as u32;
                let g = palette[i * 3 + 1] as u32;
                let b = palette[i * 3 + 2] as u32;
                pal[i + 32] = 0xFF00_0000 | (((r << 16) | (g << 8) | b) & 0xFE_FEFE) >> 1;
            }
        }
    } else {
        count = 1usize << bits;
        for i in 0..count {
            pal[i] = 0xFF00_0000 | gray2rgb(((i as u32 * 255) >> bits) as u32);
        }
    }
    if masking == MASK_HAS_MASK {
        if (1usize << bits) < count {
            return Err(AVERROR_PATCHWELCOME);
        }
        let base: Vec<u32> = pal[..count].to_vec();
        for i in 0..count {
            pal[(1usize << bits) + i] = base[i];
            pal[i] &= 0x00FF_FFFF;
        }
    } else if masking == MASK_HAS_TRANSPARENT_COLOR && (transparency as usize) < (1usize << bits) {
        pal[transparency as usize] &= 0x00FF_FFFF;
    }
    Ok(())
}

impl IffDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `extract_header` from `libavcodec/iff.c`.
    fn extract_header(&mut self, extradata: &[u8], _width: i32, height: i32) -> Result<(), i32> {
        let ctx = &mut self.ctx;
        if extradata.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut br = ByteReader::new(extradata);
        let palette_off = br.get_be16() as usize;
        let palette_size = extradata.len() as i64 - palette_off as i64;
        let buf_size = palette_off as u32;
        if buf_size <= 1 || palette_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if buf_size < 41 {
            return Ok(());
        }

        ctx.compression = br.get_byte() as u32;
        ctx.bpp = br.get_byte() as u32;
        ctx.ham = br.get_byte() as u32;
        ctx.flags = br.get_byte() as u32;
        ctx.transparency = br.get_be16() as u32;
        ctx.masking = br.get_byte() as u32;
        for i in 0..16 {
            ctx.tvdc[i] = br.get_be16() as i16;
        }

        if ctx.ham != 0 {
            if ctx.bpp > 8 {
                return Err(AVERROR_INVALIDDATA);
            } else if ctx.ham != if ctx.bpp > 6 { 6 } else { 4 } {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if ctx.masking == MASK_HAS_MASK {
            if ctx.bpp >= 8 && ctx.ham == 0 {
                self.pix_fmt = AV_PIX_FMT_RGB32;
                if ctx.bpp > 16 {
                    return Err(AVERROR_ENOMEM);
                }
                ctx.mask_palbuf = vec![0u32; 2usize << ctx.bpp];
            }
            ctx.bpp += 1;
        } else if ctx.masking != MASK_NONE && ctx.masking != MASK_HAS_TRANSPARENT_COLOR {
            return Err(AVERROR_PATCHWELCOME);
        }
        if ctx.bpp == 0 || ctx.bpp > 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ctx.video_size != 0
            && (ctx.planesize as u64) * ctx.bpp as u64 * height as u64 > ctx.video_size as u64
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if ctx.ham != 0 {
            let palette = extradata.get(palette_off..).unwrap_or(&[]);
            let count = (palette_size as usize / 3).min(1usize << ctx.ham);
            let mut extra_space = 1usize;
            if self.codec_tag == u32::from_le_bytes(*b"PBM ") && ctx.ham == 4 {
                extra_space = 4;
            }
            let ham_count = 8usize * (1usize << ctx.ham);
            let pal_entries = extra_space
                * (ham_count << usize::from(ctx.masking == MASK_HAS_MASK));
            let mut hb = vec![0u32; pal_entries.max(1)];

            let mut count = count;
            if count > 0 {
                for i in 0..count {
                    hb[i * 2 + 1] = 0xFF00_0000
                        | ((palette[i * 3] as u32)
                            | ((palette[i * 3 + 1] as u32) << 8)
                            | ((palette[i * 3 + 2] as u32) << 16));
                }
                count = 1usize << ctx.ham;
            } else {
                count = 1usize << ctx.ham;
                for i in 0..count {
                    hb[i * 2] = 0xFF00_0000;
                    hb[i * 2 + 1] = 0xFF00_0000 | gray2rgb(((i as u32 * 255) >> ctx.ham) as u32);
                }
            }
            for i in 0..count {
                let mut tmp = (i as u32) << (8 - ctx.ham);
                tmp |= tmp >> ctx.ham;
                hb[(i + count) * 2] = 0xFF00_FFFF;
                hb[(i + count * 2) * 2] = 0xFFFF_FF00;
                hb[(i + count * 3) * 2] = 0xFFFF_00FF;
                hb[(i + count) * 2 + 1] = 0xFF00_0000 | tmp << 16;
                hb[(i + count * 2) * 2 + 1] = 0xFF00_0000 | tmp;
                hb[(i + count * 3) * 2 + 1] = 0xFF00_0000 | tmp << 8;
            }
            if ctx.masking == MASK_HAS_MASK {
                for i in 0..ham_count {
                    let src = hb[i];
                    let idx = (1usize << ctx.bpp) + i;
                    if idx < hb.len() {
                        hb[idx] = src | 0xFF00_0000;
                    }
                }
            }
            ctx.ham_palbuf = hb;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ANIM delta decoders
// ---------------------------------------------------------------------------

/// `decode_short_horizontal_delta`.
fn decode_short_horizontal_delta(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let planepitch = ((w + 15) & !15) >> 3;
    let pitch = planepitch * bpp;
    let mut ptrs = ByteReader::new(buf);
    let mut pos_w = 0usize;
    let mut eof = false;

    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        let mut pos = 0usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            continue;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        while gb.get_be16_at(gb.tell()) != 0xFFFF && gb.bytes_left() > 3 {
            let offset = gb.get_be16() as i16;
            if offset >= 0 {
                let data = gb.get_be16();
                pos += offset as usize * 2;
                let noffset = (pos / planepitch) * pitch + (pos % planepitch) + k * planepitch;
                w_seek(dst, &mut pos_w, &mut eof, noffset as i64);
                w_put_be16(dst, &mut pos_w, &mut eof, data);
            } else {
                let count = gb.get_be16();
                pos += (2 * -(offset as i32 + 2)) as usize;
                for _ in 0..count {
                    let data = gb.get_be16();
                    pos += 2;
                    let noffset = (pos / planepitch) * pitch + (pos % planepitch) + k * planepitch;
                    w_seek(dst, &mut pos_w, &mut eof, noffset as i64);
                    w_put_be16(dst, &mut pos_w, &mut eof, data);
                }
            }
        }
    }
}

/// `decode_byte_vertical_delta`.
fn decode_byte_vertical_delta(dst: &mut [u8], buf: &[u8], w: usize, xor: bool, bpp: usize) {
    let ncolumns = ((w + 15) / 16) * 2;
    let dstpitch = ncolumns * bpp;
    let dst_size = dst.len();
    let mut ptrs = ByteReader::new(buf);
    let mut pos_w = 0usize;
    let mut eof = false;

    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            continue;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        for j in 0..ncolumns {
            let mut ofsdst = j + k * ncolumns;
            let mut i = gb.get_byte();
            while i > 0 {
                let opcode = gb.get_byte();
                if opcode == 0 {
                    let mut opcode = gb.get_byte();
                    let x = gb.get_byte();
                    while opcode > 0 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        let v = if xor && ofsdst < dst_size {
                            dst[ofsdst] ^ x
                        } else {
                            x
                        };
                        w_put_byte(dst, &mut pos_w, &mut eof, v);
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                } else if opcode < 0x80 {
                    ofsdst += opcode as usize * dstpitch;
                } else {
                    let mut opcode = opcode & 0x7f;
                    while opcode > 0 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        let x = gb.get_byte();
                        let v = if xor && ofsdst < dst_size {
                            dst[ofsdst] ^ x
                        } else {
                            x
                        };
                        w_put_byte(dst, &mut pos_w, &mut eof, v);
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                }
                i -= 1;
            }
        }
    }
}

/// `decode_delta_j`.
fn decode_delta_j(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let planepitch_byte = (w + 7) / 8;
    let planepitch = ((w + 15) / 16) * 2;
    let pitch = (planepitch * bpp) as u32;
    let kludge_j = if w < 320 { (320 - w) / 8 / 2 } else { 0 };
    let dst_size = dst.len();
    let mut gb = ByteReader::new(buf);

    while gb.bytes_left() >= 2 {
        let ty = gb.get_be16();
        match ty {
            0 => return,
            1 => {
                let flag = gb.get_be16();
                let cols = gb.get_be16() as usize;
                let groups = gb.get_be16();
                for _ in 0..groups {
                    let mut offset = gb.get_be16() as u32;
                    if cols * bpp == 0 || gb.bytes_left() < cols * bpp {
                        return;
                    }
                    if kludge_j != 0 {
                        offset = (offset / (320 / 8)) * pitch + (offset % (320 / 8))
                            - kludge_j as u32;
                    } else {
                        offset = (offset / planepitch_byte as u32) * pitch
                            + (offset % planepitch_byte as u32);
                    }
                    for _ in 0..cols {
                        for _ in 0..bpp {
                            let value = gb.get_byte();
                            if offset as usize >= dst_size {
                                return;
                            }
                            let ptr = offset as usize;
                            if flag != 0 {
                                dst[ptr] ^= value;
                            } else {
                                dst[ptr] = value;
                            }
                            offset = offset.wrapping_add(planepitch as u32);
                        }
                    }
                    if (cols * bpp) & 1 != 0 {
                        gb.skip(1);
                    }
                }
            }
            2 => {
                let flag = gb.get_be16();
                let rows = gb.get_be16();
                let bytes = gb.get_be16();
                let groups = gb.get_be16();
                for _ in 0..groups {
                    let mut offset = gb.get_be16() as u32;
                    if kludge_j != 0 {
                        offset = (offset / (320 / 8)) * pitch + (offset % (320 / 8))
                            - kludge_j as u32;
                    } else {
                        offset = (offset / planepitch_byte as u32) * pitch
                            + (offset % planepitch_byte as u32);
                    }
                    for r in 0..rows as u32 {
                        for d in 0..bpp as u32 {
                            let mut noffset = offset
                                .wrapping_add(r.wrapping_mul(pitch))
                                .wrapping_add(d.wrapping_mul(planepitch as u32));
                            if bytes == 0 || gb.bytes_left() < bytes as usize {
                                return;
                            }
                            for _ in 0..bytes {
                                let value = gb.get_byte();
                                if noffset as usize >= dst_size {
                                    return;
                                }
                                let ptr = noffset as usize;
                                if flag != 0 {
                                    dst[ptr] ^= value;
                                } else {
                                    dst[ptr] = value;
                                }
                                noffset = noffset.wrapping_add(1);
                            }
                        }
                    }
                    if ((rows as u32) * (bytes as u32) * bpp as u32) & 1 != 0 {
                        gb.skip(1);
                    }
                }
            }
            _ => return,
        }
    }
}

/// `decode_short_vertical_delta`.
fn decode_short_vertical_delta(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let ncolumns = (w + 15) >> 4;
    let dstpitch = ncolumns * bpp * 2;
    if buf.len() <= 64 {
        return;
    }
    let mut ptrs = ByteReader::new(buf);
    let mut dptrs = ByteReader::new(&buf[32..]);
    let mut pos_w = 0usize;
    let mut eof = false;

    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        let ofsdata = dptrs.get_be32() as usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            return;
        }
        if ofsdata >= buf.len() {
            return;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        let mut dgb = ByteReader::new(&buf[ofsdata..]);
        for j in 0..ncolumns {
            let mut ofsdst = (j + k * ncolumns) * 2;
            let mut i = gb.get_byte();
            while i > 0 {
                let opcode = gb.get_byte();
                if opcode == 0 {
                    let mut opcode = gb.get_byte();
                    let x = dgb.get_be16();
                    while opcode > 0 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        w_put_be16(dst, &mut pos_w, &mut eof, x);
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                } else if opcode < 0x80 {
                    ofsdst += opcode as usize * dstpitch;
                } else {
                    let mut opcode = opcode & 0x7f;
                    while opcode > 0 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        let x = dgb.get_be16();
                        w_put_be16(dst, &mut pos_w, &mut eof, x);
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                }
                i -= 1;
            }
        }
    }
}

/// `decode_long_vertical_delta`.
fn decode_long_vertical_delta(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let ncolumns = (w + 31) >> 5;
    let dstpitch = ((w + 15) / 16 * 2) * bpp;
    if buf.len() <= 64 {
        return;
    }
    let h = usize::from(((w + 15) / 16 * 2) != ((w + 31) / 32 * 4));
    let mut ptrs = ByteReader::new(buf);
    let mut dptrs = ByteReader::new(&buf[32..]);
    let mut pos_w = 0usize;
    let mut eof = false;

    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        let ofsdata = dptrs.get_be32() as usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            return;
        }
        if ofsdata >= buf.len() {
            return;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        let mut dgb = ByteReader::new(&buf[ofsdata..]);
        for j in 0..ncolumns {
            let mut ofsdst = (j + k * ncolumns) * 4 - h * (2 * k);
            let mut i = gb.get_byte();
            while i > 0 {
                let opcode = gb.get_byte();
                if opcode == 0 {
                    let mut opcode = gb.get_byte() as u32;
                    let x;
                    if h != 0 && j == ncolumns - 1 {
                        x = dgb.get_be16() as u32;
                        dgb.skip(2);
                    } else {
                        x = dgb.get_be32();
                    }
                    if ofsdst as i64 + (opcode as i64 - 1) * dstpitch as i64 > dst.len() as i64 {
                        return;
                    }
                    while opcode > 0 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        if h != 0 && j == ncolumns - 1 {
                            w_put_be16(dst, &mut pos_w, &mut eof, x as u16);
                        } else {
                            w_put_be32(dst, &mut pos_w, &mut eof, x);
                        }
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                } else if opcode < 0x80 {
                    ofsdst += opcode as usize * dstpitch;
                } else {
                    let mut opcode = opcode & 0x7f;
                    while opcode > 0 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        if h != 0 && j == ncolumns - 1 {
                            let x = dgb.get_be16();
                            dgb.skip(2);
                            w_put_be16(dst, &mut pos_w, &mut eof, x);
                        } else {
                            let x = dgb.get_be32();
                            w_put_be32(dst, &mut pos_w, &mut eof, x);
                        }
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                }
                i -= 1;
            }
        }
    }
}

/// `decode_short_vertical_delta2`.
fn decode_short_vertical_delta2(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let ncolumns = (w + 15) >> 4;
    let dstpitch = ncolumns * bpp * 2;
    let mut ptrs = ByteReader::new(buf);
    let mut pos_w = 0usize;
    let mut eof = false;

    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            continue;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        for j in 0..ncolumns {
            let mut ofsdst = (j + k * ncolumns) * 2;
            let mut i = gb.get_be16() as i32;
            while i > 0 && gb.bytes_left() > 4 {
                let opcode = gb.get_be16() as u32;
                if opcode == 0 {
                    let mut opcode = gb.get_be16() as u32;
                    let x = gb.get_be16();
                    while opcode > 0 && w_left(dst, pos_w) > 1 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        w_put_be16(dst, &mut pos_w, &mut eof, x);
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                } else if opcode < 0x8000 {
                    ofsdst += opcode as usize * dstpitch;
                } else {
                    let mut opcode = opcode & 0x7fff;
                    while opcode > 0 && gb.bytes_left() > 1 && w_left(dst, pos_w) > 1 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        let x = gb.get_be16();
                        w_put_be16(dst, &mut pos_w, &mut eof, x);
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                }
                i -= 1;
            }
        }
    }
}

/// `decode_long_vertical_delta2`.
fn decode_long_vertical_delta2(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let ncolumns = (w + 31) >> 5;
    let dstpitch = ((w + 15) / 16 * 2) * bpp;
    let mut skip: u32 = 0x8000_0000;
    let mut mask: u32 = skip - 1;
    let h = usize::from(((w + 15) / 16 * 2) != ((w + 31) / 32 * 4));
    let mut ptrs = ByteReader::new(buf);
    let mut pos_w = 0usize;
    let mut eof = false;

    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            continue;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        for j in 0..ncolumns {
            let mut ofsdst = (j + k * ncolumns) * 4 - h * (2 * k);
            if h != 0 && j == ncolumns - 1 {
                skip = 0x8000;
                mask = skip - 1;
            }
            let mut i = gb.get_be32() as i32;
            while i > 0 && gb.bytes_left() > 4 {
                let opcode = gb.get_be32();
                if opcode == 0 {
                    let mut opcode;
                    let x;
                    if h != 0 && j == ncolumns - 1 {
                        opcode = gb.get_be16() as u32;
                        x = gb.get_be16() as u32;
                    } else {
                        opcode = gb.get_be32();
                        x = gb.get_be32();
                    }
                    if ofsdst as i64 + (opcode as i64 - 1) * dstpitch as i64 > dst.len() as i64 {
                        return;
                    }
                    while opcode > 0 && w_left(dst, pos_w) > 1 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        if h != 0 && j == ncolumns - 1 {
                            w_put_be16(dst, &mut pos_w, &mut eof, x as u16);
                        } else {
                            w_put_be32(dst, &mut pos_w, &mut eof, x);
                        }
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                } else if opcode < skip {
                    ofsdst += opcode as usize * dstpitch;
                } else {
                    let mut opcode = opcode & mask;
                    while opcode > 0 && gb.bytes_left() > 1 && w_left(dst, pos_w) > 1 {
                        w_seek(dst, &mut pos_w, &mut eof, ofsdst as i64);
                        if h != 0 && j == ncolumns - 1 {
                            let x = gb.get_be16();
                            w_put_be16(dst, &mut pos_w, &mut eof, x);
                        } else {
                            let x = gb.get_be32();
                            w_put_be32(dst, &mut pos_w, &mut eof, x);
                        }
                        ofsdst += dstpitch;
                        opcode -= 1;
                    }
                }
                i -= 1;
            }
        }
    }
}

/// `decode_delta_d`.
fn decode_delta_d(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let planepitch = ((w + 15) & !15) >> 3;
    let pitch = planepitch * bpp;
    let planepitch_byte = (w + 7) / 8;
    if buf.len() <= 4 * bpp {
        return;
    }
    let mut pos_w = 0usize;
    let mut eof = false;
    let mut ptrs = ByteReader::new(&buf[..bpp * 4]);
    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            continue;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        let mut entries = gb.get_be32();
        if entries as u64 * 8 > gb.bytes_left() as u64 {
            return;
        }
        while entries > 0 && gb.bytes_left() >= 8 {
            let opcode = gb.get_be32() as i32;
            let offset = gb.get_be32() as usize;
            let target =
                (offset / planepitch_byte) * pitch + (offset % planepitch_byte) + k * planepitch;
            w_seek(dst, &mut pos_w, &mut eof, target as i64);
            if opcode >= 0 {
                let x = gb.get_be32();
                let mut opcode = opcode as u32;
                if opcode != 0 && 4u64 + (opcode as u64 - 1) * pitch as u64 > w_left(dst, pos_w) as u64
                {
                    continue;
                }
                while opcode > 0 && w_left(dst, pos_w) > 0 {
                    w_put_be32(dst, &mut pos_w, &mut eof, x);
                    w_skip(dst, &mut pos_w, &mut eof, pitch.wrapping_sub(4));
                    opcode -= 1;
                }
            } else {
                let mut opcode = opcode;
                while opcode < 0 && gb.bytes_left() > 0 {
                    let x = gb.get_be32();
                    w_put_be32(dst, &mut pos_w, &mut eof, x);
                    w_skip(dst, &mut pos_w, &mut eof, pitch.wrapping_sub(4));
                    opcode += 1;
                }
            }
            entries -= 1;
        }
    }
}

/// `decode_delta_e`.
fn decode_delta_e(dst: &mut [u8], buf: &[u8], w: usize, bpp: usize) {
    let planepitch = ((w + 15) & !15) >> 3;
    let pitch = planepitch * bpp;
    let planepitch_byte = (w + 7) / 8;
    if buf.len() <= 4 * bpp {
        return;
    }
    let mut pos_w = 0usize;
    let mut eof = false;
    let mut ptrs = ByteReader::new(&buf[..bpp * 4]);
    for k in 0..bpp {
        let ofssrc = ptrs.get_be32() as usize;
        if ofssrc == 0 {
            continue;
        }
        if ofssrc >= buf.len() {
            continue;
        }
        let mut gb = ByteReader::new(&buf[ofssrc..]);
        let mut entries = gb.get_be16();
        while entries > 0 && gb.bytes_left() >= 6 {
            let opcode = gb.get_be16() as i16;
            let offset = gb.get_be32() as usize;
            let target =
                (offset / planepitch_byte) * pitch + (offset % planepitch_byte) + k * planepitch;
            w_seek(dst, &mut pos_w, &mut eof, target as i64);
            if opcode >= 0 {
                let x = gb.get_be16();
                let mut opcode = opcode as u32;
                while opcode > 0 && w_left(dst, pos_w) > 0 {
                    w_put_be16(dst, &mut pos_w, &mut eof, x);
                    w_skip(dst, &mut pos_w, &mut eof, pitch.wrapping_sub(2));
                    opcode -= 1;
                }
            } else {
                let mut opcode = -opcode;
                while opcode > 0 && gb.bytes_left() > 0 {
                    let x = gb.get_be16();
                    w_put_be16(dst, &mut pos_w, &mut eof, x);
                    w_skip(dst, &mut pos_w, &mut eof, pitch.wrapping_sub(2));
                    opcode -= 1;
                }
            }
            entries -= 1;
        }
    }
}

/// `decode_delta_l`.
fn decode_delta_l(dst: &mut [u8], buf: &[u8], w: usize, flag: bool, bpp: usize) {
    let planepitch_byte = (w + 7) / 8;
    let planepitch = ((w + 15) / 16) * 2;
    let pitch = planepitch * bpp;
    if buf.len() <= 64 {
        return;
    }
    let mut off0 = ByteReader::new(buf);
    let mut off1 = ByteReader::new(&buf[32..]);
    let mut pos_w = 0usize;
    let mut eof = false;
    let dstpitch = if flag { ((w + 7) / 8) * bpp } else { 2 };
    let mut count = 0usize;

    for k in 0..bpp {
        let poff0 = off0.get_be32() as usize;
        let poff1 = off1.get_be32() as usize;
        if poff0 == 0 {
            continue;
        }
        if 2 * poff0 >= buf.len() {
            return;
        }
        if 2 * poff1 >= buf.len() {
            return;
        }
        let mut dgb = ByteReader::new(&buf[2 * poff0..]);
        let mut ogb = ByteReader::new(&buf[2 * poff1..]);
        while ogb.get_be16_at(ogb.tell()) != 0xFFFF && ogb.bytes_left() >= 4 {
            let mut offset = ogb.get_be16() as u32;
            let mut cnt = ogb.get_be16() as i16;
            if count > dst.len() {
                break;
            }
            offset = ((2 * offset) / planepitch_byte as u32) * pitch as u32
                + ((2 * offset) % planepitch_byte as u32)
                + k as u32 * planepitch as u32;
            if cnt < 0 {
                if dgb.bytes_left() < 2 {
                    break;
                }
                w_seek(dst, &mut pos_w, &mut eof, offset as i64);
                cnt = -cnt;
                let data = dgb.get_be16();
                count += cnt as usize;
                for _ in 0..cnt {
                    w_put_be16(dst, &mut pos_w, &mut eof, data);
                    w_skip(dst, &mut pos_w, &mut eof, dstpitch.wrapping_sub(2));
                }
            } else {
                if dgb.bytes_left() < 2 * cnt as usize {
                    break;
                }
                w_seek(dst, &mut pos_w, &mut eof, offset as i64);
                count += cnt as usize;
                for _ in 0..cnt {
                    let data = dgb.get_be16();
                    w_put_be16(dst, &mut pos_w, &mut eof, data);
                    w_skip(dst, &mut pos_w, &mut eof, dstpitch.wrapping_sub(2));
                }
            }
        }
    }
}

impl IffDecoder {
    /// `parse_packet_header` (ANIM packets).
    fn parse_packet_header(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        if self.codec_tag != u32::from_le_bytes(*b"ANIM") {
            return Ok(());
        }
        gb.skip(4);
        while gb.bytes_left() >= 1 {
            let chunk_id = gb.get_le32();
            let mut data_size = gb.get_be32() as u64;
            if chunk_id == u32::from_le_bytes(*b"BMHD") {
                gb.skip((data_size + (data_size & 1)) as usize);
            } else if chunk_id == u32::from_le_bytes(*b"ANHD") {
                if data_size < 40 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.ctx.compression =
                    ((gb.get_byte() as u32) << 8) | (self.ctx.compression & 0xFF);
                gb.skip(19);
                let extra = gb.get_be32();
                self.ctx.is_short = extra & 1 == 0;
                self.ctx.is_brush = extra == 2;
                self.ctx.is_interlaced = extra & 0x40 != 0;
                data_size -= 24;
                gb.skip((data_size + (data_size & 1)) as usize);
            } else if chunk_id == u32::from_le_bytes(*b"DLTA")
                || chunk_id == u32::from_le_bytes(*b"BODY")
            {
                if chunk_id == u32::from_le_bytes(*b"BODY") {
                    self.ctx.compression &= 0xFF;
                }
                break;
            } else if chunk_id == u32::from_le_bytes(*b"CMAP") {
                let count = data_size / 3;
                if count > 256 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.ctx.ham != 0 {
                    for i in 0..count as usize {
                        self.ctx.pal[i] = 0xFF00_0000 | gb.get_le24();
                    }
                } else {
                    for i in 0..count as usize {
                        self.ctx.pal[i] = 0xFF00_0000 | gb.get_be24();
                    }
                }
                gb.skip((data_size & 1) as usize);
            } else {
                gb.skip((data_size + (data_size & 1)) as usize);
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        let mut gb = ByteReader::new(data);
        self.parse_packet_header(&mut gb)?;

        let tag = self.codec_tag;
        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let bits_per_coded = self.bits_per_coded_sample;
        let pix_fmt = self.pix_fmt;
        let bits_per_pixel = av_get_bits_per_pixel(pix_fmt);
        let bytes_per_pixel = match pix_fmt {
            AV_PIX_FMT_PAL8 | AV_PIX_FMT_GRAY8 => 1,
            AV_PIX_FMT_RGB444 => 2,
            _ => 4,
        };

        let linesize = if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
            (width + 31) & !31
        } else {
            (width * bytes_per_pixel + 31) & !31
        };

        let mut out0 = vec![0u8; linesize * height];
        let mut pal1 = vec![0u32; 256];

        if !self.ctx.init
            && bits_per_coded <= 8 - i32::from(self.ctx.masking == MASK_HAS_MASK)
            && pix_fmt == AV_PIX_FMT_PAL8
        {
            cmap_read_palette(
                self.ctx.flags,
                self.ctx.masking,
                self.ctx.transparency,
                &self.extradata,
                bits_per_coded,
                &mut pal1,
            )?;
        } else if !self.ctx.init && bits_per_coded <= 8 && pix_fmt == AV_PIX_FMT_RGB32 {
            let mut mp = std::mem::take(&mut self.ctx.mask_palbuf);
            let r = cmap_read_palette(
                self.ctx.flags,
                self.ctx.masking,
                self.ctx.transparency,
                &self.extradata,
                bits_per_coded,
                &mut mp,
            );
            self.ctx.mask_palbuf = mp;
            r?;
        }
        self.ctx.init = true;

        if self.ctx.compression <= 0xff
            && tag == u32::from_le_bytes(*b"ANIM")
            && pix_fmt == AV_PIX_FMT_PAL8
        {
            self.ctx.pal.copy_from_slice(&pal1);
        }

        let mut bp = gb.tell();
        let buf_end = data.len();
        let planesize = self.ctx.planesize;
        let bpp = self.ctx.bpp;
        let lut8 = build_plane8_lut();
        let lut32 = build_plane32_lut();

        match self.ctx.compression {
            0x0 => {
                if tag == u32::from_le_bytes(*b"ACBM") {
                    if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
                        for b in out0.iter_mut() {
                            *b = 0;
                        }
                        for plane in 0..bpp {
                            let mut y = 0usize;
                            while y < height && bp < buf_end {
                                let row = &mut out0[y * linesize..];
                                let n = planesize.min(buf_end - bp);
                                decodeplane8(row, &data[bp..], n, plane as usize, &lut8);
                                bp += planesize;
                                y += 1;
                            }
                        }
                    } else if self.ctx.ham != 0 {
                        for b in out0.iter_mut() {
                            *b = 0;
                        }
                        for y in 0..height {
                            let mut ham = vec![0u8; planesize * 8];
                            for plane in 0..bpp {
                                let start = bp + (plane as usize * height + y) * planesize;
                                if start >= buf_end {
                                    break;
                                }
                                let n = planesize.min(buf_end - start);
                                decodeplane8(&mut ham, &data[start..], n, plane as usize, &lut8);
                            }
                            let row = &mut out0[y * linesize..];
                            decode_ham_plane32(row, &ham, &self.ctx.ham_palbuf, planesize);
                        }
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else if tag == u32::from_le_bytes(*b"DEEP") {
                    let raw_width = width * bytes_per_pixel;
                    let mut y = 0usize;
                    while y < height && bp < buf_end {
                        let row = &mut out0[y * linesize..];
                        let n = raw_width.min(buf_end - bp);
                        row[..n].copy_from_slice(&data[bp..bp + n]);
                        bp += raw_width;
                        if pix_fmt == AV_PIX_FMT_BGR32 {
                            for x in 0..width {
                                let v = row.get(4 * x + 3).copied().unwrap_or(0);
                                if let Some(p) = row.get_mut(4 * x + 3) {
                                    *p = (v & 0xF0) | (v >> 4);
                                }
                            }
                        }
                        y += 1;
                    }
                } else if tag == u32::from_le_bytes(*b"ILBM")
                    || tag == u32::from_le_bytes(*b"ANIM")
                {
                    if tag == u32::from_le_bytes(*b"ANIM") {
                        let n = buf_end.saturating_sub(bp).min(self.ctx.video_size);
                        self.ctx.video[0][..n].copy_from_slice(&data[bp..bp + n]);
                    }
                    if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
                        for y in 0..height {
                            let row = &mut out0[y * linesize..];
                            for b in row.iter_mut().take(width) {
                                *b = 0;
                            }
                            for plane in 0..bpp {
                                if bp >= buf_end {
                                    break;
                                }
                                let n = planesize.min(buf_end - bp);
                                decodeplane8(row, &data[bp..], n, plane as usize, &lut8);
                                bp += planesize;
                            }
                        }
                    } else if self.ctx.ham != 0 {
                        for y in 0..height {
                            let mut ham = vec![0u8; planesize * 8];
                            for plane in 0..bpp {
                                if bp >= buf_end {
                                    break;
                                }
                                let n = planesize.min(buf_end - bp);
                                decodeplane8(&mut ham, &data[bp..], n, plane as usize, &lut8);
                                bp += planesize;
                            }
                            let row = &mut out0[y * linesize..];
                            decode_ham_plane32(row, &ham, &self.ctx.ham_palbuf, planesize);
                        }
                    } else {
                        for y in 0..height {
                            let row = &mut out0[y * linesize..];
                            for b in row.iter_mut().take(width * 4) {
                                *b = 0;
                            }
                            for plane in 0..bpp {
                                if bp >= buf_end {
                                    break;
                                }
                                let n = planesize.min(buf_end - bp);
                                decodeplane32(row, &data[bp..], n, plane as usize, &lut32);
                                bp += planesize;
                            }
                        }
                    }
                } else if tag == u32::from_le_bytes(*b"PBM ") {
                    if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
                        let mut y = 0usize;
                        while y < height && buf_end > bp {
                            let row = &mut out0[y * linesize..];
                            let n = width.min(buf_end - bp);
                            row[..n].copy_from_slice(&data[bp..bp + n]);
                            bp += width + (width % 2);
                            y += 1;
                        }
                    } else if self.ctx.ham != 0 {
                        let mut y = 0usize;
                        while y < height && buf_end > bp {
                            let mut ham = vec![0u8; planesize * 8];
                            let n = width.min(buf_end - bp);
                            ham[..n].copy_from_slice(&data[bp..bp + n]);
                            bp += width + (width % 2);
                            let row = &mut out0[y * linesize..];
                            decode_ham_plane32(row, &ham, &self.ctx.ham_palbuf, planesize);
                            y += 1;
                        }
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            0x1 => {
                if tag == u32::from_le_bytes(*b"ILBM") || tag == u32::from_le_bytes(*b"ANIM") {
                    let anim = tag == u32::from_le_bytes(*b"ANIM");
                    if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
                        let mut video_pos = 0usize;
                        for y in 0..height {
                            let row = &mut out0[y * linesize..];
                            for b in row.iter_mut().take(width) {
                                *b = 0;
                            }
                            for plane in 0..bpp {
                                decode_byterun(&mut self.ctx.planebuf, planesize, &mut gb);
                                if anim {
                                    let n =
                                        planesize.min(self.ctx.video_size.saturating_sub(video_pos));
                                    if n > 0 {
                                        self.ctx.video[0][video_pos..video_pos + n]
                                            .copy_from_slice(&self.ctx.planebuf[..n]);
                                    }
                                    video_pos += planesize;
                                }
                                decodeplane8(
                                    row,
                                    &self.ctx.planebuf,
                                    planesize,
                                    plane as usize,
                                    &lut8,
                                );
                            }
                        }
                    } else if bits_per_coded <= 8 {
                        for y in 0..height {
                            let row = &mut out0[y * linesize..];
                            for b in self.ctx.mask_buf[..width * 4].iter_mut() {
                                *b = 0;
                            }
                            for plane in 0..bpp {
                                decode_byterun(&mut self.ctx.planebuf, planesize, &mut gb);
                                decodeplane32(
                                    &mut self.ctx.mask_buf,
                                    &self.ctx.planebuf,
                                    planesize,
                                    plane as usize,
                                    &lut32,
                                );
                            }
                            for x in 0..width {
                                let idx = get_u32(&self.ctx.mask_buf, 4 * x) as usize & 255;
                                put_u32(row, 4 * x, self.ctx.mask_palbuf[idx]);
                            }
                        }
                    } else if self.ctx.ham != 0 {
                        let mut video_pos = 0usize;
                        for y in 0..height {
                            let mut ham = vec![0u8; planesize * 8];
                            for plane in 0..bpp {
                                decode_byterun(&mut self.ctx.planebuf, planesize, &mut gb);
                                if anim {
                                    let n =
                                        planesize.min(self.ctx.video_size.saturating_sub(video_pos));
                                    if n > 0 {
                                        self.ctx.video[0][video_pos..video_pos + n]
                                            .copy_from_slice(&self.ctx.planebuf[..n]);
                                    }
                                    video_pos += planesize;
                                }
                                decodeplane8(
                                    &mut ham,
                                    &self.ctx.planebuf,
                                    planesize,
                                    plane as usize,
                                    &lut8,
                                );
                            }
                            let row = &mut out0[y * linesize..];
                            decode_ham_plane32(row, &ham, &self.ctx.ham_palbuf, planesize);
                        }
                    } else {
                        for y in 0..height {
                            let row = &mut out0[y * linesize..];
                            for b in row.iter_mut().take(width * 4) {
                                *b = 0;
                            }
                            for plane in 0..bpp {
                                decode_byterun(&mut self.ctx.planebuf, planesize, &mut gb);
                                decodeplane32(
                                    row,
                                    &self.ctx.planebuf,
                                    planesize,
                                    plane as usize,
                                    &lut32,
                                );
                            }
                        }
                    }
                } else if tag == u32::from_le_bytes(*b"PBM ") {
                    if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
                        for y in 0..height {
                            let row = &mut out0[y * linesize..];
                            decode_byterun(&mut row[..width], width, &mut gb);
                        }
                    } else if self.ctx.ham != 0 {
                        for y in 0..height {
                            let mut ham = vec![0u8; planesize * 8];
                            decode_byterun(&mut ham[..width], width, &mut gb);
                            let row = &mut out0[y * linesize..];
                            decode_ham_plane32(row, &ham, &self.ctx.ham_palbuf, planesize);
                        }
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else if tag == u32::from_le_bytes(*b"DEEP") {
                    if bits_per_pixel == 32 {
                        decode_deep_rle32(
                            &mut out0,
                            &data[bp.min(buf_end)..],
                            width,
                            height,
                            linesize,
                        );
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else if tag == u32::from_le_bytes(*b"ACBM") {
                    if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
                        for b in out0.iter_mut() {
                            *b = 0;
                        }
                        for plane in 0..bpp {
                            let mut y = 0usize;
                            while y < height && bp < buf_end {
                                let row = &mut out0[y * linesize..];
                                let n = planesize.min(buf_end - bp);
                                decodeplane8(row, &data[bp..], n, plane as usize, &lut8);
                                bp += planesize;
                                y += 1;
                            }
                        }
                    } else if self.ctx.ham != 0 {
                        for b in out0.iter_mut() {
                            *b = 0;
                        }
                        for y in 0..height {
                            let mut ham = vec![0u8; planesize * 8];
                            for plane in 0..bpp {
                                let start = bp + (plane as usize * height + y) * planesize;
                                if start >= buf_end {
                                    break;
                                }
                                let n = planesize.min(buf_end - start);
                                decodeplane8(&mut ham, &data[start..], n, plane as usize, &lut8);
                            }
                            let row = &mut out0[y * linesize..];
                            decode_ham_plane32(row, &ham, &self.ctx.ham_palbuf, planesize);
                        }
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            0x2 => {
                if tag == u32::from_le_bytes(*b"ILBM") && pix_fmt == AV_PIX_FMT_PAL8 {
                    for plane in 0..bpp {
                        decode_byterun2(&mut self.ctx.planebuf, height, planesize, &mut gb);
                        for y in 0..height {
                            let row = &mut out0[y * linesize..];
                            let off = planesize * y;
                            decodeplane8(
                                row,
                                &self.ctx.planebuf[off..],
                                planesize,
                                plane as usize,
                                &lut8,
                            );
                        }
                    }
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            0x4 => {
                if tag == u32::from_le_bytes(*b"RGB8") && pix_fmt == AV_PIX_FMT_RGB32 {
                    decode_rgb8(&mut gb, &mut out0, width, height, linesize);
                } else if tag == u32::from_le_bytes(*b"RGBN") && pix_fmt == AV_PIX_FMT_RGB444
                {
                    decode_rgbn(&mut gb, &mut out0, width, height, linesize);
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            0x5 => {
                if tag == u32::from_le_bytes(*b"DEEP") {
                    if bits_per_pixel == 32 {
                        decode_deep_tvdc32(
                            &mut out0,
                            &data[bp.min(buf_end)..],
                            width,
                            height,
                            linesize,
                            &self.ctx.tvdc,
                        );
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            0x300 | 0x301 => {
                decode_short_horizontal_delta(
                    &mut self.ctx.video[0],
                    &data[bp..],
                    width,
                    bpp as usize,
                );
            }
            0x500 | 0x501 => {
                decode_byte_vertical_delta(
                    &mut self.ctx.video[0],
                    &data[bp..],
                    width,
                    self.ctx.is_brush,
                    bpp as usize,
                );
            }
            0x700 | 0x701 => {
                if self.ctx.is_short {
                    decode_short_vertical_delta(
                        &mut self.ctx.video[0],
                        &data[bp..],
                        width,
                        bpp as usize,
                    );
                } else {
                    decode_long_vertical_delta(
                        &mut self.ctx.video[0],
                        &data[bp..],
                        width,
                        bpp as usize,
                    );
                }
            }
            0x800 | 0x801 => {
                if self.ctx.is_short {
                    decode_short_vertical_delta2(
                        &mut self.ctx.video[0],
                        &data[bp..],
                        width,
                        bpp as usize,
                    );
                } else {
                    decode_long_vertical_delta2(
                        &mut self.ctx.video[0],
                        &data[bp..],
                        width,
                        bpp as usize,
                    );
                }
            }
            0x4a00 | 0x4a01 => {
                decode_delta_j(&mut self.ctx.video[0], &data[bp..], width, bpp as usize);
            }
            0x6400 | 0x6401 => {
                if self.ctx.is_interlaced {
                    return Err(AVERROR_INVALIDDATA);
                }
                decode_delta_d(&mut self.ctx.video[0], &data[bp..], width, bpp as usize);
            }
            0x6500 | 0x6501 => {
                if self.ctx.is_interlaced {
                    return Err(AVERROR_INVALIDDATA);
                }
                decode_delta_e(&mut self.ctx.video[0], &data[bp..], width, bpp as usize);
            }
            0x6c00 | 0x6c01 => {
                decode_delta_l(
                    &mut self.ctx.video[0],
                    &data[bp..],
                    width,
                    self.ctx.is_short,
                    bpp as usize,
                );
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        if self.ctx.compression <= 0xff && tag == u32::from_le_bytes(*b"ANIM") {
            let (a, b) = self.ctx.video.split_at_mut(1);
            b[0].copy_from_slice(&a[0]);
        }

        if self.ctx.compression > 0xff {
            if pix_fmt == AV_PIX_FMT_PAL8 || pix_fmt == AV_PIX_FMT_GRAY8 {
                let mut vpos = 0usize;
                for y in 0..height {
                    let row = &mut out0[y * linesize..];
                    for b in row.iter_mut().take(width) {
                        *b = 0;
                    }
                    for plane in 0..bpp {
                        let src = self.ctx.video[0].get(vpos..).unwrap_or(&[]);
                        decodeplane8(row, src, planesize, plane as usize, &lut8);
                        vpos += planesize;
                    }
                }
                if pix_fmt == AV_PIX_FMT_PAL8 {
                    pal1.copy_from_slice(&self.ctx.pal);
                }
            } else if self.ctx.ham != 0 {
                let count = 1usize << self.ctx.ham;
                for v in self.ctx.ham_palbuf[..(1usize << self.ctx.ham) * 2].iter_mut() {
                    *v = 0;
                }
                for i in 0..count {
                    self.ctx.ham_palbuf[i * 2 + 1] = self.ctx.pal[i];
                }
                for i in 0..count {
                    let mut tmp = (i as u32) << (8 - self.ctx.ham);
                    tmp |= tmp >> self.ctx.ham;
                    let j = (i + count) * 2;
                    if j < self.ctx.ham_palbuf.len() {
                        self.ctx.ham_palbuf[j] = 0xFF00_FFFF;
                    }
                    let j = (i + count * 2) * 2;
                    if j < self.ctx.ham_palbuf.len() {
                        self.ctx.ham_palbuf[j] = 0xFFFF_FF00;
                    }
                    let j = (i + count * 3) * 2;
                    if j < self.ctx.ham_palbuf.len() {
                        self.ctx.ham_palbuf[j] = 0xFFFF_00FF;
                    }
                    let j = (i + count) * 2 + 1;
                    if j < self.ctx.ham_palbuf.len() {
                        self.ctx.ham_palbuf[j] = 0xFF00_0000 | tmp << 16;
                    }
                    let j = (i + count * 2) * 2 + 1;
                    if j < self.ctx.ham_palbuf.len() {
                        self.ctx.ham_palbuf[j] = 0xFF00_0000 | tmp;
                    }
                    let j = (i + count * 3) * 2 + 1;
                    if j < self.ctx.ham_palbuf.len() {
                        self.ctx.ham_palbuf[j] = 0xFF00_0000 | tmp << 8;
                    }
                }
                if self.ctx.masking == MASK_HAS_MASK {
                    for i in 0..8 * (1usize << self.ctx.ham) {
                        let src = self.ctx.ham_palbuf.get(i).copied().unwrap_or(0);
                        let j = (1usize << bpp) + i;
                        if j < self.ctx.ham_palbuf.len() {
                            self.ctx.ham_palbuf[j] = src | 0xFF00_0000;
                        }
                    }
                }
                let mut vpos = 0usize;
                for y in 0..height {
                    let mut ham = vec![0u8; planesize * 8];
                    for plane in 0..bpp {
                        let src = self.ctx.video[0].get(vpos..).unwrap_or(&[]);
                        decodeplane8(&mut ham, src, planesize, plane as usize, &lut8);
                        vpos += planesize;
                    }
                    let row = &mut out0[y * linesize..];
                    decode_ham_plane32(row, &ham, &self.ctx.ham_palbuf, planesize);
                }
            } else {
                return Err(AVERROR_INVALIDDATA);
            }

            if !self.ctx.is_brush {
                self.ctx.video.swap(0, 1);
            }
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out0));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            let mut pb = Vec::with_capacity(1024);
            for v in &pal1 {
                pb.extend_from_slice(&v.to_ne_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pb));
        }
        if pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 {
            frame.flags |= rustmpeg_util::frame_flag::KEY;
            frame.pict_type = rustmpeg_util::frame::picture_type::I;
        } else {
            frame.flags &= !rustmpeg_util::frame_flag::KEY;
            frame.pict_type = rustmpeg_util::frame::picture_type::P;
        }
        Ok(frame)
    }
}

impl Decoder for IffDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
        self.bits_per_coded_sample = par.bits_per_coded_sample;
        self.extradata = par.extradata.clone();
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bpc = par.bits_per_coded_sample;
        let tag = par.codec_tag;
        let mut pix_fmt = par.format;
        if bpc <= 8 {
            let palette_size = if par.extradata.len() >= 2 {
                par.extradata.len() as i64
                    - u16::from_be_bytes([par.extradata[0], par.extradata[1]]) as i64
            } else {
                0
            };
            pix_fmt = if bpc < 8 || (par.extradata.len() >= 2 && palette_size != 0) {
                AV_PIX_FMT_PAL8
            } else {
                AV_PIX_FMT_GRAY8
            };
        } else if bpc <= 32 {
            if tag == u32::from_le_bytes(*b"RGB8") {
                pix_fmt = AV_PIX_FMT_RGB32;
            } else if tag == u32::from_le_bytes(*b"RGBN") {
                pix_fmt = AV_PIX_FMT_RGB444;
            } else if tag != u32::from_le_bytes(*b"DEEP") {
                if bpc == 24 {
                    pix_fmt = AV_PIX_FMT_0BGR32;
                } else if bpc == 32 {
                    pix_fmt = AV_PIX_FMT_BGR32;
                } else {
                    return Err(AVERROR_PATCHWELCOME);
                }
            }
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pix_fmt = pix_fmt;
        self.ctx.planesize = (((self.width + 15) & !15) >> 3) as usize;
        self.ctx.planebuf = vec![0u8; self.ctx.planesize * self.height as usize];
        self.ctx.ham_buf = vec![0u8; self.ctx.planesize * 8];
        self.ctx.mask_buf = vec![0u8; self.ctx.planesize * 32];
        self.ctx.bpp = bpc as u32;
        if tag == u32::from_le_bytes(*b"ANIM") {
            self.ctx.video_size =
                (((self.width + 1) & !1) * self.height) as usize * self.ctx.bpp as usize;
            if self.ctx.video_size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.ctx.video[0] = vec![0u8; self.ctx.video_size];
            self.ctx.video[1] = vec![0u8; self.ctx.video_size];
        }
        let extra = self.extradata.clone();
        self.extract_header(&extra, self.width, self.height)?;
        self.queue.clear();
        self.flushed = false;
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
                let frame = self.decode_frame_inner(pkt)?;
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
        self.ctx.init = false;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_IFF_ILBM
    }

    fn name(&self) -> &'static str {
        "iff"
    }
}

/// `av_get_bits_per_pixel` for a pixel format.
fn av_get_bits_per_pixel(fmt: i32) -> u32 {
    match rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get(fmt) {
        Some(desc) => {
            let log2_pixels = desc.log2_chroma_w + desc.log2_chroma_h;
            let mut bits = 0i32;
            for c in 0..desc.nb_components as usize {
                let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
                bits += desc.comp[c].depth << s;
            }
            (bits >> log2_pixels) as u32
        }
        None => 0,
    }
}


