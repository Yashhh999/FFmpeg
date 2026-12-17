//! OpenEXR image decoder - port of `libavcodec/exr.c` together with
//! `libavcodec/exrdsp.c` (`predictor`/`reorder_pixels`), the
//! `libavutil/half2float.c` + `libavutil/float2half.c` conversion tables and
//! the `ff_zigzag_direct` table from `libavcodec/mathtables.c` (used by the
//! DWA path).
//!
//! ## Supported
//! * Header attributes: `channels` (chlist, HALF/FLOAT/UINT pixel types),
//!   `dataWindow`, `displayWindow`, `lineOrder`, `pixelAspectRatio`,
//!   `compression`, `tiles` (tiledesc), `writer`, `framesPerSecond`,
//!   `chunkCount`, `type`, `preview`; every unknown attribute is skipped like
//!   upstream, and the layer/part selection logic of the `layer`/`part`
//!   options is ported (the options themselves are not exposed, so the
//!   defaults `layer=""`, `part=0` apply).
//! * Compression: NONE, RLE, ZIPS (ZIP1), ZIP (ZIP16), PIZ, PXR24, B44,
//!   B44A, DWAA, DWAB.
//! * Pixel formats, exactly as upstream selects them: HALF -> GBRPF16 /
//!   GBRAPF16 / GRAYF16 / YAF16, FLOAT -> GBRPF32 / GBRAPF32 / GRAYF32 /
//!   YAF32, UINT -> RGB48 / RGBA64 / GRAY16 / YA16. Channel order is
//!   remapped to the plane order of the FFmpeg pixel format descriptor.
//! * Scanline and tiled images, multipart files (part selection), display
//!   windows that differ from the data window (including data outside the
//!   display window), and upstream's "recreate invalid scanline offset
//!   table" fallback.
//!
//! ## Unsupported (rejected with `AVERROR_PATCHWELCOME`)
//! * Version != 2, deep data, tile level modes other than full-resolution
//!   tiles, channel subsampling != 1x1, tile level modes/rounding that are
//!   unknown, uncommon channel combinations (upstream rejects them too).
//!
//! ## Not represented in this crate's `AVFrame`
//! `frame->metadata` (writer and other string attributes), `color_trc` and
//! `alpha_mode` have no field in `rustmpeg-util`'s `AVFrame`; the sample
//! aspect ratio is parsed but also has no field. They never affect pixels.
//!
//! ## Deviations forced by memory safety
//! Every buffer access is bounds-checked; malformed input yields an error
//! (or a zero sample) instead of the out-of-bounds access the C code could
//! perform. PIZ's uninitialised tail of the temporary buffer is zeroed here
//! instead of being read as garbage.
//!
//! ## Known differences
//! * `float2half` is the portable table implementation of
//!   `libavutil/float2half.c` (truncating). Builds with `HAVE_FAST_FLOAT16`
//!   use the native `_Float16` conversion (round-to-nearest), so DWA HALF
//!   output can differ by one ulp from such binaries. `half2float` is
//!   bit-exact for all 65536 inputs.
//! * The GBRAP F16/F32 descriptors in `rustmpeg-util` lack the FLOAT flag,
//!   so the output branch is selected from the EXR pixel type instead
//!   (identical decision for every format this decoder produces).
//! * Frame rows are tightly packed (no stride padding); trailing zero
//!   fills are clamped to the row where upstream would write into padding.

#![allow(clippy::too_many_arguments)]

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EXR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixdesc_data::PixDesc;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_pix_fmt_count_planes, av_pix_fmt_desc_get, av_image_fill_linesizes,
    av_image_fill_plane_sizes, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Pixel formats referenced by exr.c whose constants are not declared in
// `rustmpeg-util`'s pixfmt module (upstream AVPixelFormat enum integers,
// little-endian host values of the native-endian aliases).
// ---------------------------------------------------------------------------
const AV_PIX_FMT_GBRPF16LE: i32 = 244;
const AV_PIX_FMT_GBRAPF16LE: i32 = 246;
const AV_PIX_FMT_GRAYF16LE: i32 = 248;
const AV_PIX_FMT_YAF16LE: i32 = 255;
const AV_PIX_FMT_YAF32LE: i32 = 253;
const AV_PIX_FMT_GBRPF32LE: i32 = 175;
const AV_PIX_FMT_GBRAPF32LE: i32 = 177;
const AV_PIX_FMT_GRAYF32LE: i32 = 183;
const AV_PIX_FMT_RGBA64LE: i32 = 105;

// ---------------------------------------------------------------------------
// Header constants (exr.c)
// ---------------------------------------------------------------------------
const EXR_MAGIC: u32 = 20000630; // 0x01312f76 little-endian, "76 2f 31 01"

const EXR_RAW: i32 = 0;
const EXR_RLE: i32 = 1;
const EXR_ZIP1: i32 = 2;
const EXR_ZIP16: i32 = 3;
const EXR_PIZ: i32 = 4;
const EXR_PXR24: i32 = 5;
const EXR_B44: i32 = 6;
const EXR_B44A: i32 = 7;
const EXR_DWAA: i32 = 8;
const EXR_DWAB: i32 = 9;
const EXR_UNKN: i32 = 10;

const EXR_UINT: i32 = 0;
const EXR_HALF: i32 = 1;
const EXR_FLOAT: i32 = 2;
const EXR_UNKNOWN: i32 = 3;

// Tile level/rounding enum values (exr.c). Only the UNKNOWN bounds are
// compared; the others document the on-disk values.
#[allow(dead_code)]
const EXR_TILE_LEVEL_ONE: i32 = 0;
#[allow(dead_code)]
const EXR_TILE_LEVEL_MIPMAP: i32 = 1;
#[allow(dead_code)]
const EXR_TILE_LEVEL_RIPMAP: i32 = 2;
const EXR_TILE_LEVEL_UNKNOWN: i32 = 3;

#[allow(dead_code)]
const EXR_TILE_ROUND_UP: i32 = 0;
#[allow(dead_code)]
const EXR_TILE_ROUND_DOWN: i32 = 1;
const EXR_TILE_ROUND_UNKNOWN: i32 = 2;

#[derive(Clone, Copy, Default)]
struct ExrChannel {
    pixel_type: i32,
}

#[derive(Clone, Copy, Default)]
struct ExrTileAttribute {
    x_size: i32,
    y_size: i32,
    level_mode: i32,
    level_round: i32,
}

// ---------------------------------------------------------------------------
// Small byte helpers (bytestream2 / AV_RL* / AV_WN* semantics)
// ---------------------------------------------------------------------------

#[inline]
fn get_u8(b: &[u8], i: usize) -> u8 {
    b.get(i).copied().unwrap_or(0)
}

#[inline]
fn get_u16le(b: &[u8], i: usize) -> u16 {
    match (b.get(i), b.get(i + 1)) {
        (Some(&a), Some(&c)) => u16::from_le_bytes([a, c]),
        _ => 0,
    }
}

#[inline]
fn get_u24le(b: &[u8], i: usize) -> u32 {
    (get_u16le(b, i) as u32) | ((get_u8(b, i + 2) as u32) << 16)
}

#[inline]
fn get_u32le(b: &[u8], i: usize) -> u32 {
    match (b.get(i), b.get(i + 1), b.get(i + 2), b.get(i + 3)) {
        (Some(&a), Some(&c), Some(&d), Some(&e)) => u32::from_le_bytes([a, c, d, e]),
        _ => 0,
    }
}

#[inline]
fn get_u64le(b: &[u8], i: usize) -> u64 {
    (get_u32le(b, i) as u64) | ((get_u32le(b, i + 4) as u64) << 32)
}

#[inline]
fn put_u16le(b: &mut [u8], i: usize, v: u16) {
    let bytes = v.to_le_bytes();
    if i + 1 < b.len() {
        b[i] = bytes[0];
        b[i + 1] = bytes[1];
    }
}

#[inline]
fn put_u32le(b: &mut [u8], i: usize, v: u32) {
    let bytes = v.to_le_bytes();
    if i + 3 < b.len() {
        b[i..i + 4].copy_from_slice(&bytes);
    }
}

#[inline]
fn put_u64le(b: &mut [u8], i: usize, v: u64) {
    put_u32le(b, i, v as u32);
    put_u32le(b, i + 4, (v >> 32) as u32);
}

/// `GetByteContext` with the bytestream2 clamping semantics: reads past the
/// end return 0 and leave the cursor at the end; `pos` may temporarily sit
/// past the end exactly like C's raw pointer arithmetic (strcmp walks).
#[derive(Clone)]
struct ByteCtx<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCtx<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn peek_byte(&self) -> u8 {
        get_u8(self.buf, self.pos)
    }

    fn get_byte(&mut self) -> u8 {
        if self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            b
        } else {
            self.pos = self.buf.len();
            0
        }
    }

    fn skip(&mut self, size: usize) {
        if self.pos < self.buf.len() {
            self.pos = self.pos.saturating_add(size).min(self.buf.len());
        } else {
            self.pos = self.buf.len();
        }
    }

    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = get_u16le(self.buf, self.pos);
        self.pos += 2;
        v
    }

    fn get_le24(&mut self) -> u32 {
        if self.bytes_left() < 3 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = get_u24le(self.buf, self.pos);
        self.pos += 3;
        v
    }

    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = get_u32le(self.buf, self.pos);
        self.pos += 4;
        v
    }

    fn peek_le64(&self) -> u64 {
        if self.bytes_left() < 8 {
            0
        } else {
            get_u64le(self.buf, self.pos)
        }
    }

    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

// ---------------------------------------------------------------------------
// C-string helpers (strcmp / strncmp / av_strcasecmp over a byte buffer)
// ---------------------------------------------------------------------------

fn c_str_at(buf: &[u8], pos: usize) -> &[u8] {
    if pos >= buf.len() {
        return &[];
    }
    let mut end = pos;
    while end < buf.len() && buf[end] != 0 {
        end += 1;
    }
    &buf[pos..end]
}

fn c_str_eq(buf: &[u8], pos: usize, s: &str) -> bool {
    c_str_at(buf, pos) == s.as_bytes()
}

fn av_strcasecmp(a: &[u8], b: &str) -> bool {
    let bb = b.as_bytes();
    let mut i = 0usize;
    loop {
        let ca = a.get(i).copied().unwrap_or(0);
        let cb = bb.get(i).copied().unwrap_or(0);
        if ca == 0 || cb == 0 {
            return ca == cb;
        }
        if ca.to_ascii_uppercase() != cb.to_ascii_uppercase() {
            return false;
        }
        i += 1;
    }
}

/// C `strncmp`: stops at the first NUL in either string.
fn c_strncmp(a: &[u8], b: &[u8], n: usize) -> i32 {
    for i in 0..n {
        let ca = a.get(i).copied().unwrap_or(0);
        let cb = b.get(i).copied().unwrap_or(0);
        if ca != cb {
            return ca as i32 - cb as i32;
        }
        if ca == 0 {
            return 0;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// exrdsp.c
// ---------------------------------------------------------------------------

fn reorder_pixels(dst: &mut [u8], src: &[u8], size: usize) {
    let half_size = size / 2;
    for i in 0..half_size {
        dst[2 * i] = get_u8(src, i);
        dst[2 * i + 1] = get_u8(src, half_size + i);
    }
}

fn predictor_scalar(src: &mut [u8]) {
    // Unrolled: `src[i + 1] += src[i] - 128;`
    let mut size = src.len();
    if size < 2 {
        return;
    }
    let mut off = 0usize;
    if size & 1 == 0 {
        src[1] = src[1].wrapping_add(src[0] ^ 0x80);
        off = 1;
        size -= 1;
    }
    let mut i = 1usize;
    while i < size {
        let idx = off + i;
        let a = get_u8(src, idx).wrapping_add(get_u8(src, idx - 1));
        if let Some(s) = src.get_mut(idx) {
            *s = a;
        }
        if let Some(s) = src.get_mut(idx + 1) {
            *s = s.wrapping_add(a);
        }
        if let Some(s) = src.get_mut(idx) {
            *s ^= 0x80;
        }
        i += 2;
    }
}

// ---------------------------------------------------------------------------
// half2float / float2half tables (libavutil)
// ---------------------------------------------------------------------------

struct Half2FloatTables {
    mantissatable: [u32; 3072],
    exponenttable: [u32; 64],
    offsettable: [u16; 64],
}

pub(crate) struct Float2HalfTables {
    basetable: [u16; 512],
    shifttable: [u8; 512],
}

fn convertmantissa(i: u32) -> u32 {
    let mut m = (i << 13) as i32;
    let mut e: i32 = 0;
    while m & 0x0080_0000 == 0 {
        e -= 0x0080_0000;
        m <<= 1;
    }
    m &= !0x0080_0000;
    e += 0x3880_0000;
    (m | e) as u32
}

fn init_half2float_tables() -> Half2FloatTables {
    let mut t = Half2FloatTables {
        mantissatable: [0; 3072],
        exponenttable: [0; 64],
        offsettable: [0; 64],
    };
    t.mantissatable[0] = 0;
    for i in 1..1024usize {
        t.mantissatable[i] = convertmantissa(i as u32);
    }
    for i in 1024..2048usize {
        t.mantissatable[i] = 0x3800_0000u32.wrapping_add(((i - 1024) as u32) << 13);
    }
    for i in 2048..3072usize {
        t.mantissatable[i] = t.mantissatable[i - 1024] | 0x40_0000;
    }
    t.mantissatable[2048] = t.mantissatable[1024];

    t.exponenttable[0] = 0;
    for i in 1..31usize {
        t.exponenttable[i] = (i as u32) << 23;
    }
    for i in 33..63usize {
        t.exponenttable[i] = 0x8000_0000u32.wrapping_add(((i - 32) as u32) << 23);
    }
    t.exponenttable[31] = 0x4780_0000;
    t.exponenttable[32] = 0x8000_0000;
    t.exponenttable[63] = 0xC780_0000;

    t.offsettable[0] = 0;
    for i in 1..64usize {
        t.offsettable[i] = 1024;
    }
    t.offsettable[31] = 2048;
    t.offsettable[32] = 0;
    t.offsettable[63] = 2048;
    t
}

fn init_float2half_tables() -> Float2HalfTables {
    let mut t = Float2HalfTables {
        basetable: [0; 512],
        shifttable: [0; 512],
    };
    for i in 0..256usize {
        let e = i as i32 - 127;
        if e < -24 {
            t.basetable[i] = 0x0000;
            t.basetable[i | 0x100] = 0x8000;
            t.shifttable[i] = 24;
            t.shifttable[i | 0x100] = 24;
        } else if e < -14 {
            t.basetable[i] = 0x0400 >> (-e - 14);
            t.basetable[i | 0x100] = (0x0400 >> (-e - 14)) | 0x8000;
            t.shifttable[i] = (-e - 1) as u8;
            t.shifttable[i | 0x100] = (-e - 1) as u8;
        } else if e <= 15 {
            t.basetable[i] = ((e + 15) << 10) as u16;
            t.basetable[i | 0x100] = (((e + 15) << 10) | 0x8000) as u16;
            t.shifttable[i] = 13;
            t.shifttable[i | 0x100] = 13;
        } else if e < 128 {
            t.basetable[i] = 0x7C00;
            t.basetable[i | 0x100] = 0xFC00;
            t.shifttable[i] = 24;
            t.shifttable[i | 0x100] = 24;
        } else {
            t.basetable[i] = 0x7C00;
            t.basetable[i | 0x100] = 0xFC00;
            t.shifttable[i] = 13;
            t.shifttable[i | 0x100] = 13;
        }
    }
    t
}

fn h2f_tables() -> &'static Half2FloatTables {
    static TABLES: OnceLock<Half2FloatTables> = OnceLock::new();
    TABLES.get_or_init(init_half2float_tables)
}

pub(crate) fn f2h_tables() -> &'static Float2HalfTables {
    static TABLES: OnceLock<Float2HalfTables> = OnceLock::new();
    TABLES.get_or_init(init_float2half_tables)
}

fn half2float(h: u16, t: &Half2FloatTables) -> u32 {
    let idx = t.offsettable[(h >> 10) as usize] as usize + (h & 0x3ff) as usize;
    t.mantissatable[idx].wrapping_add(t.exponenttable[(h >> 10) as usize])
}

pub(crate) fn float2half(f: u32, t: &Float2HalfTables) -> u16 {
    let idx = ((f >> 23) & 0x1ff) as usize;
    t.basetable[idx].wrapping_add(((f & 0x007f_ffff) >> t.shifttable[idx]) as u16)
}

// ---------------------------------------------------------------------------
// ff_zigzag_direct (libavcodec/mathtables.c)
// ---------------------------------------------------------------------------
const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// ---------------------------------------------------------------------------
// RLE
// ---------------------------------------------------------------------------

fn rle(dst: &mut [u8], src: &[u8], compressed_size: usize, uncompressed_size: usize) -> Result<(), i32> {
    let mut d = 0usize;
    let mut s = 0usize;
    let mut ssize: i64 = compressed_size as i64;
    let mut dsize: i64 = uncompressed_size as i64;

    while ssize > 0 {
        let count = get_u8(src, s) as i8 as i32;
        s += 1;
        if count < 0 {
            let count = -count;
            dsize -= count as i64;
            ssize -= count as i64 + 1;
            if dsize < 0 || ssize < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..count {
                if s >= src.len() || d >= dst.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                dst[d] = src[s];
                d += 1;
                s += 1;
            }
        } else {
            let count = count + 1;
            dsize -= count as i64;
            ssize -= 2;
            if dsize < 0 || ssize < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let v = get_u8(src, s);
            for _ in 0..count {
                if d >= dst.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                dst[d] = v;
                d += 1;
            }
            s += 1;
        }
    }

    if d != uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ZIP
// ---------------------------------------------------------------------------

fn zip_uncompress(src: &[u8], uncompressed_size: usize) -> Result<Vec<u8>, i32> {
    let mut tmp = inflate_zlib(src).map_err(|_| AVERROR_INVALIDDATA)?;
    if tmp.len() != uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }
    predictor_scalar(&mut tmp);
    let mut out = vec![0u8; uncompressed_size];
    reorder_pixels(&mut out, &tmp, uncompressed_size);
    Ok(out)
}

// ---------------------------------------------------------------------------
// PIZ (Huffman + wavelet)
// ---------------------------------------------------------------------------

const USHORT_RANGE: usize = 1 << 16;
const BITMAP_SIZE: usize = 1 << 13;
const HUF_ENCBITS: usize = 16;
const HUF_ENCSIZE: usize = (1 << HUF_ENCBITS) + 1;
const SHORT_ZEROCODE_RUN: u64 = 59;
const LONG_ZEROCODE_RUN: u64 = 63;
const SHORTEST_LONG_RUN: i64 = (2 + LONG_ZEROCODE_RUN - SHORT_ZEROCODE_RUN) as i64;

fn huf_canonical_code_table(freq: &mut [u64; HUF_ENCSIZE]) {
    let mut n = [0u64; 59];

    for &f in freq.iter() {
        // Upstream indexes n[freq[i]] with a 59-entry array; lengths > 58 can
        // only appear for malformed tables (UB in C). Clamp instead of panic.
        let idx = (f as usize).min(58);
        n[idx] += 1;
    }

    let mut c: u64 = 0;
    for i in (1..=58usize).rev() {
        let nc = (c + n[i]) >> 1;
        n[i] = c;
        c = nc;
    }

    for f in freq.iter_mut() {
        let l = *f;
        if l > 0 {
            let idx = (l as usize).min(58);
            *f = l | (n[idx] << 6);
            n[idx] += 1;
        }
    }
}

fn huf_unpack_enc_table(gb: &mut ByteCtx, im: i32, i_m: i32, freq: &mut [u64; HUF_ENCSIZE]) -> Result<(), i32> {
    // init_get_bits8 rejects byte sizes above INT_MAX/8.
    if gb.bytes_left() > (i32::MAX as usize) / 8 {
        return Err(-22);
    }
    let mut gbit = GetBitContext::init_get_bits(&gb.buf[gb.pos.min(gb.buf.len())..]);

    let mut im = im as i64;
    let i_m = i_m as i64;
    while im <= i_m {
        if gbit.bits_left() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let l = gbit.get_bits(6) as u64;
        if im >= 0 && (im as usize) < HUF_ENCSIZE {
            freq[im as usize] = l;
        }

        if l == LONG_ZEROCODE_RUN {
            let zerun = gbit.get_bits(8) as i64 + SHORTEST_LONG_RUN;
            if im + zerun > i_m + 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut zerun = zerun;
            while zerun > 0 {
                if im >= 0 && (im as usize) < HUF_ENCSIZE {
                    freq[im as usize] = 0;
                }
                im += 1;
                zerun -= 1;
            }
            im -= 1;
        } else if l >= SHORT_ZEROCODE_RUN {
            let zerun = l as i64 - SHORT_ZEROCODE_RUN as i64 + 2;
            if im + zerun > i_m + 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut zerun = zerun;
            while zerun > 0 {
                if im >= 0 && (im as usize) < HUF_ENCSIZE {
                    freq[im as usize] = 0;
                }
                im += 1;
                zerun -= 1;
            }
            im -= 1;
        }
        im += 1;
    }

    let consumed = ((gbit.get_bits_count() + 7) / 8) as usize;
    gb.skip(consumed);
    huf_canonical_code_table(freq);
    Ok(())
}

struct HuffEntry {
    len: u8,
    sym: i32,
    code: u32,
}

fn huf_build_dec_table(freq: &[u64; HUF_ENCSIZE], im: i32, i_m: i32) -> Result<(VlcTable, i32), i32> {
    let mut he: Vec<HuffEntry> = Vec::with_capacity(HUF_ENCSIZE);
    let mut run_sym: i32 = -1;

    let mut i = im;
    while i < i_m {
        let f = freq[i as usize];
        let len = (f & 63) as u8;
        let code = (f >> 6) as u32;
        if len > 32 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if len > 0 {
            he.push(HuffEntry { len, sym: i, code });
        } else {
            run_sym = i;
        }
        i += 1;
    }

    if im > 0 {
        run_sym = 0;
    } else if i_m < 65535 {
        run_sym = 65535;
    }

    if run_sym == -1 {
        return Err(AVERROR_PATCHWELCOME);
    }

    {
        let f = freq[i_m as usize];
        let len = (f & 63) as u8;
        if len > 32 {
            return Err(AVERROR_PATCHWELCOME);
        }
        he.push(HuffEntry {
            len,
            sym: run_sym,
            code: (f >> 6) as u32,
        });
    }

    let bits: Vec<u8> = he.iter().map(|e| e.len).collect();
    let codes: Vec<u32> = he.iter().map(|e| e.code).collect();
    let syms: Vec<i32> = he.iter().map(|e| e.sym).collect();
    let vlc = VlcTable::init_sparse(12, &bits, &codes, Some(&syms))?;
    Ok((vlc, run_sym))
}

fn huf_decode(
    vlc: &VlcTable,
    gb: &ByteCtx,
    nbits: i32,
    run_sym: i32,
    no: usize,
    out: &mut [u16],
) -> Result<(), i32> {
    let mut gbit = GetBitContext::init_get_bits(&gb.buf[gb.pos.min(gb.buf.len())..]);
    let start = gbit.get_bits_count();
    let mut oe = 0usize;

    while (nbits - (gbit.get_bits_count() - start)) > 0 && oe < no {
        let x = vlc.get_vlc2(&mut gbit, 3) as u16;

        if x as i32 == run_sym {
            let run = gbit.get_bits(8) as usize;
            if oe == 0 || oe + run > no {
                return Err(AVERROR_INVALIDDATA);
            }
            let fill = out[oe - 1];
            for _ in 0..run {
                if oe < out.len() {
                    out[oe] = fill;
                }
                oe += 1;
            }
        } else {
            if oe < out.len() {
                out[oe] = x;
            }
            oe += 1;
        }
    }

    Ok(())
}

fn huf_uncompress(gb: &mut ByteCtx, dst: &mut [u16], dst_size: usize) -> Result<(), i32> {
    let im = gb.get_le32() as i32;
    let i_m = gb.get_le32() as i32;
    gb.skip(4);
    let nbits = gb.get_le32();
    if im < 0 || im as usize >= HUF_ENCSIZE || i_m < 0 || i_m as usize >= HUF_ENCSIZE {
        return Err(AVERROR_INVALIDDATA);
    }

    gb.skip(4);

    let mut freq = [0u64; HUF_ENCSIZE];
    huf_unpack_enc_table(gb, im, i_m, &mut freq)?;

    if nbits > 8 * gb.bytes_left() as u32 {
        return Err(AVERROR_INVALIDDATA);
    }

    let (vlc, run_sym) = huf_build_dec_table(&freq, im, i_m)?;
    huf_decode(&vlc, gb, nbits as i32, run_sym, dst_size, dst)
}

fn reverse_lut(bitmap: &[u8], lut: &mut [u16]) -> u16 {
    let mut k = 0usize;
    for i in 0..USHORT_RANGE {
        if i == 0 || (get_u8(bitmap, i >> 3) & (1 << (i & 7))) != 0 {
            if k < lut.len() {
                lut[k] = i as u16;
            }
            k += 1;
        }
    }
    let maxval = k.wrapping_sub(1) as u16;
    let skip = k.min(lut.len());
    for slot in lut.iter_mut().skip(skip) {
        *slot = 0;
    }
    maxval
}

fn apply_lut(lut: &[u16], dst: &mut [u16]) {
    for v in dst.iter_mut() {
        *v = lut.get(*v as usize).copied().unwrap_or(0);
    }
}

#[inline]
fn get16(d: &[u16], i: i64) -> u16 {
    if i >= 0 {
        d.get(i as usize).copied().unwrap_or(0)
    } else {
        0
    }
}

#[inline]
fn set16(d: &mut [u16], i: i64, v: u16) {
    if i >= 0 {
        if let Some(s) = d.get_mut(i as usize) {
            *s = v;
        }
    }
}

fn wdec14(l: u16, h: u16) -> (u16, u16) {
    let ls = l as i16 as i32;
    let hs = h as i16 as i32;
    let hi = hs;
    let ai = ls + (hi & 1) + (hi >> 1);
    let a = ai as i16 as u16;
    let b = (ai - hi) as i16 as u16;
    (a, b)
}

const NBITS: i32 = 16;
const A_OFFSET: i32 = 1 << (NBITS - 1);
const MOD_MASK: i32 = (1 << NBITS) - 1;

fn wdec16(l: u16, h: u16) -> (u16, u16) {
    let m = l as i32;
    let d = h as i32;
    let bb = (m - (d >> 1)) & MOD_MASK;
    let aa = (d + bb - A_OFFSET) & MOD_MASK;
    (aa as u16, bb as u16)
}

fn wav_decode(data: &mut [u16], base: usize, nx: i64, ox: i64, ny: i64, oy: i64, mx: u16) {
    let w14 = mx < (1 << 14);
    let n = if nx > ny { ny } else { nx };
    let mut p: i64 = 1;
    while p <= n {
        p <<= 1;
    }
    p >>= 1;
    let mut p2 = p;
    p >>= 1;

    while p >= 1 {
        let oy1 = oy * p;
        let oy2 = oy * p2;
        let ox1 = ox * p;
        let ox2 = ox * p2;

        let mut py: i64 = 0;
        let ey = oy * (ny - p2);
        while py <= ey {
            let mut px: i64 = py;
            let ex = py + ox * (nx - p2);
            while px <= ex {
                let p00 = base as i64 + px;
                let p01 = p00 + ox1;
                let p10 = p00 + oy1;
                let p11 = p10 + ox1;
                if w14 {
                    let (i00, i10) = wdec14(get16(data, p00), get16(data, p10));
                    let (i01, i11) = wdec14(get16(data, p01), get16(data, p11));
                    let (a, b) = wdec14(i00, i01);
                    set16(data, p00, a);
                    set16(data, p01, b);
                    let (a, b) = wdec14(i10, i11);
                    set16(data, p10, a);
                    set16(data, p11, b);
                } else {
                    let (i00, i10) = wdec16(get16(data, p00), get16(data, p10));
                    let (i01, i11) = wdec16(get16(data, p01), get16(data, p11));
                    let (a, b) = wdec16(i00, i01);
                    set16(data, p00, a);
                    set16(data, p01, b);
                    let (a, b) = wdec16(i10, i11);
                    set16(data, p10, a);
                    set16(data, p11, b);
                }
                px += ox2;
            }

            if nx & p != 0 {
                let p00 = base as i64 + px;
                let p10 = p00 + oy1;
                if w14 {
                    let (a, b) = wdec14(get16(data, p00), get16(data, p10));
                    set16(data, p00, a);
                    set16(data, p10, b);
                } else {
                    let (a, b) = wdec16(get16(data, p00), get16(data, p10));
                    set16(data, p00, a);
                    set16(data, p10, b);
                }
            }
            py += oy2;
        }

        if ny & p != 0 {
            let mut px = py;
            let ex = py + ox * (nx - p2);
            while px <= ex {
                let p00 = base as i64 + px;
                let p01 = p00 + ox1;
                if w14 {
                    let (a, b) = wdec14(get16(data, p00), get16(data, p01));
                    set16(data, p00, a);
                    set16(data, p01, b);
                } else {
                    let (a, b) = wdec16(get16(data, p00), get16(data, p01));
                    set16(data, p00, a);
                    set16(data, p01, b);
                }
                px += ox2;
            }
        }

        p2 = p;
        p >>= 1;
    }
}

fn piz_uncompress(
    channels: &[ExrChannel],
    xsize: usize,
    ysize: usize,
    src: &[u8],
    dsize: usize,
) -> Result<Vec<u8>, i32> {
    let mut gb = ByteCtx::new(src);
    let min_non_zero = gb.get_le16() as usize;
    let max_non_zero = gb.get_le16() as usize;

    if max_non_zero >= BITMAP_SIZE {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut bitmap = vec![0u8; BITMAP_SIZE];
    bitmap[..min_non_zero.min(BITMAP_SIZE)].fill(0);
    if min_non_zero <= max_non_zero {
        let mut chunk = vec![0u8; max_non_zero - min_non_zero + 1];
        gb.get_buffer(&mut chunk);
        bitmap[min_non_zero..=max_non_zero].copy_from_slice(&chunk);
    }
    bitmap[max_non_zero + 1..].fill(0);

    if gb.bytes_left() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut lut = vec![0u16; USHORT_RANGE];
    let maxval = reverse_lut(&bitmap, &mut lut);

    gb.skip(4);
    let mut tmp = vec![0u16; dsize / 2];
    huf_uncompress(&mut gb, &mut tmp, dsize / 2)?;

    let mut ptr = 0usize;
    for ch in channels {
        let pixel_half_size = if ch.pixel_type == EXR_HALF { 1usize } else { 2usize };
        for j in 0..pixel_half_size {
            wav_decode(
                &mut tmp,
                ptr + j,
                xsize as i64,
                pixel_half_size as i64,
                ysize as i64,
                (xsize * pixel_half_size) as i64,
                maxval,
            );
        }
        ptr += xsize * ysize * pixel_half_size;
    }

    apply_lut(&lut, &mut tmp);

    let mut out = vec![0u8; dsize];
    let mut o = 0usize; // u16 index
    for i in 0..ysize {
        let mut tmp_offset = 0usize;
        for ch in channels {
            let pixel_half_size = if ch.pixel_type == EXR_HALF { 1usize } else { 2usize };
            let base = tmp_offset * xsize * ysize + i * xsize * pixel_half_size;
            for k in 0..xsize * pixel_half_size {
                let v = tmp.get(base + k).copied().unwrap_or(0);
                if o * 2 + 1 < out.len() {
                    out[o * 2] = v as u8;
                    out[o * 2 + 1] = (v >> 8) as u8;
                }
                o += 1;
            }
            tmp_offset += pixel_half_size;
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// PXR24
// ---------------------------------------------------------------------------

fn pxr24_uncompress(
    channels: &[ExrChannel],
    xsize: usize,
    ysize: usize,
    src: &[u8],
    uncompressed_size: usize,
) -> Result<Vec<u8>, i32> {
    let mut expected_len: usize = 0;
    for ch in channels {
        expected_len = expected_len.saturating_add(match ch.pixel_type {
            EXR_FLOAT => xsize * ysize * 3,
            EXR_HALF => xsize * ysize * 2,
            _ => xsize * ysize * 4,
        });
    }

    let tmp = inflate_zlib(src).map_err(|_| AVERROR_INVALIDDATA)?;
    if tmp.len() != expected_len {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut out = vec![0u8; uncompressed_size];
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;

    for _i in 0..ysize {
        for ch in channels {
            let mut pixel: u32 = 0;
            match ch.pixel_type {
                EXR_FLOAT => {
                    for j in 0..xsize {
                        let p0 = get_u8(&tmp, in_pos + j) as u32;
                        let p1 = get_u8(&tmp, in_pos + xsize + j) as u32;
                        let p2 = get_u8(&tmp, in_pos + 2 * xsize + j) as u32;
                        let diff = (p0 << 24) | (p1 << 16) | (p2 << 8);
                        pixel = pixel.wrapping_add(diff);
                        put_u32le(&mut out, out_pos, pixel);
                        out_pos += 4;
                    }
                    in_pos += 3 * xsize;
                }
                EXR_HALF => {
                    for j in 0..xsize {
                        let p0 = get_u8(&tmp, in_pos + j) as u32;
                        let p1 = get_u8(&tmp, in_pos + xsize + j) as u32;
                        let diff = (p0 << 8) | p1;
                        pixel = pixel.wrapping_add(diff);
                        put_u16le(&mut out, out_pos, pixel as u16);
                        out_pos += 2;
                    }
                    in_pos += 2 * xsize;
                }
                EXR_UINT => {
                    for j in 0..xsize {
                        let p0 = get_u8(&tmp, in_pos + j) as u32;
                        let p1 = get_u8(&tmp, in_pos + xsize + j) as u32;
                        let p2 = get_u8(&tmp, in_pos + 2 * xsize + j) as u32;
                        let p3 = get_u8(&tmp, in_pos + 3 * xsize + j) as u32;
                        let diff = (p0 << 24) | (p1 << 16) | (p2 << 8) | p3;
                        pixel = pixel.wrapping_add(diff);
                        put_u32le(&mut out, out_pos, pixel);
                        out_pos += 4;
                    }
                    in_pos += 4 * xsize;
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// B44 / B44A
// ---------------------------------------------------------------------------

fn unpack_14(b: &[u8], s: &mut [u16; 16]) {
    let shift = ((get_u8(b, 2) >> 2) & 15) as u32;
    let bias = 0x20u16.wrapping_shl(shift);
    let sh = |v: u16| -> u16 { v.wrapping_shl(shift) };

    s[0] = ((get_u8(b, 0) as u16) << 8) | get_u8(b, 1) as u16;

    s[4] = s[0].wrapping_add(sh((((get_u8(b, 2) as u16) << 4) | (get_u8(b, 3) as u16 >> 4)) & 0x3f)).wrapping_sub(bias);
    s[8] = s[4].wrapping_add(sh((((get_u8(b, 3) as u16) << 2) | (get_u8(b, 4) as u16 >> 6)) & 0x3f)).wrapping_sub(bias);
    s[12] = s[8].wrapping_add(sh((get_u8(b, 4) as u16) & 0x3f)).wrapping_sub(bias);

    s[1] = s[0].wrapping_add(sh(get_u8(b, 5) as u16 >> 2)).wrapping_sub(bias);
    s[5] = s[4].wrapping_add(sh((((get_u8(b, 5) as u16) << 4) | (get_u8(b, 6) as u16 >> 4)) & 0x3f)).wrapping_sub(bias);
    s[9] = s[8].wrapping_add(sh((((get_u8(b, 6) as u16) << 2) | (get_u8(b, 7) as u16 >> 6)) & 0x3f)).wrapping_sub(bias);
    s[13] = s[12].wrapping_add(sh((get_u8(b, 7) as u16) & 0x3f)).wrapping_sub(bias);

    s[2] = s[1].wrapping_add(sh(get_u8(b, 8) as u16 >> 2)).wrapping_sub(bias);
    s[6] = s[5].wrapping_add(sh((((get_u8(b, 8) as u16) << 4) | (get_u8(b, 9) as u16 >> 4)) & 0x3f)).wrapping_sub(bias);
    s[10] = s[9].wrapping_add(sh((((get_u8(b, 9) as u16) << 2) | (get_u8(b, 10) as u16 >> 6)) & 0x3f)).wrapping_sub(bias);
    s[14] = s[13].wrapping_add(sh((get_u8(b, 10) as u16) & 0x3f)).wrapping_sub(bias);

    s[3] = s[2].wrapping_add(sh(get_u8(b, 11) as u16 >> 2)).wrapping_sub(bias);
    s[7] = s[6].wrapping_add(sh((((get_u8(b, 11) as u16) << 4) | (get_u8(b, 12) as u16 >> 4)) & 0x3f)).wrapping_sub(bias);
    s[11] = s[10].wrapping_add(sh((((get_u8(b, 12) as u16) << 2) | (get_u8(b, 13) as u16 >> 6)) & 0x3f)).wrapping_sub(bias);
    s[15] = s[14].wrapping_add(sh((get_u8(b, 13) as u16) & 0x3f)).wrapping_sub(bias);

    for v in s.iter_mut() {
        if *v & 0x8000 != 0 {
            *v &= 0x7fff;
        } else {
            *v = !*v;
        }
    }
}

fn unpack_3(b: &[u8], s: &mut [u16; 16]) {
    s[0] = ((get_u8(b, 0) as u16) << 8) | get_u8(b, 1) as u16;
    if s[0] & 0x8000 != 0 {
        s[0] &= 0x7fff;
    } else {
        s[0] = !s[0];
    }
    let v0 = s[0];
    for v in s.iter_mut().skip(1) {
        *v = v0;
    }
}

fn b44_uncompress(
    channels: &[ExrChannel],
    xsize: usize,
    ysize: usize,
    channel_line_size: usize,
    src: &[u8],
    compressed_size: usize,
) -> Result<Vec<u8>, i32> {
    let mut sr = 0usize;
    let mut stay_to_uncompress: i64 = compressed_size as i64;
    let mut tmp_buffer = [0u16; 16];
    let mut target_channel_offset = 0usize;
    let mut out = vec![0u8; channel_line_size.saturating_mul(ysize)];

    let mut nb_b44_block_w = xsize / 4;
    if xsize % 4 != 0 {
        nb_b44_block_w += 1;
    }
    let mut nb_b44_block_h = ysize / 4;
    if ysize % 4 != 0 {
        nb_b44_block_h += 1;
    }

    for ch in channels {
        if ch.pixel_type == EXR_HALF {
            for i_y in 0..nb_b44_block_h {
                for i_x in 0..nb_b44_block_w {
                    if stay_to_uncompress < 3 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if get_u8(src, compressed_size - stay_to_uncompress as usize + 2) == 0xfc {
                        unpack_3(src.get(sr..).unwrap_or(&[]), &mut tmp_buffer);
                        sr += 3;
                        stay_to_uncompress -= 3;
                    } else {
                        if stay_to_uncompress < 14 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        unpack_14(src.get(sr..).unwrap_or(&[]), &mut tmp_buffer);
                        sr += 14;
                        stay_to_uncompress -= 14;
                    }

                    let index_tl_x = i_x * 4;
                    let index_tl_y = i_y * 4;
                    for y in index_tl_y..(index_tl_y + 4).min(ysize) {
                        for x in index_tl_x..(index_tl_x + 4).min(xsize) {
                            let index_out = target_channel_offset * xsize
                                + y * channel_line_size
                                + 2 * x;
                            let index_tmp = (y - index_tl_y) * 4 + (x - index_tl_x);
                            if index_out + 1 < out.len() {
                                out[index_out] = tmp_buffer[index_tmp] as u8;
                                out[index_out + 1] = (tmp_buffer[index_tmp] >> 8) as u8;
                            }
                        }
                    }
                }
            }
            target_channel_offset += 2;
        } else {
            let need = ysize.saturating_mul(xsize).saturating_mul(4);
            if stay_to_uncompress < need as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            for y in 0..ysize {
                let index_out = target_channel_offset * xsize + y * channel_line_size;
                for k in 0..xsize * 4 {
                    if let Some(d) = out.get_mut(index_out + k) {
                        *d = get_u8(src, sr + k);
                    }
                }
                sr += xsize * 4;
            }
            target_channel_offset += 4;
            stay_to_uncompress -= need as i64;
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// DWA
// ---------------------------------------------------------------------------

fn ac_uncompress(gb: &mut ByteCtx, block: &mut [f32; 64]) -> i32 {
    let mut ret = 0i32;
    let mut n: usize = 1;
    while n < 64 {
        let val = gb.get_le16();
        if val == 0xff00 {
            n = 64;
        } else if (val >> 8) == 0xff {
            n += (val & 0xff) as usize;
        } else {
            ret = n as i32;
            block[ZIGZAG_DIRECT[n] as usize] = f32::from_bits(half2float(val, h2f_tables()));
            n += 1;
        }
    }
    ret
}

fn idct_1d(blk: &mut [f32; 64], start: usize, step: usize) {
    let a = 0.5f32 * (std::f32::consts::PI / 4.0).cos();
    let b = 0.5f32 * (std::f32::consts::PI / 16.0).cos();
    let c = 0.5f32 * (std::f32::consts::PI / 8.0).cos();
    let d = 0.5f32 * (3.0 * std::f32::consts::PI / 16.0).cos();
    let e = 0.5f32 * (5.0 * std::f32::consts::PI / 16.0).cos();
    let f = 0.5f32 * (3.0 * std::f32::consts::PI / 8.0).cos();
    let g = 0.5f32 * (7.0 * std::f32::consts::PI / 16.0).cos();

    let mut alpha = [0f32; 4];
    let mut beta = [0f32; 4];
    let mut theta = [0f32; 4];
    let mut gamma = [0f32; 4];

    let idx = |k: usize| -> f32 { blk.get(start + k * step).copied().unwrap_or(0.0) };

    alpha[0] = c * idx(2);
    alpha[1] = f * idx(2);
    alpha[2] = c * idx(6);
    alpha[3] = f * idx(6);

    beta[0] = b * idx(1) + d * idx(3) + e * idx(5) + g * idx(7);
    beta[1] = d * idx(1) - g * idx(3) - b * idx(5) - e * idx(7);
    beta[2] = e * idx(1) - b * idx(3) + g * idx(5) + d * idx(7);
    beta[3] = g * idx(1) - e * idx(3) + d * idx(5) - b * idx(7);

    theta[0] = a * (idx(0) + idx(4));
    theta[3] = a * (idx(0) - idx(4));

    theta[1] = alpha[0] + alpha[3];
    theta[2] = alpha[1] - alpha[2];

    gamma[0] = theta[0] + theta[1];
    gamma[1] = theta[3] + theta[2];
    gamma[2] = theta[3] - theta[2];
    gamma[3] = theta[0] - theta[1];

    let vals = [
        gamma[0] + beta[0],
        gamma[1] + beta[1],
        gamma[2] + beta[2],
        gamma[3] + beta[3],
        gamma[3] - beta[3],
        gamma[2] - beta[2],
        gamma[1] - beta[1],
        gamma[0] - beta[0],
    ];
    for (k, v) in vals.iter().enumerate() {
        if let Some(s) = blk.get_mut(start + k * step) {
            *s = *v;
        }
    }
}

fn dct_inverse(block: &mut [f32; 64]) {
    for i in 0..8 {
        idct_1d(block, i, 8);
    }
    for i in 0..8 {
        idct_1d(block, i * 8, 1);
    }
}

fn convert(y: f32, u: f32, v: f32) -> (f32, f32, f32) {
    let b = y + 1.8556f32 * u;
    let g = y - 0.1873f32 * u - 0.4682f32 * v;
    let r = y + 1.5747f32 * v;
    (b, g, r)
}

fn to_linear(x: f32, scale: f32) -> f32 {
    let ax = x.abs();
    let sign = if x > 0.0 { 1.0f32 } else { -1.0f32 };
    if ax <= 1.0 {
        sign * ax.powf(2.2f32 * scale)
    } else {
        let log_base = (2.2f32 * scale).exp();
        sign * log_base.powf(ax - 1.0)
    }
}

struct DwaInfo {
    xsize: usize,
    ysize: usize,
    nb_channels: usize,
    scan_lines_per_block: i32,
    pixel_type: i32,
}

fn dwa_uncompress(src: &[u8], uncompressed_size: usize, info: &DwaInfo) -> Result<Vec<u8>, i32> {
    let compressed_size = src.len();

    if compressed_size <= 88 {
        return Err(AVERROR_INVALIDDATA);
    }

    let version = get_u64le(src, 0);
    if version != 2 {
        return Err(AVERROR_INVALIDDATA);
    }

    if info.nb_channels < 3 {
        return Err(AVERROR_PATCHWELCOME);
    }

    let lo_usize = get_u64le(src, 8) as i64;
    let lo_size = get_u64le(src, 16) as i64;
    let ac_size = get_u64le(src, 24) as i64;
    let dc_size = get_u64le(src, 32) as i64;
    let rle_csize = get_u64le(src, 40) as i64;
    let rle_usize = get_u64le(src, 48) as i64;
    let rle_raw_size = get_u64le(src, 56) as i64;
    let ac_count = get_u64le(src, 64);
    let dc_count = get_u64le(src, 72);
    let ac_compression = get_u64le(src, 80);

    if (compressed_size as u64) < ((lo_size | ac_size | dc_size | rle_csize) as u64)
        || ac_count > i32::MAX as u64 / 2
    {
        return Err(AVERROR_INVALIDDATA);
    }

    if ac_size <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if rle_raw_size > i32::MAX as i64 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut gb = ByteCtx::new(&src[88..]);
    let skip = gb.get_le16() as i64;
    if skip < 2
        || (compressed_size as i64)
            < 88i64
                .wrapping_add(skip)
                .wrapping_add(lo_size)
                .wrapping_add(ac_size)
                .wrapping_add(dc_size)
                .wrapping_add(rle_csize)
    {
        return Err(AVERROR_INVALIDDATA);
    }

    gb.skip((skip - 2) as usize);

    if lo_size > 0 {
        if lo_usize > uncompressed_size as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(lo_size as usize);
    }

    let mut ac_data: Vec<u8> = Vec::new();
    if ac_size > 0 {
        let mut agb = gb.clone();

        if ac_count > 3u64 * info.xsize as u64 * info.scan_lines_per_block as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let dest_len = (ac_count * 2) as usize;

        match ac_compression {
            0 => {
                let mut tmp = vec![0u16; ac_count as usize];
                huf_uncompress(&mut agb, &mut tmp, ac_count as usize)?;
                ac_data = vec![0u8; dest_len];
                for (i, v) in tmp.iter().enumerate() {
                    put_u16le(&mut ac_data, i * 2, *v);
                }
            }
            1 => {
                let out = inflate_zlib(agb.buf.get(agb.pos..).unwrap_or(&[]))
                    .map_err(|_| AVERROR_INVALIDDATA)?;
                if out.len() != dest_len {
                    return Err(AVERROR_INVALIDDATA);
                }
                ac_data = out;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        gb.skip(ac_size as usize);
    }

    let dc_w = (info.xsize + 7) >> 3;
    let dc_h = (info.ysize + 7) >> 3;
    let dc_data: Vec<u8>;
    {
        let agb = gb.clone();

        if dc_count != (dc_w * dc_h * 3) as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let dest_len = (dc_count * 2) as usize;

        let tmp = inflate_zlib(agb.buf.get(agb.pos..).unwrap_or(&[]))
            .map_err(|_| AVERROR_INVALIDDATA)?;
        if tmp.len() != dest_len {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut tmp = tmp;
        predictor_scalar(&mut tmp);
        let mut out = vec![0u8; dest_len];
        reorder_pixels(&mut out, &tmp, dest_len);
        dc_data = out;

        gb.skip(dc_size as usize);
    }

    let mut rle_raw_data: Vec<u8> = Vec::new();
    let mut have_rle = false;
    if rle_raw_size > 0 && rle_csize > 0 && rle_usize > 0 {
        if 2i64 * info.xsize as i64 * info.ysize as i64 > rle_raw_size {
            return Err(AVERROR_INVALIDDATA);
        }

        let rle_data = inflate_zlib(gb.buf.get(gb.pos..).unwrap_or(&[]))
            .map_err(|_| AVERROR_INVALIDDATA)?;
        if rle_data.len() as i64 != rle_usize {
            return Err(AVERROR_INVALIDDATA);
        }

        rle_raw_data = vec![0u8; rle_raw_size as usize];
        rle(
            &mut rle_raw_data,
            &rle_data,
            rle_usize as usize,
            rle_raw_size as usize,
        )?;
        gb.skip(rle_csize as usize);

        have_rle = true;
    }

    let mut agb = ByteCtx::new(&ac_data);
    let mut out = vec![0u8; uncompressed_size];
    let o = usize::from(info.nb_channels == 4);

    let mut y = 0usize;
    while y < info.ysize {
        let mut x = 0usize;
        while x < info.xsize {
            let bw = 8.min(info.xsize - x);
            let bh = 8.min(info.ysize - y);

            let mut block = [[0f32; 64]; 3];

            for j in 0..3 {
                let idx = (x >> 3) + (y >> 3) * dc_w + dc_w * dc_h * j;
                let dc = get_u16le(&dc_data, idx * 2);
                block[j][0] = f32::from_bits(half2float(dc, h2f_tables()));
                ac_uncompress(&mut agb, &mut block[j]);
                dct_inverse(&mut block[j]);
            }

            if info.pixel_type == EXR_HALF {
                for yy in 0..bh {
                    for xx in 0..bw {
                        let idx = xx + yy * 8;
                        let (b, g, r) = convert(block[0][idx], block[1][idx], block[2][idx]);
                        let base = ((y + yy) * info.xsize * info.nb_channels + x) * 2;
                        let chan = info.xsize * 2;
                        put_u16le(
                            &mut out,
                            base + xx * 2 + chan * (o + 0),
                            float2half(to_linear(b, 1.0).to_bits(), f2h_tables()),
                        );
                        put_u16le(
                            &mut out,
                            base + xx * 2 + chan * (o + 1),
                            float2half(to_linear(g, 1.0).to_bits(), f2h_tables()),
                        );
                        put_u16le(
                            &mut out,
                            base + xx * 2 + chan * (o + 2),
                            float2half(to_linear(r, 1.0).to_bits(), f2h_tables()),
                        );
                    }
                }
            } else {
                for yy in 0..bh {
                    for xx in 0..bw {
                        let idx = xx + yy * 8;
                        let (mut b, mut g, mut r) =
                            convert(block[0][idx], block[1][idx], block[2][idx]);
                        b = to_linear(b, 1.0);
                        g = to_linear(g, 1.0);
                        r = to_linear(r, 1.0);
                        let base = ((y + yy) * info.xsize * info.nb_channels + x) * 4;
                        let chan = info.xsize * 4;
                        put_u32le(&mut out, base + xx * 4 + chan * (o + 0), b.to_bits());
                        put_u32le(&mut out, base + xx * 4 + chan * (o + 1), g.to_bits());
                        put_u32le(&mut out, base + xx * 4 + chan * (o + 2), r.to_bits());
                    }
                }
            }

            x += 8;
        }
        y += 8;
    }

    if info.nb_channels < 4 {
        return Ok(out);
    }

    if info.pixel_type == EXR_HALF {
        for y in 0..info.ysize {
            if !have_rle {
                break;
            }
            let row = info.xsize * info.nb_channels * 2;
            let base = y * row;
            let ai0 = y * info.xsize;
            let ai1 = ai0 + rle_raw_size as usize / 2;
            for x in 0..info.xsize {
                let v = (get_u8(&rle_raw_data, ai0 + x) as u16)
                    | ((get_u8(&rle_raw_data, ai1 + x) as u16) << 8);
                put_u16le(&mut out, base + x * 2, v);
            }
        }
    } else {
        for y in 0..info.ysize {
            if !have_rle {
                break;
            }
            let row = info.xsize * info.nb_channels * 4;
            let base = y * row;
            let ai0 = y * info.xsize;
            let ai1 = ai0 + rle_raw_size as usize / 2;
            for x in 0..info.xsize {
                let ha = (get_u8(&rle_raw_data, ai0 + x) as u16)
                    | ((get_u8(&rle_raw_data, ai1 + x) as u16) << 8);
                put_u32le(&mut out, base + x * 4, half2float(ha, h2f_tables()));
            }
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------------

/// OpenEXR decoder (`EXRDecoder`).
pub struct ExrDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,

    compression: i32,
    pixel_type: i32,
    channel_offsets: [i32; 4],
    w: u32,
    h: u32,
    #[allow(dead_code)] // parsed like upstream; AVFrame has no SAR field
    sar: u32,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
    xdelta: u32,
    ydelta: u32,
    scan_lines_per_block: i32,
    tile_attr: ExrTileAttribute,
    is_tile: bool,
    is_multipart: bool,
    is_luma: bool,
    has_channel: i32,
    channels: Vec<ExrChannel>,
    current_channel_offset: i32,
    #[allow(dead_code)] // chunkCount is parsed like upstream but not used
    chunk_count: u32,
    layer: String,
    selected_part: i32,
    #[allow(dead_code)] // lineOrder is validated like upstream but not used
    line_order: i32,
    #[allow(dead_code)] // framesPerSecond is parsed like upstream; no AVCodecContext
    fps: (u32, u32),
}

impl Default for ExrDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            compression: EXR_UNKN,
            pixel_type: EXR_UNKNOWN,
            channel_offsets: [-1; 4],
            w: 0,
            h: 0,
            sar: 0,
            xmin: -1,
            xmax: -1,
            ymin: -1,
            ymax: -1,
            xdelta: u32::MAX,
            ydelta: u32::MAX,
            scan_lines_per_block: 0,
            tile_attr: ExrTileAttribute {
                x_size: -1,
                y_size: -1,
                level_mode: 0,
                level_round: 0,
            },
            is_tile: false,
            is_multipart: false,
            is_luma: false,
            has_channel: 0,
            channels: Vec::new(),
            current_channel_offset: 0,
            chunk_count: 0,
            layer: String::new(),
            selected_part: 0,
            line_order: 0,
            fps: (0, 1),
        }
    }
}

impl ExrDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the channel layer (upstream `layer` AVOption).
    pub fn set_layer(&mut self, layer: &str) {
        self.layer = layer.to_string();
    }

    /// Select the part of a multipart file (upstream `part` AVOption).
    pub fn set_part(&mut self, part: i32) {
        self.selected_part = part;
    }

    fn skip_header_chunk(gb: &mut ByteCtx) {
        while gb.bytes_left() > 0 {
            if gb.peek_byte() == 0 {
                break;
            }
            for _ in 0..2 {
                while gb.get_byte() != 0 {}
            }
            let size = gb.get_le32();
            gb.skip(size as usize);
        }
    }

    /// `check_header_variable`: returns -1 if not found, 0 on truncated
    /// size, otherwise the attribute size.
    fn check_header_variable(
        gb: &mut ByteCtx,
        value_name: &str,
        value_type: &str,
        minimum_length: u32,
    ) -> i32 {
        let mut var_size: i32 = -1;
        if gb.bytes_left() as u64 >= minimum_length as u64 && c_str_eq(gb.buf, gb.pos, value_name) {
            gb.pos += value_name.len() + 1;
            if c_str_eq(gb.buf, gb.pos, value_type) {
                gb.pos += value_type.len() + 1;
                let v = gb.get_le32();
                var_size = v as i32;
                if (var_size as u32) > gb.bytes_left() as u32 {
                    var_size = 0;
                }
            } else {
                gb.pos = gb.pos.saturating_sub(value_name.len() + 1);
            }
        }
        var_size
    }

    /// `decode_header` - fills the stream state from the packet header.
    fn decode_header(&mut self, gb: &mut ByteCtx) -> Result<(), i32> {
        self.current_channel_offset = 0;
        self.xmin = !0;
        self.xmax = !0;
        self.ymin = !0;
        self.ymax = !0;
        self.xdelta = u32::MAX;
        self.ydelta = u32::MAX;
        self.channel_offsets = [-1; 4];
        self.pixel_type = EXR_UNKNOWN;
        self.compression = EXR_UNKN;
        self.channels.clear();
        self.w = 0;
        self.h = 0;
        self.tile_attr = ExrTileAttribute {
            x_size: -1,
            y_size: -1,
            level_mode: 0,
            level_round: 0,
        };
        self.is_tile = false;
        self.is_multipart = false;
        self.is_luma = false;
        self.has_channel = 0;

        let mut current_part = 0i32;
        let mut dup_channels = 0i32;

        if gb.bytes_left() < 10 {
            return Err(AVERROR_INVALIDDATA);
        }

        let magic_number = gb.get_le32();
        if magic_number != EXR_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }

        let version = gb.get_byte();
        if version != 2 {
            return Err(AVERROR_PATCHWELCOME);
        }

        let flags = gb.get_le24();
        if flags & 0x02 != 0 {
            self.is_tile = true;
        }
        if flags & 0x10 != 0 {
            self.is_multipart = true;
        }
        if flags & 0x08 != 0 {
            return Err(AVERROR_PATCHWELCOME); // deep data
        }

        while gb.bytes_left() > 0 {
            while self.is_multipart
                && current_part < self.selected_part
                && gb.bytes_left() > 0
            {
                if gb.peek_byte() != 0 {
                    Self::skip_header_chunk(gb);
                } else {
                    gb.skip(1);
                    if gb.peek_byte() == 0 {
                        break;
                    }
                }
            }

            if gb.peek_byte() == 0 {
                if !self.is_multipart {
                    break;
                }
                gb.skip(1);
                if current_part == self.selected_part {
                    while gb.bytes_left() > 0 {
                        if gb.peek_byte() != 0 {
                            Self::skip_header_chunk(gb);
                        } else {
                            gb.skip(1);
                            if gb.peek_byte() == 0 {
                                break;
                            }
                        }
                    }
                }
                if gb.peek_byte() == 0 {
                    break;
                }
                current_part += 1;
            }

            let mut var_size = Self::check_header_variable(gb, "channels", "chlist", 38);
            if var_size >= 0 {
                if var_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = gb.pos.min(gb.buf.len());
                let end = start.saturating_add(var_size as usize).min(gb.buf.len());
                let mut ch_gb = ByteCtx::new(&gb.buf[start..end]);

                while ch_gb.bytes_left() >= 19 {
                    let mut channel_index: i32 = -1;
                    let layer_match: bool;

                    let name = c_str_at(ch_gb.buf, ch_gb.pos);
                    if !self.layer.is_empty() {
                        layer_match = name.starts_with(self.layer.as_bytes());
                        if layer_match {
                            ch_gb.pos += self.layer.len();
                            if ch_gb.peek_byte() == b'.' {
                                ch_gb.pos += 1; // skip dot if not given
                            }
                        }
                    } else {
                        layer_match = true;
                    }

                    if layer_match {
                        let nm = c_str_at(ch_gb.buf, ch_gb.pos);
                        if nm.len() == 1 {
                            let ch_chr = nm[0].to_ascii_uppercase();
                            if ch_chr.is_ascii_uppercase() {
                                self.has_channel |= 1 << (ch_chr - b'A');
                            }
                        }

                        if av_strcasecmp(nm, "R") || av_strcasecmp(nm, "X") || av_strcasecmp(nm, "U") {
                            channel_index = 0;
                        } else if av_strcasecmp(nm, "G") || av_strcasecmp(nm, "V") {
                            channel_index = 1;
                        } else if av_strcasecmp(nm, "Y") {
                            channel_index = 1;
                        } else if av_strcasecmp(nm, "B") || av_strcasecmp(nm, "Z") || av_strcasecmp(nm, "W") {
                            channel_index = 2;
                        } else if av_strcasecmp(nm, "A") {
                            channel_index = 3;
                        }
                    }

                    // skip until you get a 0
                    while ch_gb.bytes_left() > 0 && ch_gb.get_byte() != 0 {}

                    if ch_gb.bytes_left() < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    let current_pixel_type = ch_gb.get_le32() as i32;
                    if current_pixel_type >= EXR_UNKNOWN {
                        return Err(AVERROR_PATCHWELCOME);
                    }

                    ch_gb.skip(4);
                    let xsub = ch_gb.get_le32() as i32;
                    let ysub = ch_gb.get_le32() as i32;
                    if xsub != 1 || ysub != 1 {
                        return Err(AVERROR_PATCHWELCOME);
                    }

                    if channel_index >= 0 && self.channel_offsets[channel_index as usize] == -1 {
                        if self.pixel_type != EXR_UNKNOWN && self.pixel_type != current_pixel_type {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.pixel_type = current_pixel_type;
                        self.channel_offsets[channel_index as usize] = self.current_channel_offset;
                    } else if channel_index >= 0 {
                        dup_channels += 1;
                        if dup_channels > 10 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }

                    self.channels.push(ExrChannel {
                        pixel_type: current_pixel_type,
                    });

                    if current_pixel_type == EXR_HALF {
                        self.current_channel_offset += 2;
                    } else {
                        self.current_channel_offset += 4;
                    }
                }

                let m = |chr: u8| -> i32 { 1 << (chr - b'A') };
                if (m(b'R') + m(b'G') + m(b'B')) & !self.has_channel == 0 {
                    self.is_luma = false;
                } else if (m(b'X') + m(b'Y') + m(b'Z')) & !self.has_channel == 0 {
                    self.is_luma = false;
                } else if (m(b'Y') + m(b'U') + m(b'V')) & !self.has_channel == 0 {
                    self.is_luma = false;
                } else if m(b'Y') & !self.has_channel == 0
                    && (m(b'R') + m(b'G') + m(b'B') + m(b'U') + m(b'V') + m(b'X') + m(b'Z'))
                        & self.has_channel
                        == 0
                {
                    self.is_luma = true;
                } else {
                    return Err(AVERROR_PATCHWELCOME);
                }

                // skip one last byte and update main gb
                gb.pos = start.saturating_add(ch_gb.pos).saturating_add(1);

                if !self.is_luma
                    && (self.channel_offsets[0].min(self.channel_offsets[1]).min(self.channel_offsets[2]))
                        < 0
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                continue;
            }

            var_size = Self::check_header_variable(gb, "dataWindow", "box2i", 31);
            if var_size >= 0 {
                if var_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let xmin = gb.get_le32() as i32;
                let ymin = gb.get_le32() as i32;
                let xmax = gb.get_le32() as i32;
                let ymax = gb.get_le32() as i32;

                if xmin > xmax
                    || ymin > ymax
                    || ymax == i32::MAX
                    || xmax == i32::MAX
                    || (xmax as u32).wrapping_sub(xmin as u32) >= i32::MAX as u32
                    || (ymax as u32).wrapping_sub(ymin as u32) >= i32::MAX as u32
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.xmin = xmin;
                self.xmax = xmax;
                self.ymin = ymin;
                self.ymax = ymax;
                self.xdelta = (self.xmax - self.xmin + 1) as u32;
                self.ydelta = (self.ymax - self.ymin + 1) as u32;
                continue;
            }

            var_size = Self::check_header_variable(gb, "displayWindow", "box2i", 34);
            if var_size >= 0 {
                if var_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let sx = gb.get_le32() as i32;
                let sy = gb.get_le32() as i32;
                let dx = gb.get_le32() as i32;
                let dy = gb.get_le32() as i32;
                self.w = (dx as u32).wrapping_sub(sx as u32).wrapping_add(1);
                self.h = (dy as u32).wrapping_sub(sy as u32).wrapping_add(1);
                continue;
            }

            var_size = Self::check_header_variable(gb, "lineOrder", "lineOrder", 25);
            if var_size >= 0 {
                if var_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let line_order = gb.get_byte() as i32;
                if line_order > 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.line_order = line_order;
                continue;
            }

            var_size = Self::check_header_variable(gb, "pixelAspectRatio", "float", 31);
            if var_size >= 0 {
                if var_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.sar = gb.get_le32();
                continue;
            }

            var_size = Self::check_header_variable(gb, "compression", "compression", 29);
            if var_size >= 0 {
                if var_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.compression == EXR_UNKN {
                    self.compression = gb.get_byte() as i32;
                } else {
                    gb.skip(1);
                }
                continue;
            }

            var_size = Self::check_header_variable(gb, "tiles", "tiledesc", 22);
            if var_size >= 0 {
                self.tile_attr.x_size = gb.get_le32() as i32;
                self.tile_attr.y_size = gb.get_le32() as i32;
                let tile_level = gb.get_byte();
                self.tile_attr.level_mode = (tile_level & 0x0f) as i32;
                self.tile_attr.level_round = ((tile_level >> 4) & 0x0f) as i32;
                if self.tile_attr.level_mode >= EXR_TILE_LEVEL_UNKNOWN {
                    return Err(AVERROR_PATCHWELCOME);
                }
                if self.tile_attr.level_round >= EXR_TILE_ROUND_UNKNOWN {
                    return Err(AVERROR_PATCHWELCOME);
                }
                continue;
            }

            var_size = Self::check_header_variable(gb, "writer", "string", 1);
            if var_size >= 0 {
                let mut key = [0u8; 256];
                let n = (key.len() - 1).min(var_size as usize);
                gb.get_buffer(&mut key[..n]);
                continue;
            }

            var_size = Self::check_header_variable(gb, "framesPerSecond", "rational", 33);
            if var_size >= 0 {
                if var_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.fps.0 = gb.get_le32();
                self.fps.1 = gb.get_le32();
                continue;
            }

            var_size = Self::check_header_variable(gb, "chunkCount", "int", 23);
            if var_size >= 0 {
                self.chunk_count = gb.get_le32();
                continue;
            }

            var_size = Self::check_header_variable(gb, "type", "string", 16);
            if var_size >= 0 {
                let mut key = [0u8; 256];
                let n = (key.len() - 1).min(var_size as usize);
                gb.get_buffer(&mut key[..n]);
                if c_strncmp(b"scanlineimage", &key, var_size as usize) != 0
                    && c_strncmp(b"tiledimage", &key, var_size as usize) != 0
                {
                    return Err(AVERROR_PATCHWELCOME);
                }
                continue;
            }

            var_size = Self::check_header_variable(gb, "preview", "preview", 16);
            if var_size >= 0 {
                let pw = gb.get_le32();
                let ph = gb.get_le32();
                let mut psize = pw as u64 * ph as u64;
                if psize > i64::MAX as u64 / 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                psize *= 4;
                if psize >= gb.bytes_left() as u64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(psize as usize);
                continue;
            }

            if gb.bytes_left() <= 9 {
                return Err(AVERROR_INVALIDDATA);
            }

            // unknown attribute: name, type, size, value
            {
                let mut name = [0u8; 256];
                let mut i = 0usize;
                while gb.bytes_left() > 0 && gb.peek_byte() != 0 && i < 255 {
                    name[i] = gb.get_byte();
                    i += 1;
                }
                gb.skip(1);
                let mut typ = [0u8; 256];
                i = 0;
                while gb.bytes_left() > 0 && gb.peek_byte() != 0 && i < 255 {
                    typ[i] = gb.get_byte();
                    i += 1;
                }
                gb.skip(1);
                let size = gb.get_le32();
                let mut value = [0u8; 8192];
                let n = (value.len() - 1).min(size as usize);
                gb.get_buffer(&mut value[..n]);
                if size as usize > value.len() - 1 {
                    gb.skip(size as usize - (value.len() - 1));
                }
            }
        }

        if self.compression == EXR_UNKN {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.is_tile && (self.tile_attr.x_size < 1 || self.tile_attr.y_size < 1) {
            return Err(AVERROR_INVALIDDATA);
        }

        if gb.bytes_left() == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        gb.skip(1);
        Ok(())
    }

    fn decode_block(
        &self,
        data: &[u8],
        line_offset: u64,
        frame: &mut AVFrame,
        desc: &PixDesc,
    ) -> Result<(), i32> {
        let buf_size = data.len();
        let line: i32;
        let col: i32;
        let xsize_block: usize;
        let ysize_block: usize;
        let channel_line_size: usize;
        let uncompressed_size: u64;
        let data_size: u32;
        let src_pos: usize;

        let line_off = line_offset as usize;

        if self.is_tile {
            if buf_size < 20 || line_offset > (buf_size as u64).wrapping_sub(20) {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut src = line_off + 20;
            if self.is_multipart {
                src += 4;
            }
            src_pos = src;
            let tile_x = get_u32le(data, src.wrapping_sub(20)) as u64;
            let tile_y = get_u32le(data, src.wrapping_sub(16)) as u64;
            let tile_level_x = get_u32le(data, src.wrapping_sub(12));
            let tile_level_y = get_u32le(data, src.wrapping_sub(8));
            data_size = get_u32le(data, src.wrapping_sub(4));

            if data_size == 0 || data_size as u64 > (buf_size as u64).wrapping_sub(line_offset).wrapping_sub(20) {
                return Err(AVERROR_INVALIDDATA);
            }
            if tile_level_x != 0 || tile_level_y != 0 {
                return Err(AVERROR_PATCHWELCOME);
            }
            if tile_x != 0
                && (self.tile_attr.x_size as i64 + i64::from(self.xmin.max(0)))
                    >= i32::MAX as i64 / tile_x as i64
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if tile_y != 0
                && (self.tile_attr.y_size as i64 + i64::from(self.ymin.max(0)))
                    >= i32::MAX as i64 / tile_y as i64
            {
                return Err(AVERROR_INVALIDDATA);
            }
            line = self.ymin.wrapping_add(self.tile_attr.y_size.wrapping_mul(tile_y as i32));
            col = self.tile_attr.x_size.wrapping_mul(tile_x as i32);

            if line < self.ymin
                || line > self.ymax
                || self.xmin.wrapping_add(col) < self.xmin
                || self.xmin.wrapping_add(col) > self.xmax
            {
                return Err(AVERROR_INVALIDDATA);
            }

            let yd = self.ydelta as u64;
            let xd = self.xdelta as u64;
            ysize_block = yd
                .wrapping_sub(tile_y.wrapping_mul(self.tile_attr.y_size as u64))
                .min(self.tile_attr.y_size as u64) as usize;
            xsize_block = xd
                .wrapping_sub(tile_x.wrapping_mul(self.tile_attr.x_size as u64))
                .min(self.tile_attr.x_size as u64) as usize;

            if xsize_block as u64 * self.current_channel_offset as u64 > i32::MAX as u64
                || !image_check_size(xsize_block as u64, ysize_block as u64)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            channel_line_size = xsize_block.saturating_mul(self.current_channel_offset as usize);
            uncompressed_size = channel_line_size as u64 * ysize_block as u64;

            return self.decode_block_tail(
                data,
                line,
                col,
                xsize_block,
                ysize_block,
                channel_line_size,
                uncompressed_size,
                data_size,
                src_pos,
                frame,
                desc,
            );
        } else {
            if buf_size < 8 || line_offset > (buf_size as u64).wrapping_sub(8) {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut src = line_off + 8;
            if self.is_multipart {
                src += 4;
            }
            src_pos = src;
            col = 0;
            line = get_u32le(data, src.wrapping_sub(8)) as i32;
            if line < self.ymin || line > self.ymax {
                return Err(AVERROR_INVALIDDATA);
            }
            data_size = get_u32le(data, src.wrapping_sub(4));
            if data_size == 0
                || data_size as u64 > (buf_size as u64).wrapping_sub(line_offset).wrapping_sub(8)
            {
                return Err(AVERROR_INVALIDDATA);
            }

            ysize_block = (self.scan_lines_per_block as i64)
                .min(self.ymax as i64 - line as i64 + 1) as usize;
            xsize_block = self.xdelta as usize;

            if xsize_block as u64 * self.current_channel_offset as u64 > i32::MAX as u64
                || !image_check_size(xsize_block as u64, ysize_block as u64)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            channel_line_size = xsize_block.saturating_mul(self.current_channel_offset as usize);
            uncompressed_size = channel_line_size as u64 * ysize_block as u64;

            if (self.compression == EXR_RAW
                && (data_size as u64 != uncompressed_size
                    || line_offset > (buf_size as u64).wrapping_sub(uncompressed_size)))
                || (self.compression != EXR_RAW
                    && (data_size as u64 > uncompressed_size
                        || line_offset > (buf_size as u64).wrapping_sub(data_size as u64)))
            {
                return Err(AVERROR_INVALIDDATA);
            }

            self.decode_block_tail(
                data,
                line,
                col,
                xsize_block,
                ysize_block,
                channel_line_size,
                uncompressed_size,
                data_size,
                src_pos,
                frame,
                desc,
            )
        }
    }

    fn decode_block_tail(
        &self,
        data: &[u8],
        line: i32,
        col: i32,
        td_xsize: usize,
        td_ysize: usize,
        channel_line_size: usize,
        uncompressed_size: u64,
        data_size: u32,
        src_pos: usize,
        frame: &mut AVFrame,
        desc: &PixDesc,
    ) -> Result<(), i32> {
        let width = frame.width;
        let height = frame.height;

        // window computation, exactly as exr.c
        let window_xmin = width.min(self.xmin.wrapping_add(col).max(0));
        let window_xmax = width.min(self.xmin.wrapping_add(col).wrapping_add(td_xsize as i32).max(0));
        let window_ymin = height.min(line.max(0));
        let window_ymax = height.min(line.wrapping_add(td_ysize as i32).max(0));
        let xsize = window_xmax - window_xmin;
        let ysize = window_ymax - window_ymin;

        if xsize <= 0 || ysize <= 0 {
            return Ok(());
        }

        let step = desc.comp[0].step as usize;
        let mut window_xoffset: i32 = 0;
        let mut bxmin: usize = 0;
        let mut axmax: usize = 0;

        if col == 0 {
            window_xoffset = self.xmin.max(0);
            bxmin = window_xoffset as usize * step;
        }
        let window_xmin = if col == 0 { 0 } else { window_xmin };

        if col.wrapping_add(td_xsize as i32) == self.xdelta as i32 {
            // C: (avctx->width - (s->xmax + 1)) * step in int arithmetic.
            axmax = (width as i64 - (self.xmax as i64 + 1)).max(0) as usize * step;
        }

        if uncompressed_size > i32::MAX as u64 * 16 {
            return Err(AVERROR_INVALIDDATA);
        }

        let decompressed;
        let src: &[u8] = if (data_size as u64) < uncompressed_size {
            let compressed = data
                .get(src_pos..)
                .and_then(|s| s.get(..data_size as usize))
                .ok_or(AVERROR_INVALIDDATA)?;
            decompressed = self.decompress(
                compressed,
                td_xsize,
                td_ysize,
                channel_line_size,
                uncompressed_size,
            )?;
            &decompressed
        } else {
            &data[src_pos.min(data.len())..]
        };
        self.write_block(
            src,
            line,
            col,
            td_xsize,
            xsize,
            ysize,
            window_xmin,
            window_ymin,
            window_xoffset,
            bxmin,
            axmax,
            frame,
            desc,
        )
    }

    fn decompress(
        &self,
        src: &[u8],
        td_xsize: usize,
        td_ysize: usize,
        channel_line_size: usize,
        uncompressed_size: u64,
    ) -> Result<Vec<u8>, i32> {
        let uncompressed_size = uncompressed_size as usize;
        match self.compression {
            EXR_ZIP1 | EXR_ZIP16 => zip_uncompress(src, uncompressed_size),
            EXR_PIZ => piz_uncompress(&self.channels, td_xsize, td_ysize, src, uncompressed_size),
            EXR_PXR24 => {
                pxr24_uncompress(&self.channels, td_xsize, td_ysize, src, uncompressed_size)
            }
            EXR_RLE => {
                let mut tmp = vec![0u8; uncompressed_size];
                rle(&mut tmp, src, src.len(), uncompressed_size)?;
                predictor_scalar(&mut tmp);
                let mut out = vec![0u8; uncompressed_size];
                reorder_pixels(&mut out, &tmp, uncompressed_size);
                Ok(out)
            }
            EXR_B44 | EXR_B44A => b44_uncompress(
                &self.channels,
                td_xsize,
                td_ysize,
                channel_line_size,
                src,
                src.len(),
            ),
            EXR_DWAA | EXR_DWAB => dwa_uncompress(
                src,
                uncompressed_size,
                &DwaInfo {
                    xsize: td_xsize,
                    ysize: td_ysize,
                    nb_channels: self.channels.len(),
                    scan_lines_per_block: self.scan_lines_per_block,
                    pixel_type: self.pixel_type,
                },
            ),
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    fn write_block(
        &self,
        src: &[u8],
        line: i32,
        col: i32,
        td_xsize: usize,
        xsize: i32,
        ysize: i32,
        window_xmin: i32,
        window_ymin: i32,
        window_xoffset: i32,
        bxmin: usize,
        axmax: usize,
        frame: &mut AVFrame,
        desc: &PixDesc,
    ) -> Result<(), i32> {
        let channel_line_size = td_xsize.saturating_mul(self.current_channel_offset as usize);

        let data_xoffset = {
            let v = self.xmin.wrapping_add(col);
            let m = v.min(0) as i64;
            (-m) as usize * if self.pixel_type == EXR_HALF { 2 } else { 4 }
        };
        // FFABS(FFMIN(0, line))
        let data_yoffset = if line < 0 { (-(line as i64)) as usize } else { 0 };
        let data_window_offset = data_yoffset * channel_line_size + data_xoffset;

        let mut channel_base = [0usize; 4];
        if self.channel_offsets[3] >= 0 {
            channel_base[3] = td_xsize * self.channel_offsets[3] as usize + data_window_offset;
        }
        let rgb_channel_count;
        if !self.is_luma {
            channel_base[0] = td_xsize * self.channel_offsets[0] as usize + data_window_offset;
            channel_base[1] = td_xsize * self.channel_offsets[1] as usize + data_window_offset;
            channel_base[2] = td_xsize * self.channel_offsets[2] as usize + data_window_offset;
            rgb_channel_count = 3usize;
        } else {
            channel_base[0] = td_xsize * self.channel_offsets[1] as usize + data_window_offset;
            if desc.flags & AV_PIX_FMT_FLAG_PLANAR == 0 {
                channel_base[1] = channel_base[3];
            }
            rgb_channel_count = 1usize;
        }

        let planar = desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        let step = desc.comp[0].step as usize;

        // exr.c: `if (s->desc->flags & AV_PIX_FMT_FLAG_FLOAT)`. The descriptor
        // flags of the GBRAP float formats in `rustmpeg-util` miss the FLOAT
        // bit, and for every format this decoder can select the pixel type
        // already determines the branch (UINT output is the only non-float
        // one), so use that directly.
        if self.pixel_type != EXR_UINT {
            for c in 0..desc.nb_components as usize {
                let comp = desc.comp[c];
                let plane = comp.plane as usize;
                let mut buf = frame.buf[plane].take().ok_or(AVERROR_INVALIDDATA)?;
                {
                    let dst = buf.make_mut();
                    let linesize = frame.linesize[plane] as usize;
                    let mut row = window_ymin.max(0) as usize * linesize
                        + window_xmin.max(0) as usize * step
                        + comp.offset as usize;
                    for i in 0..ysize.max(0) as usize {
                        let mut src_pos = channel_base[c].saturating_add(i.saturating_mul(channel_line_size));
                        let mut ptr_x = row.saturating_add(window_xoffset.max(0) as usize * step);
                        if planar || c == 0 {
                            for k in 0..bxmin {
                                if let Some(s) = dst.get_mut(row + k) {
                                    *s = 0;
                                }
                            }
                        }
                        if self.pixel_type == EXR_FLOAT {
                            for _x in 0..xsize {
                                let v = get_u32le(src, src_pos);
                                put_u32le(dst, ptr_x, v);
                                src_pos += 4;
                                ptr_x += step;
                            }
                        } else if self.pixel_type == EXR_HALF {
                            for _x in 0..xsize {
                                let v = get_u16le(src, src_pos);
                                put_u16le(dst, ptr_x, v);
                                src_pos += 2;
                                ptr_x += step;
                            }
                        }
                        if planar || c == 0 {
                            // memset(ptr_x, 0, axmax); with a tightly packed
                            // linesize the tail of a packed format's last
                            // component would spill into the next row
                            // (upstream writes into stride padding), so
                            // clamp to the row here.
                            let row_end = row.saturating_add(linesize);
                            for k in 0..axmax {
                                if ptr_x + k >= row_end {
                                    break;
                                }
                                if let Some(s) = dst.get_mut(ptr_x + k) {
                                    *s = 0;
                                }
                            }
                        }
                        row += linesize;
                    }
                }
                frame.buf[plane] = Some(buf);
            }
            return Ok(());
        }

        // UINT output (packed 16-bit planes).
        let nb_components = desc.nb_components as usize;
        let mut buf = frame.buf[0].take().ok_or(AVERROR_INVALIDDATA)?;
        {
            let dst = buf.make_mut();
            let linesize = frame.linesize[0] as usize;
            let mut row = window_ymin.max(0) as usize * linesize
                + window_xmin.max(0) as usize * nb_components * 2;
            for i in 0..ysize.max(0) as usize {
                let mut rgb_pos = [0usize; 3];
                for c in 0..rgb_channel_count {
                    rgb_pos[c] = channel_base[c].saturating_add(i.saturating_mul(channel_line_size));
                }
                let mut a_pos = channel_base[3].saturating_add(i.saturating_mul(channel_line_size));
                let has_alpha = self.channel_offsets[3] >= 0;
                let mut ptr_x = row;
                for k in 0..bxmin {
                    if let Some(s) = dst.get_mut(row + k) {
                        *s = 0;
                    }
                }
                ptr_x += window_xoffset.max(0) as usize * nb_components * 2;
                for _x in 0..xsize {
                    for c in 0..rgb_channel_count {
                        let v = (get_u32le(src, rgb_pos[c]) >> 16) as u16;
                        put_u16le(dst, ptr_x, v);
                        rgb_pos[c] += 4;
                        ptr_x += 2;
                    }
                    if has_alpha {
                        let v = (get_u32le(src, a_pos) >> 16) as u16;
                        put_u16le(dst, ptr_x, v);
                        a_pos += 4;
                        ptr_x += 2;
                    }
                }
                for k in 0..axmax {
                    if let Some(s) = dst.get_mut(ptr_x + k) {
                        *s = 0;
                    }
                }
                row += linesize;
            }
        }
        frame.buf[0] = Some(buf);
        Ok(())
    }
}

/// `av_image_check_size2(w, h, max_pixels = INT_MAX, AV_PIX_FMT_NONE, ...)`.
fn image_check_size(w: u64, h: u64) -> bool {
    if w == 0 || h == 0 || w > i32::MAX as u64 || h > i32::MAX as u64 {
        return false;
    }
    let stride: i64 = 8 * w as i64 + 128 * 8;
    if stride >= i32::MAX as i64 {
        return false;
    }
    if stride.saturating_mul(h as i64 + 128) >= i32::MAX as i64 {
        return false;
    }
    if w.saturating_mul(h) > i32::MAX as u64 {
        return false;
    }
    true
}

impl ExrDecoder {
    fn decode_all(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb = ByteCtx::new(data);
        self.decode_header(&mut gb)?;

        if self.compression == EXR_DWAA || self.compression == EXR_DWAB {
            for ch in &self.channels {
                if ch.pixel_type != self.pixel_type {
                    return Err(AVERROR_PATCHWELCOME);
                }
            }
        }

        let pix_fmt = match self.pixel_type {
            EXR_HALF => {
                if self.channel_offsets[3] >= 0 {
                    if !self.is_luma {
                        AV_PIX_FMT_GBRAPF16LE
                    } else {
                        AV_PIX_FMT_YAF16LE
                    }
                } else if !self.is_luma {
                    AV_PIX_FMT_GBRPF16LE
                } else {
                    AV_PIX_FMT_GRAYF16LE
                }
            }
            EXR_FLOAT => {
                if self.channel_offsets[3] >= 0 {
                    if !self.is_luma {
                        AV_PIX_FMT_GBRAPF32LE
                    } else {
                        AV_PIX_FMT_YAF32LE
                    }
                } else if !self.is_luma {
                    AV_PIX_FMT_GBRPF32LE
                } else {
                    AV_PIX_FMT_GRAYF32LE
                }
            }
            EXR_UINT => {
                if self.channel_offsets[3] >= 0 {
                    if !self.is_luma {
                        AV_PIX_FMT_RGBA64LE
                    } else {
                        AV_PIX_FMT_YA16LE
                    }
                } else if !self.is_luma {
                    AV_PIX_FMT_RGB48LE
                } else {
                    AV_PIX_FMT_GRAY16LE
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };

        self.scan_lines_per_block = match self.compression {
            EXR_RAW | EXR_RLE | EXR_ZIP1 => 1,
            EXR_PXR24 | EXR_ZIP16 => 16,
            EXR_PIZ | EXR_B44 | EXR_B44A | EXR_DWAA => 32,
            EXR_DWAB => 256,
            _ => return Err(AVERROR_PATCHWELCOME),
        };

        if self.xmin > self.xmax
            || self.ymin > self.ymax
            || self.ydelta == u32::MAX
            || self.xdelta == u32::MAX
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.w > i32::MAX as u32 || self.h > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = self.w as i32;
        let height = self.h as i32;
        if !image_check_size(self.w as u64, self.h as u64) {
            return Err(AVERROR_INVALIDDATA);
        }

        let desc = av_pix_fmt_desc_get(pix_fmt).ok_or(AVERROR_INVALIDDATA)?;
        let planes = av_pix_fmt_count_planes(pix_fmt).map_err(|e| e.0)?;
        let out_line_size = width as usize * desc.comp[0].step as usize;

        let nb_blocks: i64 = if self.is_tile {
            if self.tile_attr.y_size <= 0 || self.tile_attr.x_size <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let bw = (self.xdelta as i64 + self.tile_attr.x_size as i64 - 1) / self.tile_attr.x_size as i64;
            let bh = (self.ydelta as i64 + self.tile_attr.y_size as i64 - 1) / self.tile_attr.y_size as i64;
            bw.saturating_mul(bh)
        } else {
            (self.ydelta as i64 + self.scan_lines_per_block as i64 - 1) / self.scan_lines_per_block as i64
        };

        // ff_thread_get_buffer + av_image_fill_plane_sizes (tightly packed).
        let linesizes = av_image_fill_linesizes(pix_fmt, width).map_err(|e| e.0)?;
        let sizes = av_image_fill_plane_sizes(pix_fmt, height, &linesizes).map_err(|e| e.0)?;
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = pix_fmt;
        for i in 0..planes as usize {
            let size = sizes[i] as usize;
            frame.buf[i] = Some(AVBuffer::new(size));
            frame.linesize[i] = linesizes[i];
        }

        if ((gb.bytes_left() / 8) as i64) < nb_blocks {
            return Err(AVERROR_INVALIDDATA);
        }

        // avctx->max_pixels defaults to INT_MAX in FFmpeg 9.1.
        {
            let block_pixels: i64 = if self.is_tile {
                (self.tile_attr.x_size as u32).min(self.xdelta) as i64
                    * (self.tile_attr.y_size as u32).min(self.ydelta) as i64
            } else {
                self.xdelta as i64 * (self.scan_lines_per_block as u32).min(self.ydelta) as i64
            };
            if nb_blocks > (i32::MAX as i64) / block_pixels.max(1) {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        // check offset table and recreate it if needed
        let mut recreated_table: Vec<u8> = Vec::new();
        let table_start = gb.pos;
        if !self.is_tile && gb.peek_le64() == 0 {
            recreated_table = vec![0u8; nb_blocks as usize * 8];
            let start_offset_table = gb.pos as u64;
            let mut start_next_scanline = start_offset_table + nb_blocks as u64 * 8;
            for y in 0..nb_blocks as usize {
                put_u64le(&mut recreated_table, y * 8, start_next_scanline);
                gb.pos = (start_next_scanline + 4).min(gb.buf.len() as u64) as usize;
                let len = gb.get_le32();
                start_next_scanline = start_next_scanline.wrapping_add(len as u64).wrapping_add(8);
            }
        }

        // Zero out the start if ymin is not 0.
        let start_rows = if self.ymin as u32 > self.h {
            self.h
        } else {
            self.ymin as u32
        };
        for i in 0..planes as usize {
            let mut buf = frame.buf[i].take().ok_or(AVERROR_INVALIDDATA)?;
            {
                let dst = buf.make_mut();
                let ls = frame.linesize[i] as usize;
                for y in 0..start_rows as usize {
                    let start = y * ls;
                    let end = (start + out_line_size).min(dst.len());
                    if start < end {
                        dst[start..end].fill(0);
                    }
                }
            }
            frame.buf[i] = Some(buf);
        }

        for jobnr in 0..nb_blocks as usize {
            let line_offset = if recreated_table.is_empty() {
                get_u64le(gb.buf, table_start + jobnr * 8)
            } else {
                get_u64le(&recreated_table, jobnr * 8)
            };
            // upstream ignores decode_block errors via execute2(..., ret=NULL)
            let _ = self.decode_block(data, line_offset, &mut frame, &desc);
        }

        let ymax = 0.max(self.ymax + 1);
        if ymax < height {
            for i in 0..planes as usize {
                let mut buf = frame.buf[i].take().ok_or(AVERROR_INVALIDDATA)?;
                {
                    let dst = buf.make_mut();
                    let ls = frame.linesize[i] as usize;
                    for y in ymax as usize..height as usize {
                        let start = y * ls;
                        let end = (start + out_line_size).min(dst.len());
                        if start < end {
                            dst[start..end].fill(0);
                        }
                    }
                }
                frame.buf[i] = Some(buf);
            }
        }

        Ok(frame)
    }
}

impl Decoder for ExrDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let mut frame = self.decode_all(pkt.data())?;
                frame.pts = pkt.pts;
                frame.time_base = pkt.time_base;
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
        AV_CODEC_ID_EXR
    }

    fn name(&self) -> &'static str {
        "exr"
    }
}

/// Convenience entry point used by tests: decode one complete EXR packet.
pub fn decode_exr(data: &[u8]) -> Result<AVFrame, i32> {
    ExrDecoder::new().decode_all(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent IEEE-754 half -> f32 conversion used to validate the
    /// table-based upstream port (bit-exact, NaN payloads excluded).
    fn half_to_f32_manual(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0f64 } else { 1.0f64 };
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x3ff) as f64;
        if exp == 0 {
            (sign * mant * 2f64.powi(-24)) as f32
        } else if exp == 31 {
            if mant == 0.0 {
                sign as f32 * f32::INFINITY
            } else {
                f32::NAN
            }
        } else {
            (sign * (1.0 + mant / 1024.0) * 2f64.powi(exp - 15)) as f32
        }
    }

    #[test]
    fn half2float_matches_ieee() {
        let t = h2f_tables();
        for h in 0..=u16::MAX {
            let got = f32::from_bits(half2float(h, t));
            let want = half_to_f32_manual(h);
            if want.is_nan() {
                assert!(got.is_nan(), "h={h:#06x} got {got}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "h={h:#06x} got {got} want {want}");
            }
        }
    }

    #[test]
    fn float2half_matches_ieee() {
        let t = f2h_tables();
        let check = |f: f32| {
            let h = float2half(f.to_bits(), t);
            let back = half_to_f32_manual(h);
            if f.is_nan() {
                assert!(back.is_nan(), "f={f}");
            } else if f.abs() < 2f32.powi(-24) {
                assert!(back.abs() <= 2f32.powi(-24), "f={f} h={h:#06x}");
            } else {
                // truncating conversion: back is between 0 and f in magnitude
                if back.is_infinite() {
                    assert!(f.abs() >= 65504.0, "f={f} h={h:#06x}");
                } else {
                    assert!(back.abs() <= f.abs() * 1.0005 + 1e-7, "f={f} h={h:#06x} back={back}");
                }
            }
        };
        for bits in [0u32, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x3c00_0000, 0x7f80_0000, 0xff80_0000] {
            check(f32::from_bits(bits));
        }
        let mut x = 1.0f32;
        for _ in 0..2000 {
            x *= 1.13;
            if x.is_finite() {
                check(x);
                check(-x);
            }
        }
        let mut x = 0.5f32;
        for _ in 0..2000 {
            x *= 0.87;
            check(x);
        }
    }
}
