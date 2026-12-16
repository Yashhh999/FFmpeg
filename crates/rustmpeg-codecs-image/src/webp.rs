//! WebP decoder and parser — ports of `libavcodec/webp.c` (decoder, both the
//! still `webp` codec and the `webp_anim` animated codec) and
//! `libavcodec/webp_parser.c` (RIFF packet splitter).
//!
//! Scope:
//! * RIFF/WEBP container walk (VP8X canvas header, ALPH, VP8, VP8L, ICCP/EXIF/
//!   XMP metadata skip, ANIM/ANMF skip in the still decoder).
//! * VP8 lossy chunk: delegated to the registered VP8 decoder from
//!   `rustmpeg-codecs-video` (same `actually_webp` keyframe-only contract);
//!   the WebP layer only adds the alpha plane and the ALPH filtering.
//! * VP8L lossless chunk: literal port of `webp.c`'s lossless decoder
//!   (transforms predictor/color/subtract-green/color-indexing, color cache,
//!   Huffman groups, LZ77 back references, canonical Huffman code reading).
//! * Animated WebP: `webp_anim` sub-frame decode + canvas compositing
//!   (blend / dispose / no-blend), plus a container reader matching the
//!   `webp_anim` demuxer packetization (ANMF payloads, loop/delay handling).
//!
//! Pixel formats produced (identical to upstream `avctx->pix_fmt` choices):
//! * lossless: `AV_PIX_FMT_ARGB` (memory order A,R,G,B),
//! * lossy: `AV_PIX_FMT_YUV420P`, or `AV_PIX_FMT_YUVA420P` when an ALPH chunk
//!   supplied alpha.
//!
//! Trap: `webp.c` defines `BITSTREAM_READER_LE`, so every bit read (including
//! single bits) uses the little-endian reader. Rust code must call
//! `GetBitContext::get_bits_le` everywhere - the BE `get_bits1` reads the
//! wrong bit at non-byte-aligned positions.
//!
//! Deliberate deviations (documented, none affect valid-stream pixels):
//! * Metadata side data (ICCP/EXIF/XMP) is parsed and skipped; `AVFrame` in
//!   rustmpeg has no side-data/metadata storage yet.
//! * Out-of-bounds pixel coordinates on malformed input are clamped instead
//!   of being undefined behaviour, so the decoder can never panic.
//! * The parser implements the same RIFF frame detection as `webp_parse`
//!   on the rustmpeg [`Parser`] trait, buffering the frame instead of using
//!   `ParseContext`/`ff_combine_frame` internals.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8, AV_CODEC_ID_WEBP, AV_CODEC_ID_WEBP_ANIM,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Parser, AVERROR_EAGAIN};
use rustmpeg_codecs_video::vp8::Vp8Decoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

// ============================================================================
// Constants (webp.c)
// ============================================================================

pub const VP8X_FLAG_ANIMATION: u8 = 0x02;
pub const VP8X_FLAG_XMP_METADATA: u8 = 0x04;
pub const VP8X_FLAG_EXIF_METADATA: u8 = 0x08;
pub const VP8X_FLAG_ALPHA: u8 = 0x10;
pub const VP8X_FLAG_ICC: u8 = 0x20;

const MAX_PALETTE_SIZE: usize = 256;
const MAX_CACHE_BITS: i32 = 11;
const NUM_CODE_LENGTH_CODES: usize = 19;
const HUFFMAN_CODES_PER_META_CODE: usize = 5;
const NUM_LITERAL_CODES: i32 = 256;
const NUM_LENGTH_CODES: i32 = 24;
const NUM_DISTANCE_CODES: i32 = 40;
const NUM_SHORT_DISTANCES: i32 = 120;
const MAX_HUFFMAN_CODE_LENGTH: usize = 15;
const IMAGE_ROLE_NB: usize = 5;

/// `alphabet_sizes[HUFFMAN_CODES_PER_META_CODE]`.
const ALPHABET_SIZES: [i32; HUFFMAN_CODES_PER_META_CODE] = [
    NUM_LITERAL_CODES + NUM_LENGTH_CODES,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_DISTANCE_CODES,
];

/// `code_length_code_order[NUM_CODE_LENGTH_CODES]`.
const CODE_LENGTH_CODE_ORDER: [usize; NUM_CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// `lz77_distance_offsets[NUM_SHORT_DISTANCES][2]`.
const LZ77_DISTANCE_OFFSETS: [[i32; 2]; NUM_SHORT_DISTANCES as usize] = [
    [0, 1],
    [1, 0],
    [1, 1],
    [-1, 1],
    [0, 2],
    [2, 0],
    [1, 2],
    [-1, 2],
    [2, 1],
    [-2, 1],
    [2, 2],
    [-2, 2],
    [0, 3],
    [3, 0],
    [1, 3],
    [-1, 3],
    [3, 1],
    [-3, 1],
    [2, 3],
    [-2, 3],
    [3, 2],
    [-3, 2],
    [0, 4],
    [4, 0],
    [1, 4],
    [-1, 4],
    [4, 1],
    [-4, 1],
    [3, 3],
    [-3, 3],
    [2, 4],
    [-2, 4],
    [4, 2],
    [-4, 2],
    [0, 5],
    [3, 4],
    [-3, 4],
    [4, 3],
    [-4, 3],
    [5, 0],
    [1, 5],
    [-1, 5],
    [5, 1],
    [-5, 1],
    [2, 5],
    [-2, 5],
    [5, 2],
    [-5, 2],
    [4, 4],
    [-4, 4],
    [3, 5],
    [-3, 5],
    [5, 3],
    [-5, 3],
    [0, 6],
    [6, 0],
    [1, 6],
    [-1, 6],
    [6, 1],
    [-6, 1],
    [2, 6],
    [-2, 6],
    [6, 2],
    [-6, 2],
    [4, 5],
    [-4, 5],
    [5, 4],
    [-5, 4],
    [3, 6],
    [-3, 6],
    [6, 3],
    [-6, 3],
    [0, 7],
    [7, 0],
    [1, 7],
    [-1, 7],
    [5, 5],
    [-5, 5],
    [7, 1],
    [-7, 1],
    [4, 6],
    [-4, 6],
    [6, 4],
    [-6, 4],
    [2, 7],
    [-2, 7],
    [7, 2],
    [-7, 2],
    [3, 7],
    [-3, 7],
    [7, 3],
    [-7, 3],
    [5, 6],
    [-5, 6],
    [6, 5],
    [-6, 5],
    [8, 0],
    [4, 7],
    [-4, 7],
    [7, 4],
    [-7, 4],
    [8, 1],
    [8, 2],
    [6, 6],
    [-6, 6],
    [8, 3],
    [5, 7],
    [-5, 7],
    [7, 5],
    [-7, 5],
    [8, 4],
    [6, 7],
    [-6, 7],
    [7, 6],
    [-7, 6],
    [8, 5],
    [7, 7],
    [-7, 7],
    [8, 6],
    [8, 7],
];

/// ANMF flags.
const ANMF_FLAG_DISPOSE: i32 = 1 << 0;
const ANMF_FLAG_NO_BLEND: i32 = 1 << 1;

/// `av_image_check_size2` fast-path predicate: `(int)w>0 && (int)h>0 &&
/// (w+128)*(uint64_t)(h+128) < INT_MAX/8`.
fn image_size_ok(w: i64, h: i64) -> bool {
    w > 0
        && h > 0
        && w <= i32::MAX as i64
        && h <= i32::MAX as i64
        && (w + 128)
            .checked_mul(h + 128)
            .is_some_and(|v| v < (i32::MAX as i64) / 8)
}

// ============================================================================
// Small helpers mirroring avutil macros used by webp.c
// ============================================================================

#[inline]
fn u8_to_s8(a: u8) -> i32 {
    i32::from(a as i8)
}

/// `AV_RB32` (big-endian 32-bit load from four bytes).
#[inline]
fn rb32(p: &[u8]) -> u32 {
    u32::from_be_bytes([p[0], p[1], p[2], p[3]])
}

/// `AV_WB32` (big-endian 32-bit store).
#[inline]
fn wb32(p: &mut [u8], v: u32) {
    let b = v.to_be_bytes();
    p[..4].copy_from_slice(&b);
}

// ============================================================================
// Enums (webp.c)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AlphaCompression {
    #[default]
    None,
    Vp8l,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AlphaFilter {
    #[default]
    None,
    Horizontal,
    Vertical,
    Gradient,
}

impl AlphaFilter {
    fn from_bits(v: i32) -> Self {
        match v & 3 {
            0 => Self::None,
            1 => Self::Horizontal,
            2 => Self::Vertical,
            _ => Self::Gradient,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TransformType {
    Predictor,
    Color,
    SubtractGreen,
    ColorIndexing,
}

impl TransformType {
    fn from_bits(v: u32) -> Self {
        match v & 3 {
            0 => Self::Predictor,
            1 => Self::Color,
            2 => Self::SubtractGreen,
            _ => Self::ColorIndexing,
        }
    }

    fn bits(self) -> u8 {
        match self {
            Self::Predictor => 0,
            Self::Color => 1,
            Self::SubtractGreen => 2,
            Self::ColorIndexing => 3,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(usize)]
enum ImageRole {
    #[default]
    Argb = 0,
    Entropy = 1,
    Predictor = 2,
    ColorTransform = 3,
    ColorIndexing = 4,
}

// ============================================================================
// ARGB / YUVA image buffers
// ============================================================================

/// Internal packed ARGB image (memory order A,R,G,B) with a tight stride,
/// standing in for an `AVFrame` of `AV_PIX_FMT_ARGB` in webp.c.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
struct ArgbImage {
    data: Vec<u8>,
    stride: usize,
    width: usize,
    height: usize,
}

impl ArgbImage {
    fn new(width: usize, height: usize) -> Self {
        Self {
            data: vec![0u8; width.saturating_mul(height).saturating_mul(4)],
            stride: width * 4,
            width,
            height,
        }
    }

    /// 4-byte pixel read; coordinates are clamped (safe on malformed input,
    /// identical for in-range coordinates).
    #[inline]
    fn pixel(&self, x: usize, y: usize) -> [u8; 4] {
        if self.width == 0 || self.height == 0 {
            return [0; 4];
        }
        let x = x.min(self.width - 1);
        let y = y.min(self.height - 1);
        let off = y * self.stride + 4 * x;
        [
            self.data[off],
            self.data[off + 1],
            self.data[off + 2],
            self.data[off + 3],
        ]
    }

    #[inline]
    fn comp(&self, x: usize, y: usize, c: usize) -> u8 {
        self.pixel(x, y)[c]
    }

    #[inline]
    fn set_pixel(&mut self, x: usize, y: usize, px: [u8; 4]) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let x = x.min(self.width - 1);
        let y = y.min(self.height - 1);
        let off = y * self.stride + 4 * x;
        self.data[off..off + 4].copy_from_slice(&px);
    }

    /// Signed pixel component read used by the predictor (out-of-range → 0,
    /// matching “computed but never dereferenced” C pointers).
    #[inline]
    fn pixel_signed(&self, x: isize, y: isize) -> [u8; 4] {
        if x < 0 || y < 0 {
            return [0; 4];
        }
        self.pixel(x as usize, y as usize)
    }
}

/// Planar YUV(A) 4:2:0 image with tight per-plane strides, standing in for
/// `AV_PIX_FMT_YUV420P` / `AV_PIX_FMT_YUVA420P` frames.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
struct YuvaImage {
    format: i32,
    width: usize,
    height: usize,
    planes: [Vec<u8>; 4],
    linesize: [usize; 4],
}

impl YuvaImage {
    fn alloc(format: i32, width: usize, height: usize) -> Self {
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        let n = if format == AV_PIX_FMT_YUVA420P { 4 } else { 3 };
        let dims = [(width, height), (cw, ch), (cw, ch), (width, height)];
        let mut planes: [Vec<u8>; 4] = Default::default();
        let mut linesize = [0usize; 4];
        for i in 0..n {
            planes[i] = vec![0u8; dims[i].0 * dims[i].1];
            linesize[i] = dims[i].0;
        }
        Self {
            format,
            width,
            height,
            planes,
            linesize,
        }
    }

    /// Wrap a VP8-produced YUV420P `AVFrame` and add an (empty) alpha plane.
    fn from_yuv420p_frame(f: &AVFrame) -> Result<Self, i32> {
        let w = f.width;
        let h = f.height;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (w, h) = (w as usize, h as usize);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let dims = [(w, h), (cw, ch), (cw, ch), (w, h)];
        let mut out = Self::alloc(AV_PIX_FMT_YUVA420P, w, h);
        for i in 0..3 {
            let stride = f.linesize[i].max(0) as usize;
            let (pw, ph) = dims[i];
            let src = f.plane(i);
            if stride < pw || src.len() < stride.saturating_mul(ph) {
                return Err(AVERROR_INVALIDDATA);
            }
            for y in 0..ph {
                out.planes[i][y * pw..(y + 1) * pw]
                    .copy_from_slice(&src[y * stride..y * stride + pw]);
            }
        }
        out.planes[3] = vec![0u8; w * h];
        out.linesize[3] = w;
        Ok(out)
    }

    fn nb_components(&self) -> usize {
        if self.format == AV_PIX_FMT_YUVA420P {
            4
        } else {
            3
        }
    }
}

// ============================================================================
// bytestream2 analogue
// ============================================================================

/// Safe `GetByteContext` analogue: every read past the end returns 0 without
/// advancing, and `skip` clamps at the end (bytestream2 semantics).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn get_byte(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    fn get_le24(&mut self) -> u32 {
        let b0 = u32::from(self.get_byte());
        let b1 = u32::from(self.get_byte());
        let b2 = u32::from(self.get_byte());
        b0 | (b1 << 8) | (b2 << 16)
    }

    fn get_le32(&mut self) -> u32 {
        let b0 = u32::from(self.get_byte());
        let b1 = u32::from(self.get_byte());
        let b2 = u32::from(self.get_byte());
        let b3 = u32::from(self.get_byte());
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.data.len());
    }

    /// Slice of the next `n` bytes (clamped to what is left) without moving.
    fn peek(&self, n: usize) -> &'a [u8] {
        let end = self.pos.saturating_add(n).min(self.data.len());
        &self.data[self.pos..end]
    }
}

// ============================================================================
// Huffman decoding (huff_reader_* in webp.c)
// ============================================================================

/// Canonical Huffman decode table. Codes are the WebP/DEFLATE canonical
/// assignment; bits are consumed one at a time and accumulated MSB-first,
/// exactly matching `ff_vlc_init_from_lengths(..., VLC_INIT_OUTPUT_LE)` +
/// `get_vlc2` on the LSB-first bitstream.
#[derive(Clone, Default, Debug)]
struct CanonHuff {
    first_code: [u32; MAX_HUFFMAN_CODE_LENGTH + 1],
    first_index: [u32; MAX_HUFFMAN_CODE_LENGTH + 1],
    count: [u32; MAX_HUFFMAN_CODE_LENGTH + 1],
    symbols: Vec<u16>,
}

impl CanonHuff {
    fn get_symbol(&self, gb: &mut GetBitContext<'_>) -> i32 {
        let mut code: u32 = 0;
        for len in 1..=MAX_HUFFMAN_CODE_LENGTH {
            code = (code << 1) | gb.get_bits_le(1);
            let cnt = self.count[len];
            if cnt > 0 {
                let first = self.first_code[len];
                if code >= first && code - first < cnt {
                    let idx = (self.first_index[len] + (code - first)) as usize;
                    return i32::from(self.symbols[idx]);
                }
            }
        }
        -1
    }
}

/// `HuffReader`.
#[derive(Clone, Default, Debug)]
struct HuffReader {
    simple: bool,
    nb_symbols: i32,
    simple_symbols: [u16; 2],
    huff: CanonHuff,
    has_huff: bool,
}

impl HuffReader {
    fn get_symbol(&self, gb: &mut GetBitContext<'_>) -> i32 {
        if self.simple {
            if self.nb_symbols == 1 {
                i32::from(self.simple_symbols[0])
            } else {
                i32::from(self.simple_symbols[gb.get_bits_le(1) as usize])
            }
        } else if self.has_huff {
            self.huff.get_symbol(gb)
        } else {
            -1
        }
    }
}

/// `huff_reader_build_canonical`: count-sort symbols by code length and build
/// the decode table. `len_counts` is transformed into offsets in place
/// (upstream contract).
fn huff_reader_build_canonical(
    r: &mut HuffReader,
    code_lengths: &[u8],
    len_counts: &mut [u16; MAX_HUFFMAN_CODE_LENGTH + 1],
    alphabet_size: usize,
) -> Result<(), i32> {
    let mut nb_codes: u32 = 0;
    for len in 1..=MAX_HUFFMAN_CODE_LENGTH {
        let cnt = u32::from(len_counts[len]);
        len_counts[len] = nb_codes as u16;
        nb_codes += cnt;
    }

    let mut syms = vec![0u16; nb_codes as usize];
    let mut lens = vec![0u8; nb_codes as usize];
    for sym in 0..alphabet_size {
        let cl = code_lengths[sym];
        if cl != 0 {
            let idx = len_counts[cl as usize] as usize;
            len_counts[cl as usize] += 1;
            syms[idx] = sym as u16;
            lens[idx] = cl;
        }
    }

    if nb_codes == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if nb_codes == 1 {
        r.nb_symbols = 1;
        r.simple = true;
        r.simple_symbols[0] = syms[0];
        return Ok(());
    }

    let mut count = [0u32; MAX_HUFFMAN_CODE_LENGTH + 1];
    for &l in &lens {
        count[l as usize] += 1;
    }

    let mut first_code = [0u32; MAX_HUFFMAN_CODE_LENGTH + 1];
    let mut code: u32 = 0;
    for len in 1..=MAX_HUFFMAN_CODE_LENGTH {
        first_code[len] = code;
        if code + count[len] > (1u32 << len) {
            // over-subscribed code (ff_vlc_init_from_lengths errors out)
            return Err(AVERROR_INVALIDDATA);
        }
        code = (code + count[len]) << 1;
    }

    let mut first_index = [0u32; MAX_HUFFMAN_CODE_LENGTH + 1];
    let mut idx: u32 = 0;
    for len in 1..=MAX_HUFFMAN_CODE_LENGTH {
        first_index[len] = idx;
        idx += count[len];
    }

    r.huff = CanonHuff {
        first_code,
        first_index,
        count,
        symbols: syms,
    };
    r.has_huff = true;
    r.simple = false;
    Ok(())
}

/// `read_huffman_code_simple`.
fn read_huffman_code_simple(gb: &mut GetBitContext<'_>, hc: &mut HuffReader) {
    hc.nb_symbols = gb.get_bits_le(1) as i32 + 1;
    if gb.get_bits_le(1) != 0 {
        hc.simple_symbols[0] = gb.get_bits_le(8) as u16;
    } else {
        hc.simple_symbols[0] = gb.get_bits_le(1) as u16;
    }
    if hc.nb_symbols == 2 {
        hc.simple_symbols[1] = gb.get_bits_le(8) as u16;
    }
    hc.simple = true;
    hc.has_huff = false;
}

/// `read_huffman_code_normal`.
fn read_huffman_code_normal(
    gb: &mut GetBitContext<'_>,
    hc: &mut HuffReader,
    alphabet_size: usize,
) -> Result<(), i32> {
    let mut code_len_hc = HuffReader::default();
    let mut code_length_code_lengths = [0u8; NUM_CODE_LENGTH_CODES];
    let mut len_counts = [0u16; MAX_HUFFMAN_CODE_LENGTH + 1];

    let num_codes = 4 + gb.get_bits_le(4) as usize;
    debug_assert!(num_codes <= NUM_CODE_LENGTH_CODES);
    for i in 0..num_codes {
        let len = gb.get_bits_le(3) as u8;
        code_length_code_lengths[CODE_LENGTH_CODE_ORDER[i]] = len;
        len_counts[len as usize] += 1;
    }

    let mut max_symbol: i32;
    if gb.get_bits_le(1) != 0 {
        let bits = 2 + 2 * gb.get_bits_le(3) as i32;
        max_symbol = 2 + gb.get_bits_le(bits) as i32;
        if max_symbol > alphabet_size as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        max_symbol = alphabet_size as i32;
    }

    huff_reader_build_canonical(
        &mut code_len_hc,
        &code_length_code_lengths,
        &mut len_counts,
        NUM_CODE_LENGTH_CODES,
    )?;

    let mut code_lengths = vec![0u8; alphabet_size];
    let mut prev_code_len: i32 = 8;
    let mut symbol: usize = 0;
    len_counts = [0u16; MAX_HUFFMAN_CODE_LENGTH + 1];
    while symbol < alphabet_size {
        if max_symbol == 0 {
            break;
        }
        max_symbol -= 1;
        let code_len = code_len_hc.get_symbol(gb);
        if (0..16).contains(&code_len) {
            // literal code length
            code_lengths[symbol] = code_len as u8;
            symbol += 1;
            len_counts[code_len as usize] += 1;
            if code_len != 0 {
                prev_code_len = code_len;
            }
        } else {
            let (repeat, length): (i32, i32) = match code_len {
                16 => (3 + gb.get_bits_le(2) as i32, prev_code_len),
                17 => (3 + gb.get_bits_le(3) as i32, 0),
                18 => (11 + gb.get_bits_le(7) as i32, 0),
                _ => return Err(AVERROR_INVALIDDATA),
            };
            if code_len == 16 {
                len_counts[length as usize] += repeat as u16;
            }
            if symbol + repeat as usize > alphabet_size {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..repeat {
                code_lengths[symbol] = length as u8;
                symbol += 1;
            }
        }
    }

    huff_reader_build_canonical(hc, &code_lengths[..symbol], &mut len_counts, symbol)
}

// ============================================================================
// WebP context (webp.c WebPContext)
// ============================================================================

/// `ImageContext`.
#[derive(Clone, Default)]
struct ImageContext {
    frame: ArgbImage,
    color_cache_bits: i32,
    color_cache: Vec<u32>,
    nb_huffman_groups: i32,
    huffman_groups: Vec<HuffReader>,
    size_reduction: i32,
    is_alpha_primary: bool,
}

impl ImageContext {
    /// `image_ctx_free`: drop buffers and reset the context.
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// `WebPContext` (minus the VP8 context, held separately).
struct WebpState {
    width: i32,
    height: i32,
    has_alpha: bool,
    alpha_compression: AlphaCompression,
    alpha_filter: AlphaFilter,
    alpha_data: Vec<u8>,
    nb_transforms: usize,
    transforms: [TransformType; 4],
    reduced_width: i32,
    nb_huffman_groups: i32,
    image: [ImageContext; IMAGE_ROLE_NB],
    vp8: Option<Vp8Decoder>,
}

impl Default for WebpState {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            has_alpha: false,
            alpha_compression: AlphaCompression::None,
            alpha_filter: AlphaFilter::None,
            alpha_data: Vec::new(),
            nb_transforms: 0,
            transforms: [TransformType::Predictor; 4],
            reduced_width: 0,
            nb_huffman_groups: 0,
            image: std::array::from_fn(|_| ImageContext::default()),
            vp8: None,
        }
    }
}

impl WebpState {
    /// `update_canvas_size` (logging of mismatches is not ported).
    fn update_canvas_size(&mut self, w: i32, h: i32) {
        self.width = w;
        self.height = h;
    }

    /// Lazily initialise the embedded VP8 decoder (`ff_vp8_decode_init` with
    /// `actually_webp = 1`, i.e. codec_tag "WEBP").
    fn vp8_decoder(&mut self) -> Result<&mut Vp8Decoder, i32> {
        if self.vp8.is_none() {
            let mut dec = Vp8Decoder::new();
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8);
            par.codec_tag = u32::from_le_bytes(*b"WEBP");
            dec.open(&par)?;
            self.vp8 = Some(dec);
        }
        Ok(self.vp8.as_mut().expect("just initialised"))
    }

    /// Decode one VP8 chunk through the registered VP8 decoder.
    fn vp8_decode_chunk(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let dec = self.vp8_decoder()?;
        let pkt = AVPacket::new(data);
        dec.send_packet(Some(&pkt))?;
        // !got_frame (invisible frame / no output) is AVERROR_INVALIDDATA upstream.
        dec.receive_frame().map_err(|_| AVERROR_INVALIDDATA)
    }

    // ------------------------------------------------------------------
    // Lossless (VP8L) decoding
    // ------------------------------------------------------------------

    /// `vp8_lossless_decode_frame`: returns the decoded ARGB primary image.
    fn decode_lossless(&mut self, data: &[u8], is_alpha_chunk: bool) -> Result<ArgbImage, i32> {
        let mut gb = GetBitContext::init_get_bits(data);

        let (w, h): (usize, usize);
        if !is_alpha_chunk {
            if gb.get_bits_le(8) != 0x2F {
                return Err(AVERROR_INVALIDDATA);
            }
            w = gb.get_bits_le(14) as usize + 1;
            h = gb.get_bits_le(14) as usize + 1;

            self.update_canvas_size(w as i32, h as i32);
            // ff_set_dimensions → av_image_check_size2
            if !image_size_ok(w as i64, h as i64) {
                return Err(averror(22)); // AVERROR(EINVAL)
            }

            self.has_alpha = gb.get_bits_le(1) != 0;

            if gb.get_bits_le(3) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            if self.width <= 0 || self.height <= 0 {
                return Err(AVERROR_BUG);
            }
            w = self.width as usize;
            h = self.height as usize;
        }

        let ret = self.parse_and_decode_lossless(&mut gb, w, h, is_alpha_chunk);
        // free_and_return: reset every image context
        for ctx in &mut self.image {
            ctx.reset();
        }
        ret
    }

    fn parse_and_decode_lossless(
        &mut self,
        gb: &mut GetBitContext<'_>,
        w: usize,
        h: usize,
        is_alpha_chunk: bool,
    ) -> Result<ArgbImage, i32> {
        // parse transformations
        self.nb_transforms = 0;
        self.reduced_width = self.width;
        let mut used: u32 = 0;
        while gb.get_bits_le(1) != 0 {
            let transform = TransformType::from_bits(gb.get_bits_le(2));
            let idx = match transform {
                TransformType::Predictor => 0,
                TransformType::Color => 1,
                TransformType::SubtractGreen => 2,
                TransformType::ColorIndexing => 3,
            };
            if used & (1 << idx) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            used |= 1 << idx;
            self.transforms[self.nb_transforms] = transform;
            self.nb_transforms += 1;
            match transform {
                TransformType::Predictor => self.parse_transform_predictor(gb)?,
                TransformType::Color => self.parse_transform_color(gb)?,
                TransformType::ColorIndexing => self.parse_transform_color_indexing(gb)?,
                TransformType::SubtractGreen => {}
            }
        }

        // decode primary image
        self.image[ImageRole::Argb as usize].is_alpha_primary = is_alpha_chunk;
        self.decode_entropy_coded_image(gb, ImageRole::Argb, w, h)?;

        // apply transformations in reverse order
        let mut i = self.nb_transforms;
        while i > 0 {
            i -= 1;
            match self.transforms[i] {
                TransformType::Predictor => self.apply_predictor_transform()?,
                TransformType::Color => self.apply_color_transform()?,
                TransformType::SubtractGreen => self.apply_subtract_green_transform()?,
                TransformType::ColorIndexing => self.apply_color_indexing_transform()?,
            }
        }

        Ok(std::mem::take(&mut self.image[ImageRole::Argb as usize].frame))
    }

    /// `PARSE_BLOCK_SIZE(w, h)`.
    fn parse_block_size(&self, gb: &mut GetBitContext<'_>) -> (i32, usize, usize) {
        let block_bits = gb.get_bits_le(3) as i32 + 2;
        let w = self.reduced_width.max(0) as u64;
        let h = self.height.max(0) as u64;
        let a = 1u64 << block_bits;
        let blocks_w = ((w + a - 1) & !(a - 1)) >> block_bits;
        let blocks_h = ((h + a - 1) & !(a - 1)) >> block_bits;
        (block_bits, blocks_w as usize, blocks_h as usize)
    }

    /// `decode_entropy_image`.
    fn decode_entropy_image(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let (block_bits, blocks_w, blocks_h) = self.parse_block_size(gb);
        self.decode_entropy_coded_image(gb, ImageRole::Entropy, blocks_w, blocks_h)?;
        self.image[ImageRole::Entropy as usize].size_reduction = block_bits;

        let ent = &self.image[ImageRole::Entropy as usize].frame;
        let mut max: i32 = 0;
        for y in 0..ent.height {
            for x in 0..ent.width {
                let p0 = i32::from(ent.comp(x, y, 1));
                let p1 = i32::from(ent.comp(x, y, 2));
                max = max.max(p0 << 8 | p1);
            }
        }
        self.nb_huffman_groups = max + 1;
        Ok(())
    }

    /// `parse_transform_predictor`.
    fn parse_transform_predictor(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let (block_bits, blocks_w, blocks_h) = self.parse_block_size(gb);
        self.decode_entropy_coded_image(gb, ImageRole::Predictor, blocks_w, blocks_h)?;
        self.image[ImageRole::Predictor as usize].size_reduction = block_bits;
        Ok(())
    }

    /// `parse_transform_color`.
    fn parse_transform_color(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let (block_bits, blocks_w, blocks_h) = self.parse_block_size(gb);
        self.decode_entropy_coded_image(gb, ImageRole::ColorTransform, blocks_w, blocks_h)?;
        self.image[ImageRole::ColorTransform as usize].size_reduction = block_bits;
        Ok(())
    }

    /// `parse_transform_color_indexing`.
    fn parse_transform_color_indexing(
        &mut self,
        gb: &mut GetBitContext<'_>,
    ) -> Result<(), i32> {
        let index_size = gb.get_bits_le(8) as usize + 1;
        let width_bits: i32 = if index_size <= 2 {
            3
        } else if index_size <= 4 {
            2
        } else if index_size <= 16 {
            1
        } else {
            0
        };

        self.decode_entropy_coded_image(gb, ImageRole::ColorIndexing, index_size, 1)?;

        self.image[ImageRole::ColorIndexing as usize].size_reduction = width_bits;
        if width_bits > 0 {
            self.reduced_width = (self.width + ((1 << width_bits) - 1)) >> width_bits;
        }

        // color index values are delta-coded
        let pal = &mut self.image[ImageRole::ColorIndexing as usize].frame;
        let n = pal.width * 4;
        for i in 4..n {
            pal.data[i] = pal.data[i].wrapping_add(pal.data[i - 4]);
        }
        Ok(())
    }

    /// `get_huffman_group` (returns the base index into `huffman_groups`).
    fn huffman_group(&self, role_idx: usize, x: usize, y: usize) -> usize {
        let gimg = &self.image[ImageRole::Entropy as usize];
        let mut group = 0usize;
        if gimg.size_reduction > 0 {
            let group_x = x >> gimg.size_reduction;
            let group_y = y >> gimg.size_reduction;
            let g0 = usize::from(gimg.frame.comp(group_x, group_y, 1));
            let g1 = usize::from(gimg.frame.comp(group_x, group_y, 2));
            group = g0 << 8 | g1;
        }
        let nb = self.image[role_idx].huffman_groups.len() / HUFFMAN_CODES_PER_META_CODE;
        if nb == 0 {
            return 0;
        }
        // C indexes out of bounds here on malformed data; clamp safely.
        group.min(nb - 1) * HUFFMAN_CODES_PER_META_CODE
    }

    /// `decode_entropy_coded_image`.
    fn decode_entropy_coded_image(
        &mut self,
        gb: &mut GetBitContext<'_>,
        role: ImageRole,
        w: usize,
        h: usize,
    ) -> Result<(), i32> {
        let ri = role as usize;
        self.image[ri].frame = ArgbImage::new(w, h);

        if gb.get_bits_le(1) != 0 {
            let bits = gb.get_bits_le(4) as i32;
            if !(1..=MAX_CACHE_BITS).contains(&bits) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.image[ri].color_cache_bits = bits;
            self.image[ri].color_cache = vec![0u32; 1usize << bits];
        } else {
            self.image[ri].color_cache_bits = 0;
            self.image[ri].color_cache = Vec::new();
        }
        self.image[ri].nb_huffman_groups = 1;
        if role == ImageRole::Argb && gb.get_bits_le(1) != 0 {
            self.decode_entropy_image(gb)?;
            self.image[ri].nb_huffman_groups = self.nb_huffman_groups;
        }
        let nb_groups = self.image[ri].nb_huffman_groups.max(0) as usize;
        self.image[ri].huffman_groups =
            vec![HuffReader::default(); nb_groups * HUFFMAN_CODES_PER_META_CODE];

        for i in 0..nb_groups {
            for j in 0..HUFFMAN_CODES_PER_META_CODE {
                let mut alphabet_size = ALPHABET_SIZES[j];
                if j == 0 && self.image[ri].color_cache_bits > 0 {
                    alphabet_size += 1 << self.image[ri].color_cache_bits;
                }
                if gb.get_bits_le(1) != 0 {
                    read_huffman_code_simple(gb, &mut self.image[ri].huffman_groups[i * 5 + j]);
                } else {
                    read_huffman_code_normal(
                        gb,
                        &mut self.image[ri].huffman_groups[i * 5 + j],
                        alphabet_size as usize,
                    )?;
                }
            }
        }

        let width = if role == ImageRole::Argb {
            self.reduced_width.max(0) as usize
        } else {
            self.image[ri].frame.width
        };
        if width == 0 {
            // unreachable for valid streams; guards against a non-advancing loop
            return Err(AVERROR_INVALIDDATA);
        }

        // Detach the frame so `self.image[ri]` (huffman groups, color cache)
        // stays borrowable while pixels are written.
        let mut frame = std::mem::take(&mut self.image[ri].frame);
        let mut x: usize = 0;
        let mut y: usize = 0;
        let res = self.decode_entropy_pixels(gb, ri, &mut frame, width, &mut x, &mut y);
        self.image[ri].frame = frame;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_entropy_pixels(
        &mut self,
        gb: &mut GetBitContext<'_>,
        ri: usize,
        frame: &mut ArgbImage,
        width: usize,
        x: &mut usize,
        y: &mut usize,
    ) -> Result<(), i32> {
        while *y < frame.height {
            if gb.bits_left() < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let base = self.huffman_group(ri, *x, *y);
            let v = self.image[ri].huffman_groups[base].get_symbol(gb);
            if v < NUM_LITERAL_CODES {
                let mut px = [0u8; 4];
                px[2] = v as u8;
                px[1] = self.image[ri].huffman_groups[base + 1].get_symbol(gb) as u8;
                px[3] = self.image[ri].huffman_groups[base + 2].get_symbol(gb) as u8;
                px[0] = self.image[ri].huffman_groups[base + 3].get_symbol(gb) as u8;
                frame.set_pixel(*x, *y, px);
                let bits = self.image[ri].color_cache_bits;
                if bits > 0 {
                    color_cache_put(&mut self.image[ri].color_cache, bits, rb32(&px));
                }
                *x += 1;
                if *x == width {
                    *x = 0;
                    *y += 1;
                }
            } else if v < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
                // LZ77 backwards mapping
                let prefix_code = v - NUM_LITERAL_CODES;
                let length: usize = if prefix_code < 4 {
                    (prefix_code + 1) as usize
                } else {
                    let extra_bits = (prefix_code - 2) >> 1;
                    // C precedence: `2 + (prefix & 1) << extra` == `(2 + (prefix&1)) << extra`
                    let offset = (2 + (prefix_code & 1)) << extra_bits;
                    (offset + gb.get_bits_le(extra_bits) as i32 + 1) as usize
                };
                let prefix_code = self.image[ri].huffman_groups[base + 4].get_symbol(gb);
                if !(0..=39).contains(&prefix_code) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut distance: i32 = if prefix_code < 4 {
                    prefix_code + 1
                } else {
                    let extra_bits = (prefix_code - 2) >> 1;
                    let offset = (2 + (prefix_code & 1)) << extra_bits;
                    offset + gb.get_bits_le(extra_bits) as i32 + 1
                };

                if distance <= NUM_SHORT_DISTANCES {
                    let xi = LZ77_DISTANCE_OFFSETS[(distance - 1) as usize][0];
                    let yi = LZ77_DISTANCE_OFFSETS[(distance - 1) as usize][1];
                    distance = (xi + yi * width as i32).max(1);
                } else {
                    distance -= NUM_SHORT_DISTANCES;
                }

                let mut ref_x: i64 = *x as i64;
                let mut ref_y: i64 = *y as i64;
                let mut distance: i64 = i64::from(distance);
                if distance <= *x as i64 {
                    ref_x -= distance;
                    distance = 0;
                } else {
                    ref_x = 0;
                    distance -= *x as i64;
                }
                while distance >= width as i64 {
                    ref_y -= 1;
                    distance -= width as i64;
                }
                if distance > 0 {
                    ref_x = width as i64 - distance;
                    ref_y -= 1;
                }
                ref_x = ref_x.max(0);
                ref_y = ref_y.max(0);

                if ref_y == *y as i64 && ref_x >= *x as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }

                for _ in 0..length {
                    let px = frame.pixel(ref_x as usize, ref_y as usize);
                    frame.set_pixel(*x, *y, px);
                    let bits = self.image[ri].color_cache_bits;
                    if bits > 0 {
                        color_cache_put(&mut self.image[ri].color_cache, bits, rb32(&px));
                    }
                    *x += 1;
                    ref_x += 1;
                    if *x == width {
                        *x = 0;
                        *y += 1;
                    }
                    if ref_x as usize == width {
                        ref_x = 0;
                        ref_y += 1;
                    }
                    if *y == frame.height || ref_y as usize == frame.height {
                        break;
                    }
                }
            } else {
                // read from color cache
                let cache_idx = v - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
                let bits = self.image[ri].color_cache_bits;
                if bits == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if cache_idx < 0 || cache_idx >= 1 << bits {
                    return Err(AVERROR_INVALIDDATA);
                }
                let val = self.image[ri].color_cache[cache_idx as usize];
                let mut px = [0u8; 4];
                wb32(&mut px, val);
                frame.set_pixel(*x, *y, px);
                *x += 1;
                if *x == width {
                    *x = 0;
                    *y += 1;
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Inverse transforms
    // ------------------------------------------------------------------

    /// `apply_predictor_transform`.
    fn apply_predictor_transform(&mut self) -> Result<(), i32> {
        let pred = std::mem::take(&mut self.image[ImageRole::Predictor as usize].frame);
        let mut frame = std::mem::take(&mut self.image[ImageRole::Argb as usize].frame);
        let sr = self.image[ImageRole::Predictor as usize]
            .size_reduction
            .max(0) as usize;
        let rw = self.reduced_width.max(0) as usize;

        for y in 0..frame.height {
            for x in 0..rw {
                let tx = x >> sr;
                let ty = y >> sr;
                let mut m = i32::from(pred.comp(tx, ty, 2));
                if x == 0 {
                    m = if y == 0 { 0 } else { 2 };
                } else if y == 0 {
                    m = 1;
                }
                if m > 13 {
                    self.image[ImageRole::Argb as usize].frame = frame;
                    self.image[ImageRole::Predictor as usize].frame = pred;
                    return Err(AVERROR_INVALIDDATA);
                }
                inverse_prediction(&mut frame, m, x, y);
            }
        }

        self.image[ImageRole::Argb as usize].frame = frame;
        self.image[ImageRole::Predictor as usize].frame = pred;
        Ok(())
    }

    /// `apply_color_transform`.
    fn apply_color_transform(&mut self) -> Result<(), i32> {
        let cimg = std::mem::take(&mut self.image[ImageRole::ColorTransform as usize].frame);
        let mut frame = std::mem::take(&mut self.image[ImageRole::Argb as usize].frame);
        let sr = self.image[ImageRole::ColorTransform as usize]
            .size_reduction
            .max(0) as usize;
        let rw = self.reduced_width.max(0) as usize;

        for y in 0..frame.height {
            for x in 0..rw {
                let cp = cimg.pixel(x >> sr, y >> sr);
                let p = &mut frame.data[y * frame.stride + 4 * x..][..4];
                p[1] = p[1].wrapping_add(color_transform_delta(cp[3], p[2]));
                p[3] = p[3].wrapping_add(
                    color_transform_delta(cp[2], p[2])
                        .wrapping_add(color_transform_delta(cp[1], p[1])),
                );
            }
        }

        self.image[ImageRole::Argb as usize].frame = frame;
        self.image[ImageRole::ColorTransform as usize].frame = cimg;
        Ok(())
    }

    /// `apply_subtract_green_transform`.
    fn apply_subtract_green_transform(&mut self) -> Result<(), i32> {
        let mut frame = std::mem::take(&mut self.image[ImageRole::Argb as usize].frame);
        let rw = self.reduced_width.max(0) as usize;
        for y in 0..frame.height {
            for x in 0..rw {
                let p = &mut frame.data[y * frame.stride + 4 * x..][..4];
                p[1] = p[1].wrapping_add(p[2]);
                p[3] = p[3].wrapping_add(p[2]);
            }
        }
        self.image[ImageRole::Argb as usize].frame = frame;
        Ok(())
    }

    /// `apply_color_indexing_transform`.
    fn apply_color_indexing_transform(&mut self) -> Result<(), i32> {
        let pal = std::mem::take(&mut self.image[ImageRole::ColorIndexing as usize].frame);
        let mut frame = std::mem::take(&mut self.image[ImageRole::Argb as usize].frame);
        let size_reduction = self.image[ImageRole::ColorIndexing as usize]
            .size_reduction
            .max(0) as usize;

        if size_reduction > 0 {
            // undo pixel packing
            let pixel_bits = 8 >> size_reduction;
            let stride = frame.stride;
            let mut line = vec![0u8; stride];
            for y in 0..frame.height {
                line.copy_from_slice(&frame.data[y * stride..(y + 1) * stride]);
                let mut gb_g = GetBitContext::init_get_bits(&line);
                gb_g.skip_bits(16);
                let mut i = 0usize;
                for x in 0..frame.width {
                    let v = gb_g.get_bits_le(pixel_bits);
                    frame.data[y * stride + 4 * x + 2] = v as u8;
                    i += 1;
                    if i == 1 << size_reduction {
                        gb_g.skip_bits(24);
                        i = 0;
                    }
                }
            }
            self.reduced_width = self.width;
        }

        // switch to local palette if it's worth initializing it
        if frame.height.saturating_mul(frame.width) > 300 {
            let mut palette = [0u8; MAX_PALETTE_SIZE * 4];
            let size = (pal.width * 4).min(MAX_PALETTE_SIZE * 4);
            palette[..size].copy_from_slice(&pal.data[..size]);
            for y in 0..frame.height {
                for x in 0..frame.width {
                    let i = frame.data[y * frame.stride + 4 * x + 2] as usize;
                    let px = [
                        palette[4 * i],
                        palette[4 * i + 1],
                        palette[4 * i + 2],
                        palette[4 * i + 3],
                    ];
                    frame.set_pixel(x, y, px);
                }
            }
        } else {
            for y in 0..frame.height {
                for x in 0..frame.width {
                    let i = frame.data[y * frame.stride + 4 * x + 2] as usize;
                    if i >= pal.width {
                        frame.set_pixel(x, y, [0; 4]);
                    } else {
                        let px = pal.pixel(i, 0);
                        frame.set_pixel(x, y, px);
                    }
                }
            }
        }

        self.image[ImageRole::Argb as usize].frame = frame;
        self.image[ImageRole::ColorIndexing as usize].frame = pal;
        Ok(())
    }
}

/// `color_cache_put`: `cache_idx = (0x1E35A7BD * c) >> (32 - bits)` with
/// wrapping 32-bit multiply.
#[inline]
fn color_cache_put(cache: &mut [u32], bits: i32, c: u32) {
    let idx = (0x1E35_A7BDu32.wrapping_mul(c) >> (32 - bits)) as usize;
    if let Some(slot) = cache.get_mut(idx) {
        *slot = c;
    }
}

/// `color_transform_delta`.
#[inline]
fn color_transform_delta(color_pred: u8, color: u8) -> u8 {
    ((u8_to_s8(color_pred) * u8_to_s8(color)) >> 5) as u8
}

// ============================================================================
// Predictor inverse functions (inv_predict_*)
// ============================================================================

/// `inverse_prediction` for one pixel, applied in place (raster order).
fn inverse_prediction(frame: &mut ArgbImage, m: i32, x: usize, y: usize) {
    let dec = frame.pixel(x, y);
    let p_l = frame.pixel_signed(x as isize - 1, y as isize);
    let p_tl = frame.pixel_signed(x as isize - 1, y as isize - 1);
    let p_t = frame.pixel_signed(x as isize, y as isize - 1);
    let p_tr = if x + 1 == frame.width {
        frame.pixel_signed(0, y as isize)
    } else {
        frame.pixel_signed(x as isize + 1, y as isize - 1)
    };

    let p = inverse_predict(m, p_l, p_tl, p_t, p_tr);
    let mut out = [0u8; 4];
    for c in 0..4 {
        out[c] = dec[c].wrapping_add(p[c]);
    }
    frame.set_pixel(x, y, out);
}

/// The 14 prediction modes, computing in `int` and truncating to `uint8_t`
/// exactly like the C helpers.
fn inverse_predict(
    m: i32,
    p_l: [u8; 4],
    p_tl: [u8; 4],
    p_t: [u8; 4],
    p_tr: [u8; 4],
) -> [u8; 4] {
    match m {
        // PRED_MODE_BLACK: AV_WB32(p, 0xFF000000)
        0 => [0xFF, 0, 0, 0],
        // PRED_MODE_L
        1 => p_l,
        // PRED_MODE_T
        2 => p_t,
        // PRED_MODE_TR
        3 => p_tr,
        // PRED_MODE_TL
        4 => p_tl,
        // PRED_MODE_AVG_T_AVG_L_TR
        5 => avg_then_avg(p_t, p_l, p_tr),
        // PRED_MODE_AVG_L_TL
        6 => avg(p_l, p_tl),
        // PRED_MODE_AVG_L_T
        7 => avg(p_l, p_t),
        // PRED_MODE_AVG_TL_T
        8 => avg(p_tl, p_t),
        // PRED_MODE_AVG_T_TR
        9 => avg(p_t, p_tr),
        // PRED_MODE_AVG_AVG_L_TL_AVG_T_TR
        10 => avg_then_avg_10(p_l, p_tl, p_t, p_tr),
        // PRED_MODE_SELECT
        11 => {
            let mut diff = 0i32;
            for c in 0..4 {
                diff += (i32::from(p_l[c]) - i32::from(p_tl[c])).abs()
                    - (i32::from(p_t[c]) - i32::from(p_tl[c])).abs();
            }
            if diff <= 0 {
                p_t
            } else {
                p_l
            }
        }
        // PRED_MODE_ADD_SUBTRACT_FULL
        12 => {
            let mut out = [0u8; 4];
            for c in 0..4 {
                out[c] = av_clip_uint8(i32::from(p_l[c]) + i32::from(p_t[c]) - i32::from(p_tl[c]));
            }
            out
        }
        // PRED_MODE_ADD_SUBTRACT_HALF
        13 => {
            let mut out = [0u8; 4];
            for c in 0..4 {
                out[c] = clamp_add_subtract_half(
                    i32::from(p_l[c]),
                    i32::from(p_t[c]),
                    i32::from(p_tl[c]),
                );
            }
            out
        }
        _ => [0; 4],
    }
}

#[inline]
fn avg(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    let mut out = [0u8; 4];
    for c in 0..4 {
        out[c] = ((i32::from(a[c]) + i32::from(b[c])) >> 1) as u8;
    }
    out
}

#[inline]
fn avg_then_avg(t: [u8; 4], l: [u8; 4], tr: [u8; 4]) -> [u8; 4] {
    let mut out = [0u8; 4];
    for c in 0..4 {
        out[c] =
            ((i32::from(t[c]) + ((i32::from(l[c]) + i32::from(tr[c])) >> 1)) >> 1) as u8;
    }
    out
}

#[inline]
fn avg_then_avg_10(l: [u8; 4], tl: [u8; 4], t: [u8; 4], tr: [u8; 4]) -> [u8; 4] {
    let mut out = [0u8; 4];
    for c in 0..4 {
        out[c] = ((((i32::from(l[c]) + i32::from(tl[c])) >> 1)
            + ((i32::from(t[c]) + i32::from(tr[c])) >> 1))
            >> 1) as u8;
    }
    out
}

#[inline]
fn clamp_add_subtract_half(a: i32, b: i32, c: i32) -> u8 {
    let d = (a + b) >> 1;
    av_clip_uint8(d + (d - c) / 2)
}

// ============================================================================
// Lossy (VP8) path + alpha chunk
// ============================================================================

/// Public decoded image: pixel format plus tight planes.
#[derive(Clone, Debug, Default)]
pub struct WebpImage {
    /// `AVPixelFormat` (ARGB, YUV420P or YUVA420P).
    pub format: i32,
    pub width: i32,
    pub height: i32,
    pub planes: [Vec<u8>; 4],
    pub linesize: [i32; 4],
    /// Lossless transforms in bitstream order (diagnostic; upstream keeps
    /// them in `WebPContext` only): 0 predictor, 1 color, 2 subtract green,
    /// 3 color indexing.
    pub transforms: Vec<u8>,
}

impl WebpImage {
    #[must_use]
    pub fn plane(&self, i: usize) -> &[u8] {
        &self.planes[i]
    }

    /// Convert to an `AVFrame` (one `AVBuffer` per plane, tight strides).
    #[must_use]
    pub fn to_av_frame(&self) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = self.format;
        f.width = self.width;
        f.height = self.height;
        for i in 0..4 {
            if !self.planes[i].is_empty() {
                f.buf[i] = Some(AVBuffer::from_bytes(&self.planes[i]));
                f.data_offset[i] = 0;
                f.linesize[i] = self.linesize[i];
            }
        }
        f
    }

    fn from_argb(img: &ArgbImage) -> Self {
        Self {
            format: AV_PIX_FMT_ARGB,
            width: img.width as i32,
            height: img.height as i32,
            planes: [img.data.clone(), Vec::new(), Vec::new(), Vec::new()],
            linesize: [img.stride as i32, 0, 0, 0],
            transforms: Vec::new(),
        }
    }

    fn from_yuv_frame(f: &AVFrame) -> Self {
        let w = f.width.max(0) as usize;
        let h = f.height.max(0) as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let dims = [(w, h), (cw, ch), (cw, ch)];
        let mut img = Self {
            format: AV_PIX_FMT_YUV420P,
            width: f.width,
            height: f.height,
            ..Default::default()
        };
        for (i, &(pw, ph)) in dims.iter().enumerate() {
            let stride = f.linesize[i].max(0) as usize;
            let src = f.plane(i);
            let mut out = Vec::with_capacity(pw * ph);
            for y in 0..ph {
                if stride >= pw && src.len() >= stride * (y + 1) {
                    out.extend_from_slice(&src[y * stride..y * stride + pw]);
                } else {
                    out.resize(out.len() + pw, 0);
                }
            }
            img.planes[i] = out;
            img.linesize[i] = pw as i32;
        }
        img
    }

    fn from_yuva(img: &YuvaImage) -> Self {
        let mut out = Self {
            format: img.format,
            width: img.width as i32,
            height: img.height as i32,
            ..Default::default()
        };
        for i in 0..4 {
            out.planes[i] = img.planes[i].clone();
            out.linesize[i] = img.linesize[i] as i32;
        }
        out
    }
}

impl WebpState {
    /// `vp8_lossy_decode_frame`.
    fn vp8_lossy_decode_frame(&mut self, data: &[u8]) -> Result<WebpImage, i32> {
        let frame = self.vp8_decode_chunk(data)?;
        self.update_canvas_size(frame.width, frame.height);

        if self.has_alpha {
            let mut yuva = YuvaImage::from_yuv420p_frame(&frame)?;
            self.vp8_lossy_decode_alpha(&mut yuva)?;
            Ok(WebpImage::from_yuva(&yuva))
        } else {
            Ok(WebpImage::from_yuv_frame(&frame))
        }
    }

    /// `vp8_lossy_decode_alpha`.
    fn vp8_lossy_decode_alpha(&mut self, p: &mut YuvaImage) -> Result<(), i32> {
        match self.alpha_compression {
            AlphaCompression::None => {
                if self.alpha_data.len() < p.width.saturating_mul(p.height) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let ls = p.linesize[3];
                for y in 0..p.height {
                    let src = &self.alpha_data[y * p.width..(y + 1) * p.width];
                    p.planes[3][y * ls..y * ls + p.width].copy_from_slice(src);
                }
            }
            AlphaCompression::Vp8l => {
                let alpha_data = self.alpha_data.clone();
                let alpha_frame = self.decode_lossless(&alpha_data, true)?;
                let ls = p.linesize[3];
                for y in 0..p.height {
                    for x in 0..p.width {
                        p.planes[3][y * ls + x] = alpha_frame.comp(x, y, 2);
                    }
                }
            }
        }

        if self.alpha_filter != AlphaFilter::None {
            alpha_inverse_prediction(p, self.alpha_filter);
        }
        Ok(())
    }
}

/// `alpha_inverse_prediction`.
fn alpha_inverse_prediction(frame: &mut YuvaImage, m: AlphaFilter) {
    let ls = frame.linesize[3];
    let w = frame.width;
    let h = frame.height;
    if w == 0 || h == 0 || ls < w {
        return;
    }
    let a = &mut frame.planes[3];

    // filter first row using horizontal filter
    for x in 1..w {
        a[x] = a[x].wrapping_add(a[x - 1]);
    }
    // filter first column using vertical filter
    for y in 1..h {
        let i = y * ls;
        a[i] = a[i].wrapping_add(a[i - ls]);
    }
    // filter the rest using the specified filter
    match m {
        AlphaFilter::Horizontal => {
            for y in 1..h {
                for x in 1..w {
                    let i = y * ls + x;
                    a[i] = a[i].wrapping_add(a[i - 1]);
                }
            }
        }
        AlphaFilter::Vertical => {
            for y in 1..h {
                for x in 1..w {
                    let i = y * ls + x;
                    a[i] = a[i].wrapping_add(a[i - ls]);
                }
            }
        }
        AlphaFilter::Gradient => {
            for y in 1..h {
                for x in 1..w {
                    let i = y * ls + x;
                    let pred = i32::from(a[i - 1]) + i32::from(a[i - ls]) - i32::from(a[i - ls - 1]);
                    a[i] = a[i].wrapping_add(av_clip_uint8(pred));
                }
            }
        }
        AlphaFilter::None => {}
    }
}

// ============================================================================
// Still WebP decoder (webp_decode_frame)
// ============================================================================

/// Decode a complete WebP file (still-image `webp` decoder semantics).
///
/// Returns `AV_PIX_FMT_ARGB` for VP8L lossless data, `AV_PIX_FMT_YUV420P` for
/// VP8 lossy data and `AV_PIX_FMT_YUVA420P` when an ALPH chunk was present.
pub fn decode_webp(data: &[u8]) -> Result<WebpImage, i32> {
    let mut s = WebpState::default();
    s.decode_webp_packet(data)
}

impl WebpState {
    fn decode_webp_packet(&mut self, data: &[u8]) -> Result<WebpImage, i32> {
        let mut gb = ByteReader::new(data);
        self.width = 0;
        self.height = 0;
        self.has_alpha = false;
        let mut vp8x_flags: u8 = 0;
        let mut got_frame: Option<WebpImage> = None;

        if gb.bytes_left() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_le32() != u32::from_le_bytes(*b"RIFF") {
            return Err(AVERROR_INVALIDDATA);
        }
        let riff_size = u64::from(gb.get_le32());
        if (gb.bytes_left() as u64) < riff_size {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_le32() != u32::from_le_bytes(*b"WEBP") {
            return Err(AVERROR_INVALIDDATA);
        }

        while gb.bytes_left() > 8 {
            let chunk_type = gb.get_le32();
            let raw_size = u64::from(gb.get_le32());
            if raw_size == u64::from(u32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }
            let chunk_size = raw_size + (raw_size & 1);
            if (gb.bytes_left() as u64) < chunk_size {
                // running out of data (or trailing junk with a bogus size)
                break;
            }
            let payload = gb.peek(chunk_size as usize);

            match &chunk_type.to_le_bytes() {
                b"VP8 " => {
                    if got_frame.is_none() {
                        got_frame = Some(self.vp8_lossy_decode_frame(payload)?);
                    }
                    gb.skip(chunk_size as usize);
                }
                b"VP8L" => {
                    if got_frame.is_none() {
                        let argb = self.decode_lossless(payload, false)?;
                        let mut img = WebpImage::from_argb(&argb);
                        img.transforms = self.transforms[..self.nb_transforms]
                            .iter()
                            .map(|t| t.bits())
                            .collect();
                        got_frame = Some(img);
                    }
                    gb.skip(chunk_size as usize);
                }
                b"VP8X" => {
                    if self.width != 0 || self.height != 0 || got_frame.is_some() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    vp8x_flags = gb.get_byte();
                    gb.skip(3);
                    self.width = gb.get_le24() as i32 + 1;
                    self.height = gb.get_le24() as i32 + 1;
                    if !image_size_ok(i64::from(self.width), i64::from(self.height)) {
                        return Err(averror(22)); // AVERROR(EINVAL)
                    }
                }
                b"ALPH" => {
                    let _ = vp8x_flags & VP8X_FLAG_ALPHA; // upstream only warns
                    if chunk_size == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let alpha_header = gb.get_byte();
                    self.alpha_data = payload[1..].to_vec();
                    gb.skip(chunk_size as usize - 1);

                    let filter_m = (alpha_header >> 2) & 0x03;
                    let compression = alpha_header & 0x03;
                    if compression > 1 {
                        // unsupported ALPHA chunk: skipped (upstream logs)
                    } else {
                        self.has_alpha = true;
                        self.alpha_compression = if compression == 0 {
                            AlphaCompression::None
                        } else {
                            AlphaCompression::Vp8l
                        };
                        self.alpha_filter = AlphaFilter::from_bits(i32::from(filter_m));
                    }
                }
                b"EXIF" => {
                    // Metadata attach is not ported (AVFrame has no side data);
                    // the chunk is validated and skipped like upstream's skip.
                    gb.skip(chunk_size as usize);
                }
                b"ICCP" => {
                    gb.skip(chunk_size as usize);
                }
                b"XMP " => {
                    gb.skip(chunk_size as usize);
                }
                b"ANIM" | b"ANMF" => {
                    // skipped by the still decoder upstream
                    gb.skip(chunk_size as usize);
                }
                _ => {
                    gb.skip(chunk_size as usize);
                }
            }
        }

        got_frame.ok_or(AVERROR_INVALIDDATA)
    }
}

/// WebP still-image decoder (`AV_CODEC_ID_WEBP`).
#[derive(Debug, Default)]
pub struct WebpDecoder {
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl WebpDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for WebpDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.queue.clear();
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let img = decode_webp(pkt.data())?;
                let mut f = img.to_av_frame();
                f.pts = pkt.pts;
                f.pkt_duration = pkt.duration;
                f.time_base = pkt.time_base;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WEBP
    }

    fn name(&self) -> &'static str {
        "webp"
    }
}

// ============================================================================
// Animated WebP (webp_anim decoder, CONFIG_WEBP_ANIM_DECODER block)
// ============================================================================

/// Canvas of the animated decoder: ARGB (lossless first frame / upgraded) or
/// YUVA420P (lossy first frame).
#[derive(Clone, Debug)]
enum Canvas {
    Argb(ArgbImage),
    Yuva(YuvaImage),
}

impl Canvas {
    fn format(&self) -> i32 {
        match self {
            Self::Argb(_) => AV_PIX_FMT_ARGB,
            Self::Yuva(y) => y.format,
        }
    }

    fn to_webp_image(&self) -> WebpImage {
        match self {
            Self::Argb(a) => WebpImage::from_argb(a),
            Self::Yuva(y) => WebpImage::from_yuva(y),
        }
    }
}

/// Decoded ANMF sub-frame.
enum SubFrame {
    Argb(ArgbImage),
    Yuva(YuvaImage),
}

impl SubFrame {
    fn format(&self) -> i32 {
        match self {
            Self::Argb(_) => AV_PIX_FMT_ARGB,
            Self::Yuva(y) => y.format,
        }
    }
}

/// One output of the animated decoder.
#[derive(Clone, Debug)]
pub struct AnimFrame {
    pub frame: WebpImage,
    /// ANMF frame duration in milliseconds (raw, as stored in the file).
    pub duration: i32,
}

/// Animated WebP decoder (`AV_CODEC_ID_WEBP_ANIM`): accepts ANMF chunk
/// payloads and composites them onto a persistent canvas.
pub struct WebpAnimDecoder {
    state: WebpState,
    canvas: Option<Canvas>,
    canvas_width: i32,
    canvas_height: i32,
    anmf_flags: i32,
    pos_x: i32,
    pos_y: i32,
    duration: i32,
    prev_anmf_flags: i32,
    prev_width: i32,
    prev_height: i32,
    prev_pos_x: i32,
    prev_pos_y: i32,
    background_argb: [u8; 4],
    background_yuva: [u8; 4],
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl WebpAnimDecoder {
    /// `webp_anim_decode_init`: canvas dimensions come from the container's
    /// VP8X chunk.
    #[must_use]
    pub fn new(canvas_width: i32, canvas_height: i32) -> Self {
        let mut s = Self {
            state: WebpState::default(),
            canvas: None,
            canvas_width,
            canvas_height,
            anmf_flags: 0,
            pos_x: 0,
            pos_y: 0,
            duration: 0,
            prev_anmf_flags: 0,
            prev_width: 0,
            prev_height: 0,
            prev_pos_x: 0,
            prev_pos_y: 0,
            background_argb: [0; 4],
            background_yuva: [0; 4],
            queue: VecDeque::new(),
            flushed: false,
        };
        s.update_background_yuva();
        s
    }

    /// Extradata from the webp_anim demuxer: 4 bytes, big-endian BGRA of the
    /// ANIM background color (only present with `usebgcolor`).
    pub fn set_background_extradata(&mut self, extradata: &[u8]) {
        if extradata.len() >= 4 {
            self.background_argb[0] = extradata[3];
            self.background_argb[1] = extradata[2];
            self.background_argb[2] = extradata[1];
            self.background_argb[3] = extradata[0];
        }
        self.update_background_yuva();
    }

    fn update_background_yuva(&mut self) {
        let argb = self.background_argb;
        let (r, g, b) = (i32::from(argb[1]), i32::from(argb[2]), i32::from(argb[3]));
        self.background_yuva[0] = rgb_to_y_ccir(r, g, b);
        self.background_yuva[1] = rgb_to_u_ccir(r, g, b, 0);
        self.background_yuva[2] = rgb_to_v_ccir(r, g, b, 0);
        self.background_yuva[3] = argb[0];
    }

    /// `webp_anim_decode_frame` for one ANMF packet. `key_frame` mirrors
    /// `AV_PKT_FLAG_KEY` (first packet of a playback).
    pub fn decode_anmf(&mut self, pkt: &[u8], key_frame: bool) -> Result<AnimFrame, i32> {
        let mut gb = ByteReader::new(pkt);

        // Parse ANMF header.
        self.pos_x = gb.get_le24() as i32 * 2;
        self.pos_y = gb.get_le24() as i32 * 2;
        self.state.width = gb.get_le24() as i32 + 1;
        self.state.height = gb.get_le24() as i32 + 1;
        self.duration = gb.get_le24() as i32;
        self.anmf_flags = i32::from(gb.get_byte());

        // Reset alpha field from previous frame.
        self.state.has_alpha = false;

        let mut subframe: Option<SubFrame> = None;

        // Parse ANMF subchunks.
        while gb.bytes_left() > 8 {
            let chunk_type = gb.get_le32();
            let raw_size = u64::from(gb.get_le32());
            if raw_size == u64::from(u32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }
            let chunk_size = raw_size + (raw_size & 1);
            if (gb.bytes_left() as u64) < chunk_size {
                break;
            }
            let payload = gb.peek(chunk_size as usize);

            match &chunk_type.to_le_bytes() {
                b"ALPH" => {
                    if chunk_size == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let alpha_header = payload[0];
                    self.state.alpha_data = payload[1..].to_vec();
                    let filter_m = (alpha_header >> 2) & 0x03;
                    let compression = alpha_header & 0x03;
                    if compression > 1 {
                        // unsupported: skipped
                    } else {
                        self.state.has_alpha = true;
                        self.state.alpha_compression = if compression == 0 {
                            AlphaCompression::None
                        } else {
                            AlphaCompression::Vp8l
                        };
                        self.state.alpha_filter =
                            AlphaFilter::from_bits(i32::from(filter_m));
                    }
                }
                b"VP8 " => {
                    if subframe.is_some() {
                        // Ignoring extra VP8 chunk
                    } else {
                        let f = self.state.vp8_lossy_decode_frame(payload)?;
                        subframe = Some(SubFrame::Yuva(match f.format {
                            AV_PIX_FMT_YUVA420P => YuvaImage {
                                format: AV_PIX_FMT_YUVA420P,
                                width: f.width as usize,
                                height: f.height as usize,
                                planes: f.planes.clone(),
                                linesize: [
                                    f.linesize[0] as usize,
                                    f.linesize[1] as usize,
                                    f.linesize[2] as usize,
                                    f.linesize[3] as usize,
                                ],
                            },
                            _ => {
                                let mut y = YuvaImage::alloc(
                                    AV_PIX_FMT_YUV420P,
                                    f.width as usize,
                                    f.height as usize,
                                );
                                for i in 0..3 {
                                    y.planes[i] = f.planes[i].clone();
                                }
                                y
                            }
                        }));
                        self.prepare_canvas(key_frame, AV_PIX_FMT_YUVA420P)?;
                    }
                }
                b"VP8L" => {
                    if subframe.is_some() {
                        // Ignoring extra VP8L chunk
                    } else {
                        let img = self.state.decode_lossless(payload, false)?;
                        subframe = Some(SubFrame::Argb(img));
                        self.prepare_canvas(key_frame, AV_PIX_FMT_ARGB)?;
                    }
                }
                _ => {}
            }
            gb.skip(chunk_size as usize);
        }

        let sub = subframe.ok_or(AVERROR_INVALIDDATA)?;

        // The subframe dimensions may have been modified by the decode.
        if self.pos_x + self.state.width > self.canvas_width
            || self.pos_y + self.state.height > self.canvas_height
        {
            return Err(AVERROR_INVALIDDATA);
        }

        self.blend_subframe_into_canvas(&sub)?;

        let out = AnimFrame {
            frame: self
                .canvas
                .as_ref()
                .ok_or(AVERROR_BUG)?
                .to_webp_image(),
            duration: self.duration,
        };

        self.prev_anmf_flags = self.anmf_flags;
        self.prev_width = self.state.width;
        self.prev_height = self.state.height;
        self.prev_pos_x = self.pos_x;
        self.prev_pos_y = self.pos_y;

        Ok(out)
    }

    /// `prepare_canvas`.
    fn prepare_canvas(&mut self, key_frame: bool, format: i32) -> Result<(), i32> {
        let unref = key_frame
            || ((self.anmf_flags & ANMF_FLAG_NO_BLEND) != 0
                && self.pos_x == 0
                && self.pos_x + self.state.width == self.canvas_width
                && self.pos_y == 0
                && self.pos_y + self.state.height == self.canvas_height);
        if unref {
            self.canvas = None;
        }

        if self.canvas.is_none() {
            let (cw, ch) = (self.canvas_width.max(0) as usize, self.canvas_height.max(0) as usize);
            let mut c = if format == AV_PIX_FMT_ARGB {
                Canvas::Argb(ArgbImage::new(cw, ch))
            } else {
                Canvas::Yuva(YuvaImage::alloc(format, cw, ch))
            };
            fill_canvas_rect(
                &mut c,
                0,
                0,
                cw as i32,
                ch as i32,
                &self.background_argb,
                &self.background_yuva,
            );
            self.canvas = Some(c);
        } else {
            if format == AV_PIX_FMT_ARGB
                && self.canvas.as_ref().map(Canvas::format) == Some(AV_PIX_FMT_YUVA420P)
            {
                let old = self.canvas.take();
                let (cw, ch) =
                    (self.canvas_width.max(0) as usize, self.canvas_height.max(0) as usize);
                let mut newc = Canvas::Argb(ArgbImage::new(cw, ch));
                if let (Canvas::Argb(dst), Some(Canvas::Yuva(src))) = (&mut newc, &old) {
                    copy_yuva2argb(dst, src, 0, 0);
                }
                self.canvas = Some(newc);
            }
            // Dispose of previous frame if needed.
            if self.prev_anmf_flags & ANMF_FLAG_DISPOSE != 0 {
                let c = self.canvas.as_mut().ok_or(AVERROR_BUG)?;
                fill_canvas_rect(
                    c,
                    self.prev_pos_x,
                    self.prev_pos_y,
                    self.prev_width,
                    self.prev_height,
                    &self.background_argb,
                    &self.background_yuva,
                );
            }
        }
        Ok(())
    }

    /// `blend_subframe_into_canvas`.
    fn blend_subframe_into_canvas(&mut self, frame: &SubFrame) -> Result<(), i32> {
        let canvas = self.canvas.as_mut().ok_or(AVERROR_BUG)?;
        let pos_x = self.pos_x;
        let pos_y = self.pos_y;
        let no_blend = (self.anmf_flags & ANMF_FLAG_NO_BLEND) != 0;
        let frame_is_yuv420p = frame.format() == AV_PIX_FMT_YUV420P;

        if no_blend || frame_is_yuv420p {
            // do not blend, overwrite
            match (canvas, frame) {
                (Canvas::Argb(canvas), SubFrame::Argb(f)) => {
                    // canvas->format == frame->format
                    for y in 0..f.height {
                        for x in 0..f.width {
                            let px = f.pixel(x, y);
                            canvas.set_pixel(
                                (pos_x.max(0) as usize) + x,
                                (pos_y.max(0) as usize) + y,
                                px,
                            );
                        }
                    }
                }
                (Canvas::Argb(canvas), SubFrame::Yuva(f)) => {
                    copy_yuva2argb(canvas, f, pos_x, pos_y);
                }
                (Canvas::Yuva(canvas), SubFrame::Yuva(f)) => {
                    let n = f.nb_components();
                    for comp in 0..n {
                        let shift = if comp == 1 || comp == 2 { 1 } else { 0 };
                        let pw = ((f.width) + (1 << shift) - 1) >> shift;
                        let ph = ((f.height) + (1 << shift) - 1) >> shift;
                        let dst_x = (pos_x.max(0) as usize) >> shift;
                        let dst_y = (pos_y.max(0) as usize) >> shift;
                        for y in 0..ph {
                            for x in 0..pw {
                                let v = f.planes[comp][y * f.linesize[comp] + x];
                                let di = (dst_y + y) * canvas.linesize[comp] + dst_x + x;
                                if di < canvas.planes[comp].len() {
                                    canvas.planes[comp][di] = v;
                                }
                            }
                        }
                    }
                    if canvas.format == AV_PIX_FMT_YUVA420P && n < 4 {
                        // frame does not have alpha, set alpha to 255
                        let dst_x = pos_x.max(0) as usize;
                        let dst_y = pos_y.max(0) as usize;
                        for y in 0..f.height {
                            for x in 0..f.width {
                                let di = (dst_y + y) * canvas.linesize[3] + dst_x + x;
                                if di < canvas.planes[3].len() {
                                    canvas.planes[3][di] = 255;
                                }
                            }
                        }
                    }
                }
                (Canvas::Yuva(_), SubFrame::Argb(_)) => {
                    // unreachable: ARGB subframes upgrade the canvas to ARGB
                    return Err(AVERROR_BUG);
                }
            }
        } else {
            // alpha blending
            match (canvas, frame) {
                (Canvas::Argb(canvas), SubFrame::Argb(f)) => {
                    blend_alpha_argb(canvas, f, pos_x, pos_y);
                }
                (Canvas::Argb(canvas), SubFrame::Yuva(f)) => {
                    blend_yuva2argb(canvas, f, pos_x, pos_y);
                }
                (Canvas::Yuva(canvas), SubFrame::Yuva(f)) => {
                    blend_alpha_yuva(canvas, f, pos_x, pos_y);
                }
                (Canvas::Yuva(_), SubFrame::Argb(_)) => {
                    return Err(AVERROR_BUG);
                }
            }
        }
        Ok(())
    }
}

impl Decoder for WebpAnimDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.canvas_width = par.width;
        self.canvas_height = par.height;
        if self.canvas_width <= 0 || self.canvas_height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.background_argb = [0; 4];
        self.set_background_extradata(&par.extradata);
        self.canvas = None;
        self.state = WebpState::default();
        self.prev_anmf_flags = 0;
        self.prev_width = 0;
        self.prev_height = 0;
        self.prev_pos_x = 0;
        self.prev_pos_y = 0;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                let key = pkt.flags & pkt_flag::KEY != 0;
                let af = self.decode_anmf(pkt.data(), key)?;
                let mut f = af.frame.to_av_frame();
                f.pts = pkt.pts;
                f.pkt_duration = i64::from(af.duration);
                f.time_base = pkt.time_base;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.canvas = None;
        self.state = WebpState::default();
        self.prev_anmf_flags = 0;
        self.prev_width = 0;
        self.prev_height = 0;
        self.prev_pos_x = 0;
        self.prev_pos_y = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WEBP_ANIM
    }

    fn name(&self) -> &'static str {
        "webp_anim"
    }
}

/// `fill_canvas_rect`.
fn fill_canvas_rect(
    canvas: &mut Canvas,
    pos_x: i32,
    pos_y: i32,
    width: i32,
    height: i32,
    background_argb: &[u8; 4],
    background_yuva: &[u8; 4],
) {
    if width <= 0 || height <= 0 {
        return;
    }
    let x0 = pos_x.max(0) as usize;
    let y0 = pos_y.max(0) as usize;
    match canvas {
        Canvas::Argb(c) => {
            let bg_color = u32::from_le_bytes(*background_argb);
            let is_repeatable = bg_color == (bg_color & 0xff) * 0x0101_0101;
            let w = (width as usize).min(c.width.saturating_sub(x0));
            let h = (height as usize).min(c.height.saturating_sub(y0));
            let bytes = bg_color.to_le_bytes();
            for y in 0..h {
                let row = (y0 + y) * c.stride + 4 * x0;
                if is_repeatable {
                    for x in 0..w {
                        c.data[row + 4 * x..row + 4 * x + 4].copy_from_slice(&bytes);
                    }
                } else {
                    for x in 0..w {
                        c.data[row + 4 * x..row + 4 * x + 4].copy_from_slice(&bytes);
                    }
                }
            }
        }
        Canvas::Yuva(c) => {
            let n = c.nb_components();
            for comp in 0..n {
                let shift = if comp == 1 || comp == 2 { 1 } else { 0 };
                let pw = (width as usize).div_ceil(1 << shift);
                let ph = (height as usize).div_ceil(1 << shift);
                let dx = x0 >> shift;
                let dy = y0 >> shift;
                let fill = background_yuva[comp];
                for y in 0..ph {
                    let row = (dy + y) * c.linesize[comp] + dx;
                    let end = (row + pw).min(c.planes[comp].len());
                    if row < end {
                        c.planes[comp][row..end].fill(fill);
                    }
                }
            }
        }
    }
}

/// `blend_alpha_argb`.
fn blend_alpha_argb(dst: &mut ArgbImage, src: &ArgbImage, pos_x: i32, pos_y: i32) {
    let px = pos_x.max(0) as usize;
    let py = pos_y.max(0) as usize;
    let rows = src.height.min(dst.height.saturating_sub(py));
    let cols = src.width.min(dst.width.saturating_sub(px));
    for y in 0..rows {
        for x in 0..cols {
            let s = src.pixel(x, y);
            let mut d = dst.pixel(px + x, py + y);
            let src_alpha = i32::from(s[0]);
            let dst_alpha = i32::from(d[0]);
            if src_alpha == 255 {
                d = s;
            } else if src_alpha == 0 {
                // no-op
            } else {
                let tmp_alpha = (dst_alpha * (256 - src_alpha)) >> 8;
                let blend_alpha = src_alpha + tmp_alpha;
                let scale = (1u32 << 24) / blend_alpha as u32;
                d[0] = blend_alpha as u8;
                for c in 1..4 {
                    let sum = u32::from(s[c]) * src_alpha as u32
                        + u32::from(d[c]) * tmp_alpha as u32;
                    d[c] = (sum.wrapping_mul(scale) >> 24) as u8;
                }
            }
            dst.set_pixel(px + x, py + y, d);
        }
    }
}

/// `blend_alpha_yuva` (canvas and frame both YUVA420P).
fn blend_alpha_yuva(dst: &mut YuvaImage, src: &YuvaImage, pos_x: i32, pos_y: i32) {
    let px = pos_x.max(0) as usize;
    let py = pos_y.max(0) as usize;

    // blend U & V planes first, because the later step may modify alpha plane
    let cw = src.width.div_ceil(2);
    let ch = src.height.div_ceil(2);
    for y in 0..ch {
        let tile_h = (src.height - y * 2).min(2) as i32;
        let src_row = y;
        for x in 0..cw {
            let tile_w = (src.width - x * 2).min(2) as i32;
            // calculate the average alpha of the tile
            let mut src_alpha = 0i32;
            let mut dst_alpha = 0i32;
            for yy in 0..tile_h as usize {
                for xx in 0..tile_w as usize {
                    src_alpha += i32::from(
                        src.planes[3][(y * 2 + yy) * src.linesize[3] + (x * 2 + xx)],
                    );
                    let dy = ((py >> 1) + src_row) * 2 + yy;
                    let dx = ((px >> 1) + x) * 2 + xx;
                    dst_alpha += i32::from(dst.planes[3][dy * dst.linesize[3] + dx]);
                }
            }
            let shift = usize::from(tile_h == 2) + usize::from(tile_w == 2);
            src_alpha = (src_alpha + (1 << shift) - 1) >> shift;
            dst_alpha = (dst_alpha + (1 << shift) - 1) >> shift;

            let su = src.planes[1][y * src.linesize[1] + x];
            let sv = src.planes[2][y * src.linesize[2] + x];
            let iu = ((py >> 1) + y) * dst.linesize[1] + (px >> 1) + x;
            let iv = ((py >> 1) + y) * dst.linesize[2] + (px >> 1) + x;
            let du = dst.planes[1][iu];
            let dv = dst.planes[2][iv];

            if src_alpha == 255 {
                dst.planes[1][iu] = su;
                dst.planes[2][iv] = sv;
            } else if src_alpha == 0 {
                // no-op
            } else {
                let tmp_alpha = (dst_alpha * (256 - src_alpha)) >> 8;
                let blend_alpha = src_alpha + tmp_alpha;
                let scale = (1u32 << 24) / blend_alpha as u32;
                let sumu =
                    u32::from(su) * src_alpha as u32 + u32::from(du) * tmp_alpha as u32;
                let sumv =
                    u32::from(sv) * src_alpha as u32 + u32::from(dv) * tmp_alpha as u32;
                dst.planes[1][iu] = (sumu.wrapping_mul(scale) >> 24) as u8;
                dst.planes[2][iv] = (sumv.wrapping_mul(scale) >> 24) as u8;
            }
        }
    }

    // blend Y & A planes
    for y in 0..src.height {
        for x in 0..src.width {
            let sy = src.planes[0][y * src.linesize[0] + x];
            let sa = src.planes[3][y * src.linesize[3] + x];
            let dyi = (py + y) * dst.linesize[0] + px + x;
            let dai = (py + y) * dst.linesize[3] + px + x;
            let src_alpha = i32::from(sa);
            let dst_alpha = i32::from(dst.planes[3][dai]);
            if src_alpha == 255 {
                dst.planes[0][dyi] = sy;
                dst.planes[3][dai] = 255;
            } else if src_alpha == 0 {
                // no-op
            } else {
                let tmp_alpha = (dst_alpha * (256 - src_alpha)) >> 8;
                let blend_alpha = src_alpha + tmp_alpha;
                let scale = (1u32 << 24) / blend_alpha as u32;
                let sum = u32::from(sy) * src_alpha as u32
                    + u32::from(dst.planes[0][dyi]) * tmp_alpha as u32;
                dst.planes[0][dyi] = (sum.wrapping_mul(scale) >> 24) as u8;
                dst.planes[3][dai] = blend_alpha as u8;
            }
        }
    }
}

/// `webp_yuva2argb` (CCIR 601 limited-range conversion, 10-bit fixed point).
fn webp_yuva2argb(out: &mut [u8], y1: i32, cb1: i32, cr1: i32, a: i32) {
    const SCALEBITS: u32 = 10;
    const ONE_HALF: i32 = 1 << (SCALEBITS - 1);
    #[inline]
    fn fix(x: f64) -> i32 {
        (x * f64::from(1u32 << SCALEBITS) + 0.5) as i32
    }

    let cb = cb1 - 128;
    let cr = cr1 - 128;
    let r_add = fix(1.40200 * 255.0 / 224.0) * cr + ONE_HALF;
    let g_add = -fix(0.34414 * 255.0 / 224.0) * cb - fix(0.71414 * 255.0 / 224.0) * cr + ONE_HALF;
    let b_add = fix(1.77200 * 255.0 / 224.0) * cb + ONE_HALF;

    let y = (y1 - 16) * fix(255.0 / 219.0);
    let r = av_clip_uint8((y + r_add) >> SCALEBITS);
    let g = av_clip_uint8((y + g_add) >> SCALEBITS);
    let b = av_clip_uint8((y + b_add) >> SCALEBITS);

    out[0] = av_clip_uint8(a);
    out[1] = r;
    out[2] = g;
    out[3] = b;
}

/// `copy_yuva2argb`.
fn copy_yuva2argb(dst: &mut ArgbImage, src: &YuvaImage, pos_x: i32, pos_y: i32) {
    let px = pos_x.max(0) as usize;
    let py = pos_y.max(0) as usize;
    let rows = src.height.min(dst.height.saturating_sub(py));
    let cols = src.width.min(dst.width.saturating_sub(px));
    let alpha = src.nb_components() > 3;
    for y in 0..rows {
        for x in 0..cols {
            let yy = i32::from(src.planes[0][y * src.linesize[0] + x]);
            let uu = i32::from(src.planes[1][(y >> 1) * src.linesize[1] + (x >> 1)]);
            let vv = i32::from(src.planes[2][(y >> 1) * src.linesize[2] + (x >> 1)]);
            let aa = if alpha {
                i32::from(src.planes[3][y * src.linesize[3] + x])
            } else {
                255
            };
            let mut tmp = [0u8; 4];
            webp_yuva2argb(&mut tmp, yy, uu, vv, aa);
            dst.set_pixel(px + x, py + y, tmp);
        }
    }
}

/// `blend_yuva2argb`.
fn blend_yuva2argb(dst: &mut ArgbImage, src: &YuvaImage, pos_x: i32, pos_y: i32) {
    let px = pos_x.max(0) as usize;
    let py = pos_y.max(0) as usize;
    let rows = src.height.min(dst.height.saturating_sub(py));
    let cols = src.width.min(dst.width.saturating_sub(px));
    for y in 0..rows {
        for x in 0..cols {
            let yy = i32::from(src.planes[0][y * src.linesize[0] + x]);
            let uu = i32::from(src.planes[1][(y >> 1) * src.linesize[1] + (x >> 1)]);
            let vv = i32::from(src.planes[2][(y >> 1) * src.linesize[2] + (x >> 1)]);
            let src_alpha = i32::from(src.planes[3][y * src.linesize[3] + x]);
            let mut d = dst.pixel(px + x, py + y);
            let dst_alpha = i32::from(d[0]);
            if src_alpha == 255 {
                webp_yuva2argb(&mut d, yy, uu, vv, src_alpha);
            } else if src_alpha == 0 {
                // no-op
            } else {
                let tmp_alpha = (dst_alpha * (256 - src_alpha)) >> 8;
                let blend_alpha = src_alpha + tmp_alpha;
                let scale = (1u32 << 24) / blend_alpha as u32;
                let mut tmp = [0u8; 4];
                webp_yuva2argb(&mut tmp, yy, uu, vv, src_alpha);
                d[0] = blend_alpha as u8;
                for c in 1..4 {
                    let sum = u32::from(tmp[c]) * src_alpha as u32
                        + u32::from(d[c]) * tmp_alpha as u32;
                    d[c] = (sum.wrapping_mul(scale) >> 24) as u8;
                }
            }
            dst.set_pixel(px + x, py + y, d);
        }
    }
}

/// `RGB_TO_Y_CCIR`.
fn rgb_to_y_ccir(r: i32, g: i32, b: i32) -> u8 {
    #[inline]
    fn fix(x: f64) -> i32 {
        (x * 1024.0 + 0.5) as i32
    }
    let v = (fix(0.29900 * 219.0 / 255.0) * r
        + fix(0.58700 * 219.0 / 255.0) * g
        + fix(0.11400 * 219.0 / 255.0) * b
        + (1 << 9) + (16 << 10))
        >> 10;
    v as u8
}

/// `RGB_TO_U_CCIR(r, g, b, shift)`.
fn rgb_to_u_ccir(r: i32, g: i32, b: i32, shift: u32) -> u8 {
    #[inline]
    fn fix(x: f64) -> i32 {
        (x * 1024.0 + 0.5) as i32
    }
    let v = ((-fix(0.16874 * 224.0 / 255.0) * r
        - fix(0.33126 * 224.0 / 255.0) * g
        + fix(0.5 * 224.0 / 255.0) * b
        + ((1 << 9) << shift)
        - 1)
        >> (10 + shift))
        + 128;
    v as u8
}

/// `RGB_TO_V_CCIR(r, g, b, shift)`.
fn rgb_to_v_ccir(r: i32, g: i32, b: i32, shift: u32) -> u8 {
    #[inline]
    fn fix(x: f64) -> i32 {
        (x * 1024.0 + 0.5) as i32
    }
    let v = ((fix(0.5 * 224.0 / 255.0) * r
        - fix(0.41869 * 224.0 / 255.0) * g
        - fix(0.08131 * 224.0 / 255.0) * b
        + ((1 << 9) << shift)
        - 1)
        >> (10 + shift))
        + 128;
    v as u8
}

// ============================================================================
// Animated WebP container reader (webp_anim demuxer packetization)
// ============================================================================

/// One ANMF packet produced by [`WebpAnimReader`].
#[derive(Clone, Debug)]
pub struct WebpAnimPacket {
    /// ANMF chunk payload (16-byte frame header + subchunks).
    pub data: Vec<u8>,
    /// Frame duration in ms as stored in the ANMF header.
    pub duration_ms: u32,
    /// Duration the demuxer assigns to the packet (`min_delay`/`max_delay`/
    /// `default_delay` adjustment applied).
    pub packet_duration_ms: u32,
    pub key_frame: bool,
}

/// Minimal port of the `webp_anim` demuxer's packetization: parses VP8X/ANIM
/// and yields ANMF payloads, honouring the loop count like `read_packet`.
pub struct WebpAnimReader {
    data: Vec<u8>,
    pos: usize,
    first_anmf_offset: usize,
    cur_frame: i32,
    cur_loop: i32,
    /// Ignore the animation loop setting (demuxer default: true).
    pub ignore_loop: bool,
    finished: bool,
    pub canvas_width: i32,
    pub canvas_height: i32,
    /// Background color in A,R,G,B order (all zero unless `usebgcolor`).
    pub background_argb: [u8; 4],
    pub loop_count: u16,
    /// Demuxer delay options (defaults from webp_anim_dec.c).
    pub min_delay: i32,
    pub max_delay: i32,
    pub default_delay: i32,
}

impl WebpAnimReader {
    /// Parse the RIFF header sequence up to the first ANMF chunk.
    pub fn new(data: &[u8]) -> Result<Self, i32> {
        let mut gb = ByteReader::new(data);
        if gb.get_le32() != u32::from_le_bytes(*b"RIFF") {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(4); // file size
        if gb.get_le32() != u32::from_le_bytes(*b"WEBP") {
            return Err(AVERROR_INVALIDDATA);
        }
        // VP8X must be first chunk
        if gb.get_le32() != u32::from_le_bytes(*b"VP8X") || gb.get_le32() != 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        let vp8x_flags = gb.get_byte();
        if vp8x_flags & VP8X_FLAG_ANIMATION == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(3);
        let canvas_width = gb.get_le24() as i32 + 1;
        let canvas_height = gb.get_le24() as i32 + 1;

        let mut s = Self {
            data: data.to_vec(),
            pos: gb.tell(),
            first_anmf_offset: 0,
            cur_frame: 0,
            cur_loop: 0,
            ignore_loop: true,
            finished: false,
            canvas_width,
            canvas_height,
            background_argb: [0; 4],
            loop_count: 1,
            min_delay: 10,
            max_delay: 0xFF_FFFF,
            default_delay: 100,
        };

        let vp8x_icc = vp8x_flags & VP8X_FLAG_ICC;
        let mut has_anim = false;
        while s.pos + 8 <= s.data.len() {
            let offset = s.pos;
            let fourcc = u32::from_le_bytes(s.data[s.pos..s.pos + 4].try_into().unwrap());
            s.pos += 4;
            let mut size = u32::from_le_bytes(s.data[s.pos..s.pos + 4].try_into().unwrap());
            s.pos += 4;
            if size == u32::MAX {
                return Err(AVERROR_INVALIDDATA);
            }
            size += size & 1;
            let size = size as usize;
            match &fourcc.to_le_bytes() {
                b"ICCP" => {
                    let _ = vp8x_icc; // upstream warns only
                    s.pos += size.min(s.data.len().saturating_sub(s.pos));
                }
                b"ANIM" => {
                    if size != 6 || s.pos + size > s.data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let chunk = &s.data[s.pos..s.pos + size];
                    // ANIM stores BGRA big-endian; keep A,R,G,B like the decoder.
                    s.background_argb = [chunk[3], chunk[2], chunk[1], chunk[0]];
                    s.loop_count = u16::from_le_bytes([chunk[4], chunk[5]]);
                    has_anim = true;
                    s.pos += size;
                }
                b"ANMF" => {
                    if !has_anim {
                        s.loop_count = 1;
                    }
                    s.first_anmf_offset = offset;
                    s.pos = offset;
                    return Ok(s);
                }
                _ => {
                    s.pos += size.min(s.data.len().saturating_sub(s.pos));
                }
            }
        }
        Err(AVERROR_INVALIDDATA)
    }

    /// Next ANMF packet, honouring the loop count (`ignore_loop` default true,
    /// matching the demuxer's default option).
    pub fn next_packet(&mut self) -> Option<WebpAnimPacket> {
        loop {
            if self.finished {
                return None;
            }
            if self.pos + 8 > self.data.len() {
                if !self.ignore_loop && (self.loop_count == 0 || {
                    self.cur_loop += 1;
                    self.cur_loop < i32::from(self.loop_count)
                }) {
                    self.cur_frame = 0;
                    self.pos = self.first_anmf_offset;
                    continue;
                }
                self.finished = true;
                return None;
            }
            let fourcc = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
            let mut size =
                u32::from_le_bytes(self.data[self.pos + 4..self.pos + 8].try_into().unwrap());
            if size == u32::MAX {
                self.finished = true;
                return None;
            }
            size += size & 1;
            let payload_start = self.pos + 8;
            let payload_end = payload_start.saturating_add(size as usize).min(self.data.len());
            self.pos = payload_end;
            match &fourcc.to_le_bytes() {
                b"ANMF" => {
                    let payload = &self.data[payload_start..payload_end];
                    if size < 16 || payload.len() < 16 {
                        self.finished = true;
                        return None;
                    }
                    let duration = u32::from_le_bytes([payload[12], payload[13], payload[14], 0]);
                    let packet_duration = if duration <= self.min_delay as u32 {
                        self.default_delay as u32
                    } else {
                        duration.min(self.max_delay as u32)
                    };
                    let key = self.cur_frame == 0;
                    self.cur_frame += 1;
                    return Some(WebpAnimPacket {
                        data: payload.to_vec(),
                        duration_ms: duration,
                        packet_duration_ms: packet_duration,
                        key_frame: key,
                    });
                }
                b"EXIF" | b"XMP " | b"ICCP" => {
                    // metadata chunks are consumed by the demuxer
                }
                _ => {}
            }
        }
    }
}

// ============================================================================
// WebP parser (webp_parser.c)
// ============================================================================

/// Safety cap on buffered bytes for a single RIFF frame (upstream
/// `MAX_BUFFER_SIZE`-style guard; frames above this are resynced instead of
/// buffered forever).
const PARSER_MAX_FRAME_SIZE: usize = 1 << 30;

/// WebP parser: splits a byte stream into complete RIFF/WEBP files.
///
/// Behaviour port of `webp_parse`: a frame starts at `RIFF`, its size is the
/// little-endian u32 after the tag, valid only when `fsize > 15 &&
/// fsize <= UINT32_MAX - 10`, followed by `WEBP`; the emitted packet is
/// `fsize + 8` bytes long. Anything else is skipped byte by byte.
#[derive(Default)]
pub struct WebpParser {
    pending: Vec<u8>,
}

impl WebpParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of bytes currently buffered for the next frame.
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.pending.len()
    }

    /// Extract the next complete buffered frame without new input (drains
    /// frames left over when one `parse` call returned only the first of
    /// several complete frames).
    pub fn next_packet(&mut self) -> Option<AVPacket> {
        self.try_extract()
    }

    fn try_extract(&mut self) -> Option<AVPacket> {
        loop {
            // Resync: drop bytes until a possible "RIFF" start.
            if self.pending.len() >= 4 {
                let mut drop = 0usize;
                for i in 0..self.pending.len() {
                    let s = &self.pending[i..];
                    let n = s.len().min(4);
                    if s[..n] == b"RIFF"[..n] {
                        drop = i;
                        break;
                    }
                    drop = i + 1;
                }
                if drop > 0 {
                    self.pending.drain(..drop);
                }
            }
            if self.pending.len() < 12 {
                return None;
            }
            let fsize = u32::from_le_bytes([
                self.pending[4],
                self.pending[5],
                self.pending[6],
                self.pending[7],
            ]);
            let valid = fsize > 15
                && fsize <= u32::MAX - 10
                && &self.pending[8..12] == b"WEBP";
            if !valid {
                // frame_start_found = 0; continue scanning from the next byte
                self.pending.drain(..1);
                continue;
            }
            let total = fsize as usize + 8;
            if self.pending.len() < total {
                if total > PARSER_MAX_FRAME_SIZE {
                    self.pending.drain(..1);
                    continue;
                }
                return None;
            }
            let frame: Vec<u8> = self.pending.drain(..total).collect();
            return Some(AVPacket::new(&frame));
        }
    }
}

impl Parser for WebpParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        self.pending.extend_from_slice(data);
        let consumed = data.len();
        Ok((consumed, self.try_extract()))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WEBP
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz77_offset_table_shape() {
        assert_eq!(LZ77_DISTANCE_OFFSETS.len(), NUM_SHORT_DISTANCES as usize);
        // table starts and ends per webp.c
        assert_eq!(LZ77_DISTANCE_OFFSETS[0], [0, 1]);
        assert_eq!(LZ77_DISTANCE_OFFSETS[119], [8, 7]);
    }

    #[test]
    fn subtract_green_transform_wraps() {
        let mut st = WebpState::default();
        st.width = 2;
        st.height = 1;
        st.reduced_width = 2;
        let mut img = ArgbImage::new(2, 1);
        img.set_pixel(0, 0, [10, 200, 50, 100]);
        img.set_pixel(1, 0, [0, 1, 255, 128]);
        st.image[ImageRole::Argb as usize].frame = img;
        st.apply_subtract_green_transform().unwrap();
        let f = &st.image[ImageRole::Argb as usize].frame;
        // R += G, B += G (uint8 wrap)
        assert_eq!(f.pixel(0, 0), [10, 250, 50, 150]);
        assert_eq!(f.pixel(1, 0), [0, 0, 255, 127]);
    }

    #[test]
    fn color_transform_delta_math() {
        let mut st = WebpState::default();
        st.width = 1;
        st.height = 1;
        st.reduced_width = 1;
        let mut cimg = ArgbImage::new(1, 1);
        cimg.set_pixel(0, 0, [0, 64, 128, 192]);
        st.image[ImageRole::ColorTransform as usize].frame = cimg;
        st.image[ImageRole::ColorTransform as usize].size_reduction = 0;
        let mut img = ArgbImage::new(1, 1);
        img.set_pixel(0, 0, [0, 100, 50, 150]);
        st.image[ImageRole::Argb as usize].frame = img;
        st.apply_color_transform().unwrap();
        let f = &st.image[ImageRole::Argb as usize].frame;
        // p[1] += (-64 * 50) >> 5 = -100 → 156; 100 + 156 wraps to 0
        // p[3] += ((-128 * 50) >> 5 = -200 → 56) + ((64 * 0) >> 5 = 0)
        assert_eq!(f.pixel(0, 0), [0, 0, 50, 206]);
    }

    #[test]
    fn alpha_filters_invert() {
        // horizontal filter on the first row and the rest
        let mut f = YuvaImage::alloc(AV_PIX_FMT_YUVA420P, 4, 3);
        for (i, v) in f.planes[3].iter_mut().enumerate() {
            *v = (i as u8).wrapping_mul(17);
        }
        let orig = f.clone();
        alpha_inverse_prediction(&mut f, AlphaFilter::Gradient);
        // first row becomes a running sum
        assert_eq!(f.planes[3][1], orig.planes[3][0].wrapping_add(orig.planes[3][1]));
        // gradient pred on (1,1): left(1,0 after filter) + up(0,1 after filter) - up-left(0,0)
        let left = orig.planes[3][0].wrapping_add(orig.planes[3][1]);
        let up = orig.planes[3][4].wrapping_add(orig.planes[3][0]);
        let upl = orig.planes[3][0];
        let pred = av_clip_uint8(i32::from(left) + i32::from(up) - i32::from(upl));
        assert_eq!(f.planes[3][5], orig.planes[3][5].wrapping_add(pred));
    }

    #[test]
    fn truncated_and_random_inputs_never_panic() {
        let full = b"RIFF\x24\x00\x00\x00WEBPVP8L\x10\x00\x00\x00\x2f\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        for n in 0..=full.len() {
            let _ = decode_webp(&full[..n]);
        }
        // random-ish bytes
        let mut seed = 0x1234_5678u32;
        for _ in 0..200 {
            let mut v = Vec::with_capacity(64);
            for _ in 0..64 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                v.push((seed >> 16) as u8);
            }
            let _ = decode_webp(&v);
        }
    }

    #[test]
    fn parser_emits_complete_riff_frames() {
        let mut frame = Vec::new();
        frame.extend_from_slice(b"RIFF");
        frame.extend_from_slice(&20u32.to_le_bytes()); // total - 8
        frame.extend_from_slice(b"WEBPVP8L");
        frame.extend_from_slice(&8u32.to_le_bytes());
        frame.extend_from_slice(&[0u8; 8]);
        assert_eq!(frame.len(), 28);

        let mut p = WebpParser::new();
        // feed in two chunks: header first
        let (consumed, pkt) = p.parse(&frame[..16]).unwrap();
        assert_eq!(consumed, 16);
        assert!(pkt.is_none());
        let (consumed, pkt) = p.parse(&frame[16..]).unwrap();
        assert_eq!(consumed, 12);
        let pkt = pkt.expect("complete frame");
        assert_eq!(pkt.data(), &frame[..]);
    }

    #[test]
    fn parser_resyncs_on_junk() {
        let mut p = WebpParser::new();
        let mut data = vec![0xAAu8; 7];
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&20u32.to_le_bytes()); // 28-byte frame total
        data.extend_from_slice(b"WEBP");
        data.extend_from_slice(&[0u8; 16]);
        let (_, pkt) = p.parse(&data).unwrap();
        let pkt = pkt.expect("frame after junk");
        assert_eq!(pkt.data(), &data[7..]);
    }

    #[test]
    fn still_decoder_rejects_bad_container() {
        assert_eq!(decode_webp(b"").unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(decode_webp(b"RIFF").unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(
            decode_webp(b"RIFF\x10\x00\x00\x00WEBP").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            decode_webp(b"RIFX\x10\x00\x00\x00WEBP").unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
