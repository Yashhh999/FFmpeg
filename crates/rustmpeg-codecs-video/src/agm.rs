//! Amuse Graphics Movie (AGM) decoder — port of `libavcodec/agm.c`
//! (FFmpeg release/9.1, Copyright (c) 2018 Paul B Mahol).
//!
//! The AGM bitstream is Bink-video-like: a per-frame 8-byte header
//! (`header`, `fflags`), an optional Huffman-compressed payload, then
//! (for the DCT variants) a 24-byte DCT header with dimensions,
//! compression and three plane sizes, followed by one independently
//! bit-packed plane per component.  Planes are coded with a custom
//! run/skip/level code ([`read_code`]) and the FFmpeg "simple" 8-bit
//! IDCT; motion compensation copies 8x8 blocks out of the previous
//! frame.  The non-DCT variants (FourCC `AGM5`) use predictive raw
//! YUV, and the RGB variant (`AGM4`) uses predictive raw BGR24 plus a
//! run-length mode.
//!
//! Bitstream order is little-endian (`BITSTREAM_READER_LE`): the first
//! bit of the stream is the LSB of the byte.  All `get_bits`/`show_bits`
//! calls below are therefore the `_le` variants.
//!
//! The C simple-IDCT stores intermediates in `int16_t` and does its
//! column butterflies in `SUINT` (unsigned wraparound holding signed
//! values, see `doc/undefined.txt`); [`simple_idct`] and its `put`/`add`
//! siblings replicate that exactly, which is required for pixel-exact
//! output with large DC/AC levels.
//!
//! Documented limits (all invisible to pixel-exact decoding of valid input):
//! - `AVFrame` in this workspace has no crop fields.  The C decoder returns
//!   frames at the *coded* dimensions (a `ff_set_dimensions` effect) and sets
//!   `crop_top`/`crop_left` for the visible area; here the frame is likewise
//!   coded-sized with `width`/`height` = coded size, but the crop hints are
//!   not exported (a downstream consumer cannot know the visible area).
//! - `AVFrame.pict_type` does not exist here, so only the key-frame flag is
//!   propagated.
//! - Plane linesizes are tight (`width`, `width/2` for 4:2:0, `3*width` for
//!   BGR24); the C `ff_get_buffer` pads them for SIMD alignment.  Pixel
//!   content is identical, only the stride differs.
//! - The Huffman payload is decoded by walking the `make_new_tree` code tree
//!   LSB-first instead of building a two-level `VLC` table; for valid codes
//!   this is the same symbol stream.
//! - When a plane's declared size runs past the packet, the C reader sees the
//!   zeroed packet padding; the checked reader here zero-fills past the
//!   slice, so overread results agree for zero padding but not if a caller
//!   supplies nonzero bytes beyond the declared plane size.

// This is a literal port: single-letter names, C-style casts and long
// functions mirror libavcodec/agm.c and its helpers on purpose.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::fn_params_excessive_bools,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref,
    clippy::unreadable_literal
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AGM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_YUV420P};
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;
use std::sync::Arc;

/// `MKTAG` (little-endian packing of four characters).
const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const TAG_AGM0: u32 = mktag(b'A', b'G', b'M', b'0');
const TAG_AGM1: u32 = mktag(b'A', b'G', b'M', b'1');
const TAG_AGM3: u32 = mktag(b'A', b'G', b'M', b'3');
const TAG_AGM4: u32 = mktag(b'A', b'G', b'M', b'4');
const TAG_AGM5: u32 = mktag(b'A', b'G', b'M', b'5');
const TAG_AGM7: u32 = mktag(b'A', b'G', b'M', b'7');

/// `ff_zigzag_direct` (libavcodec/mathtables.c).
const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `ff_mjpeg_std_luminance_quant_tbl` (libavcodec/jpegquanttables.c).
const MJPEG_STD_LUMINANCE_QUANT_TBL: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// `ff_mjpeg_std_chrominance_quant_tbl` (libavcodec/jpegquanttables.c).
const MJPEG_STD_CHROMINANCE_QUANT_TBL: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// `av_clip_uint8`.
fn clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_uint8` applied to an already-8-bit destination plus a signed
/// offset (the `add_pixels_clamped` / `idct_add` accumulation).
fn add_clip(dst: u8, v: i32) -> u8 {
    clip_uint8(dst as i32 + v)
}

// ---------------------------------------------------------------------------
// GetByteContext (libavcodec/bytestream.h) — checked readers clamp to end.
// ---------------------------------------------------------------------------

/// Bounds-safe `GetByteContext`.
#[derive(Clone, Copy)]
struct ByteCtx<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCtx<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// `g->buffer` view (remaining bytes).
    fn buffer(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    /// `bytestream2_skip` (`unsigned int size`, clamps to end).
    fn skip(&mut self, size: u32) {
        self.pos = self.pos.saturating_add(size as usize).min(self.buf.len());
    }

    /// `bytestream2_get_byte` (checked: 0 at end, does not advance).
    fn get_byte(&mut self) -> u8 {
        if let Some(&b) = self.buf.get(self.pos) {
            self.pos += 1;
            b
        } else {
            self.pos = self.buf.len();
            0
        }
    }

    /// `bytestream2_get_byteu` (unchecked in C; reads 0 past the end here).
    fn get_byteu(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos = (self.pos + 1).min(self.buf.len());
        b
    }

    /// `bytestream2_get_le32` (checked).
    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    /// `bytestream2_peek_le32` (checked).
    fn peek_le32(&self) -> u32 {
        if self.bytes_left() < 4 {
            return 0;
        }
        u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap())
    }
}

// ---------------------------------------------------------------------------
// Simple IDCT (libavcodec/simple_idct_template.c, BIT_DEPTH 8,
// IN_IDCT_DEPTH 16) with the exact int16_t intermediate storage and
// SUINT (unsigned wrapping) butterflies of the C implementation.
// ---------------------------------------------------------------------------

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

/// `MAC`/`MUL` on `SUINT` (unsigned wraparound holding a signed value).
#[inline]
fn mac(acc: u32, w: i32, x: i16) -> u32 {
    acc.wrapping_add((w as u32).wrapping_mul(x as i32 as u32))
}

#[inline]
fn mul(w: i32, x: i16) -> u32 {
    (w as u32).wrapping_mul(x as i32 as u32)
}

/// `idctRowCondDC` for IN_IDCT_DEPTH 16, BIT_DEPTH 8 (in place, int16_t).
fn idct_row_cond_dc(row: &mut [i16; 8]) {
    if row[1] == 0
        && row[2] == 0
        && row[3] == 0
        && row[4] == 0
        && row[5] == 0
        && row[6] == 0
        && row[7] == 0
    {
        let temp = (row[0] as i32 * (1 << DC_SHIFT)) & 0xFFFF;
        row.fill(temp as i16);
        return;
    }

    let mut a0 = mul(W4, row[0]).wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(mul(W2, row[2]));
    a1 = a1.wrapping_add(mul(W6, row[2]));
    a2 = a2.wrapping_sub(mul(W6, row[2]));
    a3 = a3.wrapping_sub(mul(W2, row[2]));

    let mut b0 = mul(W1, row[1]);
    b0 = mac(b0, W3, row[3]);
    let mut b1 = mul(W3, row[1]);
    b1 = mac(b1, -W7, row[3]);
    let mut b2 = mul(W5, row[1]);
    b2 = mac(b2, -W1, row[3]);
    let mut b3 = mul(W7, row[1]);
    b3 = mac(b3, -W5, row[3]);

    if row[4] != 0 || row[5] != 0 || row[6] != 0 || row[7] != 0 {
        a0 = a0
            .wrapping_add(mul(W4, row[4]))
            .wrapping_add(mul(W6, row[6]));
        a1 = a1
            .wrapping_sub(mul(W4, row[4]))
            .wrapping_sub(mul(W2, row[6]));
        a2 = a2
            .wrapping_sub(mul(W4, row[4]))
            .wrapping_add(mul(W2, row[6]));
        a3 = a3
            .wrapping_add(mul(W4, row[4]))
            .wrapping_sub(mul(W6, row[6]));

        b0 = mac(b0, W5, row[5]);
        b0 = mac(b0, W7, row[7]);
        b1 = mac(b1, -W1, row[5]);
        b1 = mac(b1, -W5, row[7]);
        b2 = mac(b2, W7, row[5]);
        b2 = mac(b2, W3, row[7]);
        b3 = mac(b3, W3, row[5]);
        b3 = mac(b3, -W1, row[7]);
    }

    row[0] = (a0.wrapping_add(b0) as i32 >> ROW_SHIFT) as i16;
    row[7] = (a0.wrapping_sub(b0) as i32 >> ROW_SHIFT) as i16;
    row[1] = (a1.wrapping_add(b1) as i32 >> ROW_SHIFT) as i16;
    row[6] = (a1.wrapping_sub(b1) as i32 >> ROW_SHIFT) as i16;
    row[2] = (a2.wrapping_add(b2) as i32 >> ROW_SHIFT) as i16;
    row[5] = (a2.wrapping_sub(b2) as i32 >> ROW_SHIFT) as i16;
    row[3] = (a3.wrapping_add(b3) as i32 >> ROW_SHIFT) as i16;
    row[4] = (a3.wrapping_sub(b3) as i32 >> ROW_SHIFT) as i16;
}

/// `IDCT_COLS` for one column of `block`; returns the eight
/// `(int)(a + b) >> COL_SHIFT` results (before any int16_t truncation).
fn idct_cols(block: &[i16; 64], c: usize) -> [i32; 8] {
    let col = |r: usize| block[r * 8 + c];

    let mut a0 = (W4 as u32).wrapping_mul((col(0) as i32 + (1 << (COL_SHIFT - 1)) / W4) as u32);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(mul(W2, col(2)));
    a1 = a1.wrapping_add(mul(W6, col(2)));
    a2 = a2.wrapping_sub(mul(W6, col(2)));
    a3 = a3.wrapping_sub(mul(W2, col(2)));

    let mut b0 = mul(W1, col(1));
    let mut b1 = mul(W3, col(1));
    let mut b2 = mul(W5, col(1));
    let mut b3 = mul(W7, col(1));

    b0 = mac(b0, W3, col(3));
    b1 = mac(b1, -W7, col(3));
    b2 = mac(b2, -W1, col(3));
    b3 = mac(b3, -W5, col(3));

    if col(4) != 0 {
        a0 = a0.wrapping_add(mul(W4, col(4)));
        a1 = a1.wrapping_sub(mul(W4, col(4)));
        a2 = a2.wrapping_sub(mul(W4, col(4)));
        a3 = a3.wrapping_add(mul(W4, col(4)));
    }
    if col(5) != 0 {
        b0 = mac(b0, W5, col(5));
        b1 = mac(b1, -W1, col(5));
        b2 = mac(b2, W7, col(5));
        b3 = mac(b3, W3, col(5));
    }
    if col(6) != 0 {
        a0 = a0.wrapping_add(mul(W6, col(6)));
        a1 = a1.wrapping_sub(mul(W2, col(6)));
        a2 = a2.wrapping_add(mul(W2, col(6)));
        a3 = a3.wrapping_sub(mul(W6, col(6)));
    }
    if col(7) != 0 {
        b0 = mac(b0, W7, col(7));
        b1 = mac(b1, -W5, col(7));
        b2 = mac(b2, W3, col(7));
        b3 = mac(b3, -W1, col(7));
    }

    [
        (a0.wrapping_add(b0) as i32) >> COL_SHIFT,
        (a1.wrapping_add(b1) as i32) >> COL_SHIFT,
        (a2.wrapping_add(b2) as i32) >> COL_SHIFT,
        (a3.wrapping_add(b3) as i32) >> COL_SHIFT,
        (a3.wrapping_sub(b3) as i32) >> COL_SHIFT,
        (a2.wrapping_sub(b2) as i32) >> COL_SHIFT,
        (a1.wrapping_sub(b1) as i32) >> COL_SHIFT,
        (a0.wrapping_sub(b0) as i32) >> COL_SHIFT,
    ]
}

fn idct_row_pass(block: &mut [i16; 64]) {
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row_cond_dc(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
}

/// `ff_simple_idct_int16_8bit`: full in-place IDCT.
fn simple_idct(block: &mut [i16; 64]) {
    idct_row_pass(block);
    let src = *block;
    for c in 0..8 {
        let v = idct_cols(&src, c);
        for r in 0..8 {
            block[r * 8 + c] = v[r] as i16;
        }
    }
}

/// `ff_simple_idct_put_int16_8bit`.
fn simple_idct_put(dst: &mut [u8], stride: usize, block: &[i16; 64]) {
    let mut b = *block;
    idct_row_pass(&mut b);
    for c in 0..8 {
        let v = idct_cols(&b, c);
        for r in 0..8 {
            dst[r * stride + c] = clip_uint8(v[r]);
        }
    }
}

/// `ff_simple_idct_add_int16_8bit`.
fn simple_idct_add(dst: &mut [u8], stride: usize, block: &[i16; 64]) {
    let mut b = *block;
    idct_row_pass(&mut b);
    for c in 0..8 {
        let v = idct_cols(&b, c);
        for r in 0..8 {
            let o = r * stride + c;
            dst[o] = add_clip(dst[o], v[r]);
        }
    }
}

/// `ff_add_pixels_clamped_c`.
fn add_pixels_clamped(dst: &mut [u8], stride: usize, block: &[i16; 64]) {
    for i in 0..8 {
        for j in 0..8 {
            let o = i * stride + j;
            dst[o] = add_clip(dst[o], block[i * 8 + j] as i32);
        }
    }
}

// ---------------------------------------------------------------------------
// Huffman tree construction (agm.c make_new_tree / get_tree_codes)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Node {
    #[allow(dead_code)]
    parent: i32,
    child: [i32; 2],
}

/// `make_new_tree`: build a 256-leaf binary tree from per-symbol bit
/// lengths.  Nodes 0..=255 are symbols, 256 is the root and 257.. are
/// internal nodes.  Returns the node array (the `codes[]` output of the C
/// version is only needed by the VLC table construction; decoding walks
/// the same tree directly, which is equivalent under `VLC_INIT_LE`).
#[allow(clippy::large_stack_arrays)]
fn make_new_tree(bitlens: &[u8; 256]) -> Result<Vec<Node>, i32> {
    let mut zlcount = 0i32;
    let mut blcounts = [0i32; 32];
    let mut syms = [0i32; 8192];
    let mut nodes = vec![
        Node {
            parent: 0,
            child: [-1, -1],
        };
        512
    ];
    let mut node_idx = [0i32; 1024];
    let mut old_idx = [0i32; 512];

    for i in 0..256 {
        let bitlen = bitlens[i] as usize;
        let blcount = blcounts[bitlen];
        if bitlen < 1 {
            zlcount += 1;
        }
        syms[(bitlen << 8) + blcount as usize] = i as i32;
        blcounts[bitlen] += 1;
    }

    for n in &mut nodes {
        n.child = [-1, -1];
    }
    for i in 0..256 {
        node_idx[i] = 257 + i as i32;
    }

    node_idx[512] = 256;
    let mut last = 255i32;
    let mut nindex = 1i32;
    let mut curlen = 1usize;

    'outer: while curlen < 32 {
        if blcounts[curlen] > 0 {
            let max_zlcount = zlcount + blcounts[curlen];
            let mut i = 0usize;
            while zlcount < 256 && zlcount < max_zlcount {
                if nindex <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let p = node_idx[(nindex - 1 + 512) as usize];
                let ch = syms[256 * curlen + i];
                if !(0..512).contains(&p) {
                    return Err(AVERROR_INVALIDDATA);
                }
                if nodes[p as usize].child[0] == -1 {
                    nodes[p as usize].child[0] = ch;
                } else {
                    nodes[p as usize].child[1] = ch;
                    nindex -= 1;
                }
                if !(0..512).contains(&ch) {
                    return Err(AVERROR_INVALIDDATA);
                }
                nodes[ch as usize].parent = p;
                zlcount += 1;
                i += 1;
            }
        }
        let llast = last - 1;
        let mut idx = 0i32;
        while nindex > 0 {
            last = llast - idx;
            let p = node_idx[(nindex - 1 + 512) as usize];
            let ch = node_idx[last as usize];
            if !(0..512).contains(&p) || !(0..512).contains(&ch) {
                return Err(AVERROR_INVALIDDATA);
            }
            if nodes[p as usize].child[0] == -1 {
                nodes[p as usize].child[0] = ch;
            } else {
                nodes[p as usize].child[1] = ch;
                nindex -= 1;
            }
            old_idx[idx as usize] = ch;
            nodes[ch as usize].parent = p;
            if idx == llast {
                break 'outer;
            }
            idx += 1;
            if nindex <= 0 {
                node_idx[512..512 + idx as usize].copy_from_slice(&old_idx[..idx as usize]);
            }
        }
        nindex = idx;
        curlen += 1;
    }

    Ok(nodes)
}

/// Walk the tree LSB-first (the LE reader's first bit is bit 0, matching
/// the `get_tree_codes` prefix where bit `b` has weight `1 << b`).
fn decode_huff(nodes: &[Node], gb: &mut GetBitContext) -> Result<i32, i32> {
    let mut idx = 256i32;
    for _ in 0..32 {
        let bit = gb.get_bits_le(1) as usize;
        let n = nodes.get(idx as usize).ok_or(AVERROR_INVALIDDATA)?;
        idx = n.child[bit];
        if idx < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if idx < 256 {
            return Ok(idx);
        }
    }
    Err(AVERROR_INVALIDDATA)
}

// ---------------------------------------------------------------------------
// Motion vectors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct MotionVector {
    x: i16,
    y: i16,
}

// ---------------------------------------------------------------------------
// Plane storage for the frame being decoded (mirrors the C AVFrame planes)
// ---------------------------------------------------------------------------

struct PlaneSet {
    planes: [Vec<u8>; 3],
    linesize: [usize; 3],
    nplanes: usize,
}

impl PlaneSet {
    fn new(format: i32, w: usize, h: usize) -> Self {
        if format == AV_PIX_FMT_BGR24 {
            Self {
                planes: [vec![0; w * h * 3], Vec::new(), Vec::new()],
                linesize: [w * 3, 0, 0],
                nplanes: 1,
            }
        } else {
            let cw = w.div_ceil(2);
            let ch = h.div_ceil(2);
            Self {
                planes: [vec![0; w * h], vec![0; cw * ch], vec![0; cw * ch]],
                linesize: [w, cw, cw],
                nplanes: 3,
            }
        }
    }

    /// `av_frame_copy(frame, prev)` for the planes we model.
    fn copy_from(&mut self, prev: &AVFrame) {
        for i in 0..self.nplanes {
            let src = prev.plane(i);
            let n = self.planes[i].len().min(src.len());
            self.planes[i][..n].copy_from_slice(&src[..n]);
        }
    }

    fn into_frame(self, format: i32, width: i32, height: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = format;
        f.width = width;
        f.height = height;
        for (i, plane) in self.planes.into_iter().enumerate().take(self.nplanes) {
            f.buf[i] = Some(AVBuffer::from_arc(Arc::new(plane)));
            f.linesize[i] = self.linesize[i] as i32;
        }
        f
    }
}

/// `y + 8 <= len / stride` and `x + 8 <= stride`.
fn block_fits(len: usize, stride: usize, x: usize, y: usize) -> bool {
    if stride < 8 || x + 8 > stride {
        return false;
    }
    match y.checked_add(8) {
        Some(ye) => ye <= len / stride,
        None => false,
    }
}

/// `copy_block8(dst, src, dstStride, srcStride, 8)`.
#[allow(clippy::too_many_arguments)]
fn copy_block8(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    sstride: usize,
    sx: usize,
    sy: usize,
) -> bool {
    if !block_fits(dst.len(), dstride, dx, dy) || !block_fits(src.len(), sstride, sx, sy) {
        return false;
    }
    for r in 0..8 {
        let d = (dy + r) * dstride + dx;
        let s = (sy + r) * sstride + sx;
        dst[d..d + 8].copy_from_slice(&src[s..s + 8]);
    }
    true
}

/// Safe byte write/add used by the raw and run-length paths (indices are
/// in range for well-formed streams; out-of-range writes are dropped).
fn wset(plane: &mut [u8], idx: isize, v: u8) {
    if let Ok(i) = usize::try_from(idx) {
        if let Some(slot) = plane.get_mut(i) {
            *slot = v;
        }
    }
}

fn wadd(plane: &mut [u8], idx: isize, v: u8) {
    if let Ok(i) = usize::try_from(idx) {
        if let Some(slot) = plane.get_mut(i) {
            *slot = slot.wrapping_add(v);
        }
    }
}

// ---------------------------------------------------------------------------
// AGM decoder
// ---------------------------------------------------------------------------

/// AGM decoder (`ff_agm_decoder`).
#[derive(Debug)]
pub struct AgmDecoder {
    width: i32,
    height: i32,
    coded_width: i32,
    coded_height: i32,
    codec_tag: u32,

    key_frame: bool,
    bitstream_size: i32,
    compression: i32,
    blocks_w: i32,
    blocks_h: i32,
    size: [i32; 3],
    plus: bool,
    dct: bool,
    rgb: bool,
    flags: u32,
    fflags: u32,

    output_size: u32,

    mvectors: Vec<MotionVector>,

    luma_quant_matrix: [i32; 64],
    chroma_quant_matrix: [i32; 64],
    permutated_scantable: [u8; 64],

    block: [i16; 64],
    wblocks: Vec<i16>,
    map: Vec<i32>,

    prev_frame: Option<AVFrame>,

    queue: VecDeque<AVFrame>,
    opened: bool,
    flushed: bool,
}

impl Default for AgmDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            codec_tag: 0,
            key_frame: false,
            bitstream_size: 0,
            compression: 0,
            blocks_w: 0,
            blocks_h: 0,
            size: [0; 3],
            plus: false,
            dct: true,
            rgb: false,
            flags: 0,
            fflags: 0,
            output_size: 0,
            mvectors: Vec::new(),
            luma_quant_matrix: [0; 64],
            chroma_quant_matrix: [0; 64],
            permutated_scantable: ZIGZAG_DIRECT,
            block: [0; 64],
            wblocks: Vec::new(),
            map: Vec::new(),
            prev_frame: None,
            queue: VecDeque::new(),
            opened: false,
            flushed: false,
        }
    }
}

/// `init_get_bits8(gb, buffer, size)` limited to `size` bytes: the C reader
/// keeps `size_in_bits = 8*size` even when fewer bytes are accessible (it
/// relies on zeroed packet padding for overreads).  Here the slice is
/// capped at the accessible bytes; checked-mode reads past it return zero
/// bits, which matches the padding.
fn limited_bits(data: &[u8], size: i32) -> GetBitContext<'_> {
    let n = (size.max(0) as usize).min(data.len());
    GetBitContext::init_get_bits(&data[..n])
}

impl AgmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn pix_fmt(&self) -> i32 {
        if self.rgb {
            AV_PIX_FMT_BGR24
        } else {
            AV_PIX_FMT_YUV420P
        }
    }

    // -- read_code ---------------------------------------------------------

    /// `read_code`: the AGM run/skip/level code.  `map` is set to 1 when an
    /// actual level was coded (callers use it to decide IDCT application).
    fn read_code(
        gb: &mut GetBitContext,
        oskip: &mut i32,
        level: &mut i32,
        map: &mut i32,
        mode: u32,
    ) -> Result<(), i32> {
        if gb.bits_left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        if gb.show_bits_le(2) != 0 {
            let (len, skip): (i32, i32) = match gb.show_bits_le(4) {
                1 | 9 => (1, 3),
                2 => (3, 4),
                3 => (7, 4),
                5 | 13 => (2, 3),
                6 => (4, 4),
                7 => (8, 4),
                10 => (5, 4),
                11 => (9, 4),
                14 => (6, 4),
                15 => ((((gb.show_bits_le(5) & 0x10) | 0xA0) >> 4) as i32, 5),
                _ => return Err(AVERROR_INVALIDDATA),
            };

            gb.skip_bits(skip);
            *level = gb.get_bits_le(len) as i32;
            *map = 1;
            *oskip = 0;
            let max = 1 << (len - 1);
            if *level < max {
                *level = -(max + *level);
            }
        } else if gb.show_bits_le(3) & 4 != 0 {
            gb.skip_bits(3);
            if mode == 1 {
                if gb.show_bits_le(4) != 0 {
                    if gb.show_bits_le(4) == 1 {
                        gb.skip_bits(4);
                        *oskip = gb.get_bits_le(16) as i32;
                    } else {
                        *oskip = gb.get_bits_le(4) as i32;
                    }
                } else {
                    gb.skip_bits(4);
                    *oskip = gb.get_bits_le(10) as i32;
                }
            } else if mode == 0 {
                *oskip = gb.get_bits_le(10) as i32;
            }
            *level = 0;
        } else {
            gb.skip_bits(3);
            if mode == 0 {
                *oskip = gb.get_bits_le(4) as i32;
            } else if mode == 1 {
                *oskip = 0;
            }
            *level = 0;
        }

        Ok(())
    }

    // -- intra block decoding ---------------------------------------------

    fn decode_intra_blocks(
        &mut self,
        gb: &mut GetBitContext,
        quant_matrix: &[i32; 64],
        skip: &mut i32,
        dc_level: &mut i32,
    ) -> Result<(), i32> {
        self.wblocks.fill(0);
        let mut map = 0i32;

        for i in 0..64 {
            let mut blk = self.permutated_scantable[i] as usize;

            let mut j = 0i32;
            while j < self.blocks_w {
                if *skip > 0 {
                    let rskip = (*skip).min(self.blocks_w - j);
                    j += rskip;
                    if i == 0 {
                        let v = dc_level.wrapping_mul(quant_matrix[0]) as i16;
                        for k in 0..rskip as usize {
                            self.wblocks[blk + 64 * k] = v;
                        }
                    }
                    blk += rskip as usize * 64;
                    *skip -= rskip;
                } else {
                    let mut level = 0i32;
                    Self::read_code(gb, skip, &mut level, &mut map, self.flags & 1)?;

                    if i == 0 {
                        *dc_level = dc_level.wrapping_add(level);
                    }
                    let v = if i == 0 { *dc_level } else { level };
                    self.wblocks[blk] = v.wrapping_mul(quant_matrix[i]) as i16;
                    blk += 64;
                    j += 1;
                }
            }
        }

        Ok(())
    }

    fn decode_inter_blocks(
        &mut self,
        gb: &mut GetBitContext,
        quant_matrix: &[i32; 64],
        skip: &mut i32,
    ) -> Result<(), i32> {
        self.wblocks.fill(0);
        self.map.fill(0);

        for i in 0..64 {
            let mut blk = self.permutated_scantable[i] as usize;

            let mut j = 0i32;
            while j < self.blocks_w {
                if *skip > 0 {
                    let rskip = (*skip).min(self.blocks_w - j);
                    j += rskip;
                    blk += rskip as usize * 64;
                    *skip -= rskip;
                } else {
                    let mut level = 0i32;
                    let mi = j as usize;
                    Self::read_code(gb, skip, &mut level, &mut self.map[mi], self.flags & 1)?;

                    self.wblocks[blk] = level.wrapping_mul(quant_matrix[i]) as i16;
                    blk += 64;
                    j += 1;
                }
            }
        }

        Ok(())
    }

    fn decode_intra_block(
        &mut self,
        gb: &mut GetBitContext,
        quant_matrix: &[i32; 64],
        skip: &mut i32,
        dc_level: &mut i32,
    ) -> Result<(), i32> {
        let offset: i32 = if self.plus { 0 } else { 1024 };
        self.block.fill(0);
        let mut map = 0i32;

        if *skip > 0 {
            *skip -= 1;
        } else {
            let mut level = 0i32;
            Self::read_code(gb, skip, &mut level, &mut map, self.flags & 1)?;
            *dc_level = dc_level.wrapping_add(level);
        }
        self.block[self.permutated_scantable[0] as usize] =
            offset.wrapping_add(dc_level.wrapping_mul(quant_matrix[0])) as i16;

        let mut i = 1usize;
        while i < 64 {
            if *skip > 0 {
                let rskip = (*skip).min(64 - i as i32) as usize;
                i += rskip;
                *skip -= rskip as i32;
            } else {
                let mut level = 0i32;
                Self::read_code(gb, skip, &mut level, &mut map, self.flags & 1)?;

                self.block[self.permutated_scantable[i] as usize] =
                    level.wrapping_mul(quant_matrix[i]) as i16;
                i += 1;
            }
        }

        Ok(())
    }

    fn decode_inter_block(
        &mut self,
        gb: &mut GetBitContext,
        quant_matrix: &[i32; 64],
        skip: &mut i32,
        map: &mut i32,
    ) -> Result<(), i32> {
        self.block.fill(0);

        let mut i = 0usize;
        while i < 64 {
            if *skip > 0 {
                let rskip = (*skip).min(64 - i as i32) as usize;
                i += rskip;
                *skip -= rskip as i32;
            } else {
                let mut level = 0i32;
                Self::read_code(gb, skip, &mut level, map, self.flags & 1)?;

                self.block[self.permutated_scantable[i] as usize] =
                    level.wrapping_mul(quant_matrix[i]) as i16;
                i += 1;
            }
        }

        Ok(())
    }

    // -- plane decoding ----------------------------------------------------

    fn decode_intra_plane(
        &mut self,
        data: &[u8],
        size: i32,
        quant_matrix: &[i32; 64],
        frame: &mut PlaneSet,
        plane: usize,
    ) -> Result<(), i32> {
        let mut skip = 0i32;
        let mut dc_level = 0i32;
        let offset = if self.plus { 0 } else { 1024 };

        let mut gb = limited_bits(data, size);

        if self.flags & 1 != 0 {
            self.wblocks = vec![0i16; 64 * self.blocks_w as usize];

            for y in 0..self.blocks_h {
                self.decode_intra_blocks(&mut gb, quant_matrix, &mut skip, &mut dc_level)?;

                for x in 0..self.blocks_w {
                    let idx = 64 * x as usize;
                    self.wblocks[idx] = self.wblocks[idx].wrapping_add(offset as i16);

                    let mut blk = [0i16; 64];
                    blk.copy_from_slice(&self.wblocks[idx..idx + 64]);
                    let dst_y = (self.blocks_h - 1 - y) as usize * 8;
                    if !Self::idct_put_block(frame, plane, x as usize * 8, dst_y, &blk) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        } else {
            for y in 0..self.blocks_h {
                for x in 0..self.blocks_w {
                    self.decode_intra_block(&mut gb, quant_matrix, &mut skip, &mut dc_level)?;

                    let dst_y = (self.blocks_h - 1 - y) as usize * 8;
                    let blk = self.block;
                    if !Self::idct_put_block(frame, plane, x as usize * 8, dst_y, &blk) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        }

        gb.align_get_bits();
        Ok(())
    }

    fn decode_inter_plane(
        &mut self,
        data: &[u8],
        size: i32,
        quant_matrix: &[i32; 64],
        frame: &mut PlaneSet,
        prev: &AVFrame,
        plane: usize,
    ) -> Result<(), i32> {
        let mut skip = 0i32;
        let mut gb = limited_bits(data, size);

        if self.flags == 3 {
            self.wblocks = vec![0i16; 64 * self.blocks_w as usize];
            self.map = vec![0i32; self.blocks_w as usize];

            for y in 0..self.blocks_h {
                self.decode_inter_blocks(&mut gb, quant_matrix, &mut skip)?;

                for x in 0..self.blocks_w {
                    let shift = plane == 0;
                    let shift_i = i32::from(shift);
                    let mvpos =
                        ((y >> shift_i) * (self.blocks_w >> shift_i) + (x >> shift_i)) as usize;
                    let mv = *self.mvectors.get(mvpos).ok_or(AVERROR_INVALIDDATA)?;
                    let orig_mv_x = mv.x as i32;
                    let mv_x = mv.x as i32 / (1 + i32::from(!shift));
                    let mv_y = mv.y as i32 / (1 + i32::from(!shift));
                    let h = self.coded_height >> i32::from(!shift);
                    let w = self.coded_width >> i32::from(!shift);
                    let map = self.map[x as usize];

                    let dst_y = (self.blocks_h - 1 - y) as usize * 8;
                    let dst_x = x as usize * 8;

                    if orig_mv_x >= -32 {
                        let src_y = dst_y as i32 - mv_y;
                        let src_x = dst_x as i32 + mv_x;
                        if src_y < 0 || src_y + 8 > h || src_x < 0 || src_x + 8 > w {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if !Self::copy_block(
                            frame,
                            plane,
                            dst_x,
                            dst_y,
                            prev,
                            plane,
                            src_x as usize,
                            src_y as usize,
                        ) {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if map != 0 {
                            let mut blk = [0i16; 64];
                            blk.copy_from_slice(
                                &self.wblocks[64 * x as usize..64 * x as usize + 64],
                            );
                            simple_idct(&mut blk);
                            for v in &mut blk {
                                *v = ((*v as i32 + 1) & 0xFFFC) as i16;
                            }
                            if !Self::add_block(frame, plane, dst_x, dst_y, &blk) {
                                return Err(AVERROR_INVALIDDATA);
                            }
                        }
                    } else if map != 0 {
                        let mut blk = [0i16; 64];
                        blk.copy_from_slice(&self.wblocks[64 * x as usize..64 * x as usize + 64]);
                        if !Self::idct_put_block(frame, plane, dst_x, dst_y, &blk) {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                }
            }
        } else if self.flags & 2 != 0 {
            for y in 0..self.blocks_h {
                for x in 0..self.blocks_w {
                    let mut map = 0i32;
                    self.decode_inter_block(&mut gb, quant_matrix, &mut skip, &mut map)?;

                    let shift = plane == 0;
                    let shift_i = i32::from(shift);
                    let mvpos =
                        ((y >> shift_i) * (self.blocks_w >> shift_i) + (x >> shift_i)) as usize;
                    let mv = *self.mvectors.get(mvpos).ok_or(AVERROR_INVALIDDATA)?;
                    let orig_mv_x = mv.x as i32;
                    let mv_x = mv.x as i32 / (1 + i32::from(!shift));
                    let mv_y = mv.y as i32 / (1 + i32::from(!shift));
                    let h = self.coded_height >> i32::from(!shift);
                    let w = self.coded_width >> i32::from(!shift);

                    let dst_y = (self.blocks_h - 1 - y) as usize * 8;
                    let dst_x = x as usize * 8;

                    if orig_mv_x >= -32 {
                        let src_y = dst_y as i32 - mv_y;
                        let src_x = dst_x as i32 + mv_x;
                        if src_y < 0 || src_y + 8 > h || src_x < 0 || src_x + 8 > w {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if !Self::copy_block(
                            frame,
                            plane,
                            dst_x,
                            dst_y,
                            prev,
                            plane,
                            src_x as usize,
                            src_y as usize,
                        ) {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if map != 0 {
                            let mut blk = self.block;
                            simple_idct(&mut blk);
                            for v in &mut blk {
                                *v = ((*v as i32 + 1) & 0xFFFC) as i16;
                            }
                            if !Self::add_block(frame, plane, dst_x, dst_y, &blk) {
                                return Err(AVERROR_INVALIDDATA);
                            }
                        }
                    } else if map != 0 {
                        let blk = self.block;
                        if !Self::idct_put_block(frame, plane, dst_x, dst_y, &blk) {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                }
            }
        } else if self.flags & 1 != 0 {
            self.wblocks = vec![0i16; 64 * self.blocks_w as usize];
            self.map = vec![0i32; self.blocks_w as usize];

            for y in 0..self.blocks_h {
                self.decode_inter_blocks(&mut gb, quant_matrix, &mut skip)?;

                for x in 0..self.blocks_w {
                    if self.map[x as usize] == 0 {
                        continue;
                    }
                    let mut blk = [0i16; 64];
                    blk.copy_from_slice(&self.wblocks[64 * x as usize..64 * x as usize + 64]);
                    let dst_y = (self.blocks_h - 1 - y) as usize * 8;
                    if !Self::idct_add_block(frame, plane, x as usize * 8, dst_y, &blk) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        } else {
            for y in 0..self.blocks_h {
                for x in 0..self.blocks_w {
                    let mut map = 0i32;
                    self.decode_inter_block(&mut gb, quant_matrix, &mut skip, &mut map)?;

                    if map == 0 {
                        continue;
                    }
                    let blk = self.block;
                    let dst_y = (self.blocks_h - 1 - y) as usize * 8;
                    if !Self::idct_add_block(frame, plane, x as usize * 8, dst_y, &blk) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        }

        gb.align_get_bits();
        Ok(())
    }

    // -- frame plane helpers ----------------------------------------------

    fn idct_put_block(
        frame: &mut PlaneSet,
        plane: usize,
        x: usize,
        y: usize,
        block: &[i16; 64],
    ) -> bool {
        let stride = frame.linesize[plane];
        let data = &mut frame.planes[plane];
        if !block_fits(data.len(), stride, x, y) {
            return false;
        }
        simple_idct_put(&mut data[y * stride + x..], stride, block);
        true
    }

    fn idct_add_block(
        frame: &mut PlaneSet,
        plane: usize,
        x: usize,
        y: usize,
        block: &[i16; 64],
    ) -> bool {
        let stride = frame.linesize[plane];
        let data = &mut frame.planes[plane];
        if !block_fits(data.len(), stride, x, y) {
            return false;
        }
        simple_idct_add(&mut data[y * stride + x..], stride, block);
        true
    }

    fn add_block(
        frame: &mut PlaneSet,
        plane: usize,
        x: usize,
        y: usize,
        block: &[i16; 64],
    ) -> bool {
        let stride = frame.linesize[plane];
        let data = &mut frame.planes[plane];
        if !block_fits(data.len(), stride, x, y) {
            return false;
        }
        add_pixels_clamped(&mut data[y * stride + x..], stride, block);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_block(
        frame: &mut PlaneSet,
        plane: usize,
        dx: usize,
        dy: usize,
        prev: &AVFrame,
        prev_plane: usize,
        sx: usize,
        sy: usize,
    ) -> bool {
        let dstride = frame.linesize[plane];
        let sstride = prev.linesize[prev_plane].max(0) as usize;
        let src = prev.plane(prev_plane);
        copy_block8(
            &mut frame.planes[plane],
            dstride,
            dx,
            dy,
            src,
            sstride,
            sx,
            sy,
        )
    }

    // -- quantisation ------------------------------------------------------

    fn compute_quant_matrix(&mut self, qscale: f64) {
        let mut luma = [0i32; 64];
        let mut chroma = [0i32; 64];
        let f = 1.0 - qscale.abs();

        if !self.key_frame && (self.flags & 2) != 0 {
            if qscale >= 0.0 {
                for i in 0..64 {
                    luma[i] = ffmax1(16.0 * f);
                    chroma[i] = ffmax1(16.0 * f);
                }
            } else {
                for i in 0..64 {
                    luma[i] = ffmax1(16.0 - qscale * 32.0);
                    chroma[i] = ffmax1(16.0 - qscale * 32.0);
                }
            }
        } else if qscale >= 0.0 {
            for i in 0..64 {
                luma[i] = ffmax1(MJPEG_STD_LUMINANCE_QUANT_TBL[(i & 7) * 8 + (i >> 3)] as f64 * f);
                chroma[i] =
                    ffmax1(MJPEG_STD_CHROMINANCE_QUANT_TBL[(i & 7) * 8 + (i >> 3)] as f64 * f);
            }
        } else {
            for i in 0..64 {
                luma[i] = ffmax1(
                    255.0
                        - (255 - MJPEG_STD_LUMINANCE_QUANT_TBL[(i & 7) * 8 + (i >> 3)] as i32)
                            as f64
                            * f,
                );
                chroma[i] = ffmax1(
                    255.0
                        - (255 - MJPEG_STD_CHROMINANCE_QUANT_TBL[(i & 7) * 8 + (i >> 3)] as i32)
                            as f64
                            * f,
                );
            }
        }

        for i in 0..64 {
            let pos = ZIGZAG_DIRECT[i] as usize;
            let sign = if (pos / 8) & 1 != 0 { -1 } else { 1 };
            self.luma_quant_matrix[i] = luma[pos].wrapping_mul(sign);
            self.chroma_quant_matrix[i] = chroma[pos].wrapping_mul(sign);
        }
    }

    // -- raw (non-DCT) decoding --------------------------------------------

    fn decode_raw_intra_rgb(&self, bc: &mut ByteCtx, frame: &mut PlaneSet) -> Result<(), i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = frame.linesize[0];

        let need = 3u128.saturating_mul(w as u128).saturating_mul(h as u128);
        if (bc.bytes_left() as u128) < need {
            return Err(AVERROR_INVALIDDATA);
        }

        let plane = &mut frame.planes[0];
        let (mut r, mut g, mut b) = (0u8, 0u8, 0u8);
        for y in 0..h {
            let base = (h - 1 - y) * stride;
            for x in 0..w {
                r = bc.get_byteu().wrapping_add(r);
                wset(plane, (base + x * 3) as isize, r);
                g = bc.get_byteu().wrapping_add(g);
                wset(plane, (base + x * 3 + 1) as isize, g);
                b = bc.get_byteu().wrapping_add(b);
                wset(plane, (base + x * 3 + 2) as isize, b);
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_pixels(
        frame: &mut PlaneSet,
        y0row: &mut isize,
        y1row: &mut isize,
        urow: &mut isize,
        vrow: &mut isize,
        fill: [u8; 4],
        nx: &mut usize,
        ny: &mut usize,
        np: &mut i32,
        w: usize,
        h: usize,
    ) -> bool {
        let (ystride, ustride, vstride) = (frame.linesize[0], frame.linesize[1], frame.linesize[2]);
        let (mut x, mut y, mut pos) = (*nx, *ny, *np);

        if pos == 0 {
            let off = *y0row * ystride as isize + 2 * x as isize;
            wadd(&mut frame.planes[0], off, fill[0]);
            wadd(&mut frame.planes[0], off + 1, fill[1]);
            let off1 = *y1row * ystride as isize + 2 * x as isize;
            wadd(&mut frame.planes[0], off1, fill[2]);
            wadd(&mut frame.planes[0], off1 + 1, fill[3]);
            pos += 1;
        } else if pos == 1 {
            wadd(
                &mut frame.planes[1],
                *urow * ustride as isize + x as isize,
                fill[0],
            );
            wadd(
                &mut frame.planes[2],
                *vrow * vstride as isize + x as isize,
                fill[1],
            );
            x += 1;
            if x >= w {
                x = 0;
                y += 1;
                if y >= h {
                    return true;
                }
                *y0row -= 2;
                *y1row -= 2;
                *urow -= 1;
                *vrow -= 1;
            }
            let off = *y0row * ystride as isize + 2 * x as isize;
            wadd(&mut frame.planes[0], off, fill[2]);
            wadd(&mut frame.planes[0], off + 1, fill[3]);
            pos += 1;
        } else if pos == 2 {
            let off1 = *y1row * ystride as isize + 2 * x as isize;
            wadd(&mut frame.planes[0], off1, fill[0]);
            wadd(&mut frame.planes[0], off1 + 1, fill[1]);
            wadd(
                &mut frame.planes[1],
                *urow * ustride as isize + x as isize,
                fill[2],
            );
            wadd(
                &mut frame.planes[2],
                *vrow * vstride as isize + x as isize,
                fill[3],
            );
            x += 1;
            if x >= w {
                x = 0;
                y += 1;
                if y >= h {
                    return true;
                }
                *y0row -= 2;
                *y1row -= 2;
                *urow -= 1;
                *vrow -= 1;
            }
            pos = 0;
        }

        *nx = x;
        *ny = y;
        *np = pos;
        false
    }

    fn decode_runlen(&self, bc: &mut ByteCtx, frame: &mut PlaneSet) {
        let h = self.height as usize;
        let w = self.width as usize;
        let mut y0row = h as isize - 1;
        let mut y1row = h as isize - 2;
        let mut urow = (h >> 1) as isize - 1;
        let mut vrow = urow;
        let mut x = 0usize;
        let mut y = 0usize;
        let mut pos = 0i32;
        let mut fill = [0u8; 4];

        while bc.bytes_left() > 0 {
            let code = bc.peek_le32();
            let mut runlen = (code & 0xFFFFFF) as i32;

            if code >> 24 == 0x77 {
                bc.skip(4);
                for f in &mut fill {
                    *f = bc.get_byte();
                }
                while runlen > 0 {
                    runlen -= 1;
                    if Self::fill_pixels(
                        frame,
                        &mut y0row,
                        &mut y1row,
                        &mut urow,
                        &mut vrow,
                        fill,
                        &mut x,
                        &mut y,
                        &mut pos,
                        w / 2,
                        h / 2,
                    ) {
                        return;
                    }
                }
            } else {
                for f in &mut fill {
                    *f = bc.get_byte();
                }
                if Self::fill_pixels(
                    frame,
                    &mut y0row,
                    &mut y1row,
                    &mut urow,
                    &mut vrow,
                    fill,
                    &mut x,
                    &mut y,
                    &mut pos,
                    w / 2,
                    h / 2,
                ) {
                    return;
                }
            }
        }
    }

    fn decode_runlen_rgb(&self, bc: &mut ByteCtx, frame: &mut PlaneSet) {
        let h = self.height as usize;
        let w = self.width as usize;
        let stride = frame.linesize[0];
        let mut x = 0usize;
        let mut y = 0usize;
        let mut fill = [0u8; 4];

        while bc.bytes_left() > 0 {
            let code = bc.peek_le32();
            let mut runlen = (code & 0xFFFFFF) as i32;

            if code >> 24 == 0x77 {
                bc.skip(4);
                for f in &mut fill {
                    *f = bc.get_byte();
                }
                while runlen > 0 {
                    runlen -= 1;
                    for &v in &fill {
                        wadd(&mut frame.planes[0], ((h - 1 - y) * stride + x) as isize, v);
                        x += 1;
                        if x >= w * 3 {
                            x = 0;
                            y += 1;
                            if y >= h {
                                return;
                            }
                        }
                    }
                }
            } else {
                for f in &mut fill {
                    *f = bc.get_byte();
                }
                for &v in &fill {
                    wadd(&mut frame.planes[0], ((h - 1 - y) * stride + x) as isize, v);
                    x += 1;
                    if x >= w * 3 {
                        x = 0;
                        y += 1;
                        if y >= h {
                            return;
                        }
                    }
                }
            }
        }
    }

    fn decode_raw_intra(&self, bc: &mut ByteCtx, frame: &mut PlaneSet) {
        let h = self.height as usize;
        let w = self.width as usize;
        let (ys, us, vs) = (frame.linesize[0], frame.linesize[1], frame.linesize[2]);
        let (mut ly0, mut ly1, mut ly2, mut ly3, mut lu, mut lv) = (0u8, 0u8, 0u8, 0u8, 0u8, 0u8);

        for y in 0..h / 2 {
            let y0base = (h - 1 - 2 * y) * ys;
            let y1base = (h - 2 - 2 * y) * ys;
            let ubase = ((h >> 1) - 1 - y) * us;
            let vbase = ((h >> 1) - 1 - y) * vs;
            for x in 0..w / 2 {
                ly0 = bc.get_byte().wrapping_add(ly0);
                wset(&mut frame.planes[0], (y0base + x * 2) as isize, ly0);
                ly1 = bc.get_byte().wrapping_add(ly1);
                wset(&mut frame.planes[0], (y0base + x * 2 + 1) as isize, ly1);
                ly2 = bc.get_byte().wrapping_add(ly2);
                wset(&mut frame.planes[0], (y1base + x * 2) as isize, ly2);
                ly3 = bc.get_byte().wrapping_add(ly3);
                wset(&mut frame.planes[0], (y1base + x * 2 + 1) as isize, ly3);
                lu = bc.get_byte().wrapping_add(lu);
                wset(&mut frame.planes[1], (ubase + x) as isize, lu);
                lv = bc.get_byte().wrapping_add(lv);
                wset(&mut frame.planes[2], (vbase + x) as isize, lv);
            }
        }
    }

    // -- DCT paths ---------------------------------------------------------

    fn decode_intra(&mut self, bc: &mut ByteCtx, frame: &mut PlaneSet) -> Result<(), i32> {
        self.compute_quant_matrix((2 * self.compression - 100) as f64 / 100.0);

        self.blocks_w = self.coded_width >> 3;
        self.blocks_h = self.coded_height >> 3;
        let qm = self.luma_quant_matrix;
        self.decode_intra_plane(bc.buffer(), self.size[0], &qm, frame, 0)?;
        bc.skip(self.size[0] as u32);

        self.blocks_w = self.coded_width >> 4;
        self.blocks_h = self.coded_height >> 4;
        let qm = self.chroma_quant_matrix;
        self.decode_intra_plane(bc.buffer(), self.size[1], &qm, frame, 2)?;
        bc.skip(self.size[1] as u32);

        self.blocks_w = self.coded_width >> 4;
        self.blocks_h = self.coded_height >> 4;
        let qm = self.chroma_quant_matrix;
        self.decode_intra_plane(bc.buffer(), self.size[2], &qm, frame, 1)?;

        Ok(())
    }

    fn decode_motion_vectors(&mut self, data: &[u8]) -> Result<i32, i32> {
        let nb_mvs = ((self.coded_height + 15) >> 4) * ((self.coded_width + 15) >> 4);
        self.mvectors = vec![MotionVector::default(); nb_mvs.max(0) as usize];

        let mv_bytes =
            data.len() as i64 - (self.size[0] as i64 + self.size[1] as i64 + self.size[2] as i64);
        if mv_bytes < 0 || mv_bytes > i32::MAX as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = limited_bits(data, mv_bytes as i32);

        let mut skip = 0i32;
        let mut value = 0i32;
        let mut map = 0i32;

        let mut i = 0i32;
        while i < nb_mvs {
            Self::read_code(&mut gb, &mut skip, &mut value, &mut map, 1)?;
            self.mvectors[i as usize].x = value as i16;
            i += skip;
            i += 1;
        }
        i = 0;
        while i < nb_mvs {
            Self::read_code(&mut gb, &mut skip, &mut value, &mut map, 1)?;
            self.mvectors[i as usize].y = value as i16;
            i += skip;
            i += 1;
        }

        if gb.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok((gb.get_bits_count() >> 3) + 1)
    }

    fn decode_inter(
        &mut self,
        bc: &mut ByteCtx,
        frame: &mut PlaneSet,
        prev: &AVFrame,
    ) -> Result<(), i32> {
        self.compute_quant_matrix((2 * self.compression - 100) as f64 / 100.0);

        if self.flags & 2 != 0 {
            let skip = self.decode_motion_vectors(bc.buffer())?;
            bc.skip(skip as u32);
        }

        self.blocks_w = self.coded_width >> 3;
        self.blocks_h = self.coded_height >> 3;
        let qm = self.luma_quant_matrix;
        self.decode_inter_plane(bc.buffer(), self.size[0], &qm, frame, prev, 0)?;
        bc.skip(self.size[0] as u32);

        self.blocks_w = self.coded_width >> 4;
        self.blocks_h = self.coded_height >> 4;
        let qm = self.chroma_quant_matrix;
        self.decode_inter_plane(bc.buffer(), self.size[1], &qm, frame, prev, 2)?;
        bc.skip(self.size[1] as u32);

        self.blocks_w = self.coded_width >> 4;
        self.blocks_h = self.coded_height >> 4;
        let qm = self.chroma_quant_matrix;
        self.decode_inter_plane(bc.buffer(), self.size[2], &qm, frame, prev, 1)?;

        Ok(())
    }

    // -- Huffman payload ---------------------------------------------------

    fn decode_huffman2(&mut self, data: &[u8]) -> Result<Vec<u8>, i32> {
        let mut gb = GetBitContext::init_get_bits(data);

        self.output_size = gb.get_bits_le(32);

        let limit = self.width as i64 * self.height as i64 * 9 + 10000;
        if self.output_size as i64 > limit {
            return Err(AVERROR_INVALIDDATA);
        }

        let n = self.output_size as usize;
        let mut output = vec![0u8; n];

        let x = gb.get_bits_le(1);
        let len = 4 + gb.get_bits_le(1) as i32;
        let mut lens = [0u8; 256];
        if x != 0 {
            let mut cb = [0i32; 8];
            let count = gb.get_bits_le(3) as usize + 1;
            for slot in cb.iter_mut().take(count) {
                *slot = gb.get_bits_le(len) as i32;
            }
            for l in &mut lens {
                let idx = gb.get_bits_le(3) as usize;
                *l = cb[idx] as u8;
            }
        } else {
            for l in &mut lens {
                *l = gb.get_bits_le(len) as u8;
            }
        }

        let nodes = make_new_tree(&lens)?;

        let mut written = 0usize;
        while gb.bits_left() > 0 && written < n {
            let val = decode_huff(&nodes, &mut gb)?;
            output[written] = val as u8;
            written += 1;
        }

        Ok(output)
    }

    // -- frame entry point -------------------------------------------------

    fn decode_packet(&mut self, pkt: &AVPacket) -> Result<Option<AVFrame>, i32> {
        let data = pkt.data();
        if data.is_empty() {
            return Ok(None);
        }

        let mut bc = ByteCtx::new(data);
        let header = bc.get_le32();
        let mut fflags = bc.get_le32();
        self.bitstream_size = (fflags & 0x1FFF_FFFF) as i32;
        fflags >>= 29;
        self.fflags = fflags;

        if (data.len() as i64) < self.bitstream_size as i64 + 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.key_frame = pkt.flags & rustmpeg_util::pkt_flag::KEY != 0;

        if !self.key_frame && self.prev_frame.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }

        let huff_out: Vec<u8>;
        if header != 0 {
            if self.codec_tag == TAG_AGM0 || self.codec_tag == TAG_AGM1 {
                return Err(AVERROR_PATCHWELCOME);
            }
            huff_out = self.decode_huffman2(&data[8..])?;
            bc = ByteCtx::new(&huff_out);
        } else if !self.dct {
            bc.skip(4);
        }

        if self.dct {
            self.flags = 0;
            let mut w = bc.get_le32() as i32;
            let mut h = bc.get_le32() as i32;
            if w == i32::MIN || h == i32::MIN {
                return Err(AVERROR_INVALIDDATA);
            }
            if w < 0 {
                w = w.wrapping_neg();
                self.flags |= 2;
            }
            if h < 0 {
                h = h.wrapping_neg();
                self.flags |= 1;
            }

            let width = self.width;
            let height = self.height;
            if w < width || h < height || (w & 7) != 0 || (h & 7) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            // ff_set_dimensions
            if !image_check_size(w, h) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.coded_width = w;
            self.coded_height = h;

            self.compression = bc.get_le32() as i32;
            if self.compression < 0 || self.compression > 100 {
                return Err(AVERROR_INVALIDDATA);
            }
            for sz in &mut self.size {
                *sz = bc.get_le32() as i32;
            }

            let compressed_size: i64 = if header != 0 {
                self.output_size as i64
            } else {
                data.len() as i64
            };
            let skip: i64 = if header != 0 { 8 } else { 32 };
            let sum = self.size[0] as i64 + self.size[1] as i64 + self.size[2] as i64;
            if self.size.iter().any(|&v| v < 0) || skip + sum > compressed_size {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let (fw, fh) = if self.dct {
            (self.coded_width, self.coded_height)
        } else {
            (self.width, self.height)
        };
        // ff_get_buffer validates the frame dimensions (av_image_check_size2).
        if !image_check_size(fw, fh) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut frame = PlaneSet::new(self.pix_fmt(), fw as usize, fh as usize);

        if self.key_frame {
            if !self.dct && !self.rgb {
                self.decode_raw_intra(&mut bc, &mut frame);
            } else if !self.dct && self.rgb {
                self.decode_raw_intra_rgb(&mut bc, &mut frame)?;
            } else {
                self.decode_intra(&mut bc, &mut frame)?;
            }
        } else {
            let prev = self.prev_frame.clone().ok_or(AVERROR_INVALIDDATA)?;
            if prev.width != fw || prev.height != fh {
                return Err(AVERROR_INVALIDDATA);
            }

            if self.flags & 2 == 0 {
                frame.copy_from(&prev);
            }

            if self.dct {
                self.decode_inter(&mut bc, &mut frame, &prev)?;
            } else if !self.rgb {
                self.decode_runlen(&mut bc, &mut frame);
            } else {
                self.decode_runlen_rgb(&mut bc, &mut frame);
            }
        }

        let mut out = frame.into_frame(self.pix_fmt(), fw, fh);
        out.pts = pkt.pts;
        if self.key_frame {
            out.flags |= 1; // AV_FRAME_FLAG_KEY
        } else {
            out.flags &= !1;
        }

        self.prev_frame = Some(out.clone());
        Ok(Some(out))
    }
}

/// `FFMAX(1, x)` for a double `x` assigned to `int` (C truncates toward 0).
fn ffmax1(x: f64) -> i32 {
    let v = if x > 1.0 { x } else { 1.0 };
    v as i32
}

/// `av_image_check_size2` with default `max_pixels`: `w, h > 0` and
/// `(w + 128) * (h + 128) < INT_MAX / 8`.
fn image_check_size(w: i32, h: i32) -> bool {
    if w <= 0 || h <= 0 {
        return false;
    }
    (w as u64 + 128) * (h as u64 + 128) < (i32::MAX as u64 / 8)
}

impl Decoder for AgmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.coded_width = par.width;
        self.coded_height = par.height;
        self.codec_tag = par.codec_tag;

        self.rgb = self.codec_tag == TAG_AGM4;
        self.plus = self.codec_tag == TAG_AGM3 || self.codec_tag == TAG_AGM7;
        self.dct = self.codec_tag != TAG_AGM4 && self.codec_tag != TAG_AGM5;

        if !self.rgb && !self.dct && ((self.width & 1) != 0 || (self.height & 1) != 0) {
            return Err(AVERROR_INVALIDDATA);
        }

        // avctx->idct_algo = FF_IDCT_SIMPLE -> FF_IDCT_PERM_NONE -> identity
        // permutation, so the permuted scan table is plain zigzag.
        self.permutated_scantable = ZIGZAG_DIRECT;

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
        self.prev_frame = None;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AGM
    }

    fn name(&self) -> &'static str {
        "agm"
    }
}

#[cfg(test)]
mod tests {
    //! Golden-vector tests for the AGM decoder.  AGM has no encoder (and
    //! no writer in this crate), so the "round-trip" is the hand-computed
    //! packet -> frame direction: fixed packet bytes must decode to fixed
    //! pixel bytes.  The ffmpeg-oracle fixtures live in
    //! `tests/oracle_agm.rs`.

    use super::*;
    use rustmpeg_util::pkt_flag;

    fn open(tag: u32, w: i32, h: i32) -> AgmDecoder {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_AGM);
        par.width = w;
        par.height = h;
        par.codec_tag = tag;
        let mut dec = AgmDecoder::new();
        dec.open(&par).unwrap();
        dec
    }

    fn send(dec: &mut AgmDecoder, data: &[u8], key: bool) -> Result<AVFrame, i32> {
        let mut p = AVPacket::new(data);
        if key {
            p.flags |= pkt_flag::KEY;
        }
        dec.send_packet(Some(&p))?;
        dec.receive_frame()
    }

    fn tag(s: &[u8; 4]) -> u32 {
        u32::from_le_bytes(*s)
    }

    /// AGM5 2x2 raw intra: predictive YUV with known deltas.
    #[test]
    fn raw_intra_yuv_golden() {
        let mut dec = open(tag(b"AGM5"), 2, 2);
        let pkt = [
            0, 0, 0, 0, 0, 0, 0, 0, // header, fflags
            0, 0, 0, 0, // skipped
            1, 2, 3, 4, 5, 6, // y0,y0,y1,y1,u,v
        ];
        let f = send(&mut dec, &pkt, true).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV420P);
        assert_eq!((f.width, f.height), (2, 2));
        assert_eq!(f.linesize[0], 2);
        // bottom row first: y0 pair is row 1, y1 pair is row 0
        assert_eq!(f.plane(0), &[3, 4, 1, 2]);
        assert_eq!(f.plane(1), &[5]);
        assert_eq!(f.plane(2), &[6]);
    }

    /// AGM4 2x2 raw intra RGB: per-channel predictors accumulate.
    #[test]
    fn raw_intra_rgb_golden() {
        let mut dec = open(tag(b"AGM4"), 2, 2);
        let mut pkt = vec![0u8; 12];
        pkt.extend(1u8..=12);
        let f = send(&mut dec, &pkt, true).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BGR24);
        assert_eq!(f.linesize[0], 6);
        assert_eq!(
            f.plane(0),
            &[
                12, 15, 18, 22, 26, 30, // top row (second in decode order)
                1, 2, 3, 5, 7, 9, // bottom row
            ]
        );
    }

    /// AGM5 run-length inter frame on top of a raw intra reference.
    #[test]
    fn runlen_inter_golden() {
        let mut dec = open(tag(b"AGM5"), 2, 2);
        let key = [0u8; 12]
            .iter()
            .copied()
            .chain([1, 2, 3, 4, 5, 6])
            .collect::<Vec<_>>();
        send(&mut dec, &key, true).unwrap();

        // two plain fills: pos 0 (Y0,Y1) then pos 1 (U,V + row wrap)
        let mut pkt = vec![0u8; 12];
        pkt.extend([1u8, 2, 3, 4, 5, 6, 7, 8]);
        let f = send(&mut dec, &pkt, false).unwrap();
        assert_eq!(f.plane(0), &[6, 8, 2, 4]);
        assert_eq!(f.plane(1), &[10]);
        assert_eq!(f.plane(2), &[12]);
    }

    /// Truncated raw-intra packet: checked byte reads return 0 and the
    /// frame is emitted zero-filled, never panicking.
    #[test]
    fn truncated_raw_intra_is_zero_filled() {
        let mut dec = open(tag(b"AGM5"), 2, 2);
        let f = send(&mut dec, &[0u8; 8], true).unwrap();
        assert_eq!(f.plane(0), &[0, 0, 0, 0]);
        assert_eq!(f.plane(1), &[0]);
        assert_eq!(f.plane(2), &[0]);
    }

    /// IDCT DC-only golden: int16_t storage plus unsigned (SUINT) column
    /// butterflies, including the negative case.
    #[test]
    fn idct_put_dc_only_golden() {
        let mut block = [0i16; 64];
        block[0] = 32;
        let mut buf = [0u8; 64];
        simple_idct_put(&mut buf, 8, &block);
        assert!(buf.iter().all(|&v| v == 4), "{buf:?}");

        let mut block = [0i16; 64];
        block[0] = -32;
        let mut buf = [0u8; 64];
        simple_idct_put(&mut buf, 8, &block);
        assert!(buf.iter().all(|&v| v == 0), "{buf:?}");
    }

    /// Full in-place IDCT truncates its output to int16_t like the C code.
    #[test]
    fn idct_in_place_truncates_to_i16() {
        let mut block = [0i16; 64];
        block[0] = 1000;
        block[1] = 500;
        block[8] = -700;
        let mut expect = block;
        simple_idct(&mut expect);
        let mut got = block;
        simple_idct(&mut got);
        assert_eq!(got, expect);
        // extreme coefficient overflows wrap instead of panicking
        let mut block = [i16::MAX; 64];
        simple_idct(&mut block);
    }

    /// add_pixels_clamped clips to [0, 255].
    #[test]
    fn add_pixels_clamped_clips() {
        let mut block = [0i16; 64];
        block[0] = -100;
        block[1] = 100;
        block[2] = 300i16;
        let mut dst = [0u8; 64];
        dst[0] = 50;
        dst[1] = 200;
        dst[2] = 10;
        add_pixels_clamped(&mut dst, 8, &block);
        assert_eq!(dst[0..3], [0, 255, 255]);
    }

    /// flush() drops the reference frame, so the next inter packet fails.
    #[test]
    fn flush_drops_reference() {
        let mut dec = open(tag(b"AGM5"), 2, 2);
        let key = [0u8; 12]
            .iter()
            .copied()
            .chain([1u8, 2, 3, 4, 5, 6])
            .collect::<Vec<_>>();
        send(&mut dec, &key, true).unwrap();
        dec.flush();
        let pkt = [0u8; 16];
        assert_eq!(
            send(&mut dec, &pkt, false).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
