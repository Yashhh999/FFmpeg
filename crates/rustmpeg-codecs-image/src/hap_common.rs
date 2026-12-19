//! HAP container utilities - literal port of `libavcodec/hap.c`.
//!
//! HAP frames are a tree of length-prefixed sections. These helpers are
//! shared by the HAP decoder/encoder (and by HAQA): section-header parsing
//! plus the chunk-count bookkeeping that rejects frames whose tables
//! disagree on the number of chunks.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_util::AVERROR_INVALIDDATA;

/// `enum HapSectionType` (`hap.h`).
pub const HAP_ST_DECODE_INSTRUCTIONS: u8 = 0x01;
pub const HAP_ST_COMPRESSOR_TABLE: u8 = 0x02;
pub const HAP_ST_SIZE_TABLE: u8 = 0x03;
pub const HAP_ST_OFFSET_TABLE: u8 = 0x04;

/// `enum HapCompressor` (`hap.h`).
pub const HAP_COMP_NONE: u8 = 0xA0;
pub const HAP_COMP_SNAPPY: u8 = 0xB0;
pub const HAP_COMP_COMPLEX: u8 = 0xC0;

/// `enum HapTextureFormat` (`hap.h`).
pub const HAP_FMT_RGBDXT1: u8 = 0x0B;
pub const HAP_FMT_RGBADXT5: u8 = 0x0E;
pub const HAP_FMT_YCOCGDXT5: u8 = 0x0F;
pub const HAP_FMT_RGTC1: u8 = 0x01;

/// `HapChunk` (`hap.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HapChunk {
    pub compressor: u8,
    pub compressed_offset: u32,
    pub compressed_size: usize,
    pub uncompressed_offset: i32,
    pub uncompressed_size: usize,
}

/// The reallocated part of `HapContext` (`hap.h`): chunk count, chunk
/// descriptors and the per-chunk thread results.
#[derive(Clone, Debug, Default)]
pub struct HapContext {
    pub chunk_count: i32,
    pub chunks: Vec<HapChunk>,
    pub chunk_results: Vec<i32>,
}

impl HapContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `ff_hap_set_chunk_count()`: set the number of chunks in the frame.
///
/// Returns 0 on success or `AVERROR_INVALIDDATA` if `first_in_frame` is 0 and
/// the number of chunks has changed (every table in the Decode Instructions
/// Container must describe the same number of chunks). Allocation failure in
/// C resets `chunk_count` to 0; Rust allocation is infallible, but a negative
/// count is rejected exactly like the overflowing C allocation.
pub fn ff_hap_set_chunk_count(ctx: &mut HapContext, count: i32, first_in_frame: i32) -> i32 {
    if first_in_frame == 1 && ctx.chunk_count != count {
        if count < 0 {
            ctx.chunk_count = 0;
            ctx.chunks.clear();
            ctx.chunk_results.clear();
            return AVERROR_INVALIDDATA;
        }
        // av_reallocp_array(&ctx->chunks, count, sizeof(HapChunk))
        // av_reallocp_array(&ctx->chunk_results, count, sizeof(int))
        ctx.chunks.resize(count as usize, HapChunk::default());
        ctx.chunk_results.resize(count as usize, 0);
        ctx.chunk_count = count;
        0
    } else if ctx.chunk_count != count {
        AVERROR_INVALIDDATA
    } else {
        0
    }
}

/// `ff_hap_free_context()`: release the chunk tables (Rust drops the
/// buffers; the function exists so callers can mirror the C lifetime).
pub fn ff_hap_free_context(ctx: &mut HapContext) {
    ctx.chunks.clear();
    ctx.chunk_results.clear();
    ctx.chunk_count = 0;
}

/// `GetByteContext` in checked mode: reads past the end return zero bytes
/// without advancing beyond the buffer semantics of `bytestream2`.
#[derive(Clone, Debug)]
pub struct GetByteContext<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[must_use]
    pub fn bytes_left(&self) -> i64 {
        self.buf.len() as i64 - self.pos as i64
    }

    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.buf.len());
    }

    pub fn get_byte(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }

    pub fn get_le24(&mut self) -> u32 {
        let mut v = 0u32;
        for i in 0..3 {
            v |= u32::from(self.get_byte()) << (8 * i);
        }
        v
    }

    pub fn get_le32(&mut self) -> u32 {
        let mut v = 0u32;
        for i in 0..4 {
            v |= u32::from(self.get_byte()) << (8 * i);
        }
        v
    }
}

/// `ff_hap_parse_section_header()`: parse a HAP section header.
///
/// The first three bytes are the section size (little-endian 24-bit) or zero
/// if the size is stored in the next long word; the fourth byte is the
/// section type. Returns 0 on success and fills `section_size` /
/// `section_type`, `AVERROR_INVALIDDATA` on truncated or inconsistent input.
pub fn ff_hap_parse_section_header(
    gbc: &mut GetByteContext<'_>,
    section_size: &mut i32,
    section_type: &mut u8,
) -> i32 {
    if gbc.bytes_left() < 4 {
        return AVERROR_INVALIDDATA;
    }

    *section_size = gbc.get_le24() as i32;
    *section_type = gbc.get_byte();

    if *section_size == 0 {
        if gbc.bytes_left() < 4 {
            return AVERROR_INVALIDDATA;
        }
        *section_size = gbc.get_le32() as i32;
    }

    if i64::from(*section_size) > gbc.bytes_left() || *section_size < 0 {
        AVERROR_INVALIDDATA
    } else {
        0
    }
}
