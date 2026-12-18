//! HAP encoder - literal port of `libavcodec/hapenc.c` (Hap1/Hap5/HapY
//! texture formats, none/snappy second-stage compressors and the chunked
//! "complex" frame header from `hap.c`), including a port of the Snappy
//! compressor (`snappy.cc`, `CompressFragment`) used for the snappy mode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HAP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `HAP_FMT_RGBDXT1`.
pub const HAP_FMT_RGBDXT1: i32 = 0x0B;
/// `HAP_FMT_RGBADXT5`.
pub const HAP_FMT_RGBADXT5: i32 = 0x0E;
/// `HAP_FMT_YCOCGDXT5`.
pub const HAP_FMT_YCOCGDXT5: i32 = 0x0F;

/// `HAP_COMP_NONE`.
pub const HAP_COMP_NONE: i32 = 0xA0;
/// `HAP_COMP_SNAPPY`.
pub const HAP_COMP_SNAPPY: i32 = 0xB0;
const HAP_COMP_COMPLEX: i32 = 0xC0;

const HAP_ST_DECODE_INSTRUCTIONS: u8 = 0x01;
const HAP_ST_COMPRESSOR_TABLE: u8 = 0x02;
const HAP_ST_SIZE_TABLE: u8 = 0x03;

const HAP_MAX_CHUNKS: i32 = 64;

const TEXTURE_BLOCK_W: usize = 4;
const TEXTURE_BLOCK_H: usize = 4;

// ---------------------------------------------------------------- snappy

const SNAPPY_BLOCK_SIZE: usize = 65536;
const SNAPPY_MAX_HASH_TABLE_BITS: u32 = 15;
const SNAPPY_MAX_HASH_TABLE_SIZE: usize = 1 << SNAPPY_MAX_HASH_TABLE_BITS;
const SNAPPY_MIN_HASH_TABLE_SIZE: usize = 1 << 8;

fn load32(buf: &[u8], pos: usize) -> u32 {
    if pos + 4 <= buf.len() {
        u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap())
    } else {
        0
    }
}

fn load64(buf: &[u8], pos: usize) -> u64 {
    let mut v = 0u64;
    for i in (0..8).rev() {
        v = (v << 8) | u64::from(buf.get(pos + i).copied().unwrap_or(0));
    }
    v
}

/// `snappy::MaxCompressedLength()`.
fn snappy_max_compressed_length(source_bytes: usize) -> usize {
    32 + source_bytes + source_bytes / 6
}

/// `CalculateTableSize()`.
fn snappy_table_size(input_size: usize) -> usize {
    if input_size > SNAPPY_MAX_HASH_TABLE_SIZE {
        SNAPPY_MAX_HASH_TABLE_SIZE
    } else if input_size < SNAPPY_MIN_HASH_TABLE_SIZE {
        SNAPPY_MIN_HASH_TABLE_SIZE
    } else {
        2usize << (usize::BITS - 1 - (input_size - 1).leading_zeros()) as usize
    }
}

/// `TableEntry()` with the portable magic-multiply hash.
fn snappy_table_index(bytes: u32, mask: u32) -> usize {
    const K_MAGIC: u32 = 0x1e35_a7bd;
    let hash = K_MAGIC.wrapping_mul(bytes) >> (31 - SNAPPY_MAX_HASH_TABLE_BITS);
    // The C code offsets a uint16_t pointer by `hash & mask` *bytes*.
    ((hash & mask) >> 1) as usize
}

/// `EmitLiteral()` (the fast path only copies extra bytes, never more output).
fn snappy_emit_literal(out: &mut Vec<u8>, literal: &[u8]) {
    debug_assert!(!literal.is_empty());
    let n = literal.len() - 1;
    if n < 60 {
        out.push((n << 2) as u8);
    } else {
        let count = ((usize::BITS - 1 - n.leading_zeros()) / 8 + 1) as usize;
        out.push(((59 + count) << 2) as u8);
        out.extend_from_slice(&(n as u32).to_le_bytes()[..count]);
    }
    out.extend_from_slice(literal);
}

/// `EmitCopyAtMost64()`.
fn snappy_emit_copy_at_most64(
    out: &mut Vec<u8>,
    offset: usize,
    len: usize,
    len_less_than_12: bool,
) {
    debug_assert!((4..=64).contains(&len));
    debug_assert!(offset < 65536);
    if len_less_than_12 {
        let u = ((len as u32) << 2).wrapping_add((offset as u32) << 8);
        let copy1 = 1u32
            .wrapping_sub(4 << 2)
            .wrapping_add(((offset >> 3) & 0xe0) as u32);
        let copy2 = 2u32.wrapping_sub(1 << 2);
        let u = u.wrapping_add(if offset < 2048 { copy1 } else { copy2 });
        let bytes = u.to_le_bytes();
        if offset < 2048 {
            out.extend_from_slice(&bytes[..2]);
        } else {
            out.extend_from_slice(&bytes[..3]);
        }
    } else {
        let u = 2u32
            .wrapping_add(((len as u32) - 1) << 2)
            .wrapping_add((offset as u32) << 8);
        out.extend_from_slice(&u.to_le_bytes()[..3]);
    }
}

/// `EmitCopy()`.
fn snappy_emit_copy(out: &mut Vec<u8>, offset: usize, len: usize) {
    if len < 12 {
        snappy_emit_copy_at_most64(out, offset, len, true);
    } else {
        let mut len = len;
        while len >= 68 {
            snappy_emit_copy_at_most64(out, offset, 64, false);
            len -= 64;
        }
        if len > 64 {
            snappy_emit_copy_at_most64(out, offset, 60, false);
            len -= 60;
        }
        if len < 12 {
            snappy_emit_copy_at_most64(out, offset, len, true);
        } else {
            snappy_emit_copy_at_most64(out, offset, len, false);
        }
    }
}

/// Length of the common prefix of `buf[s1..]` and `buf[s2..s2_limit]`.
fn snappy_find_match_length(buf: &[u8], s1: usize, s2: usize, s2_limit: usize) -> usize {
    let mut matched = 0usize;
    while s2 + matched < s2_limit && buf.get(s1 + matched) == buf.get(s2 + matched) {
        matched += 1;
    }
    matched
}

/// `CompressFragment()`: flat array compression without the length prefix.
fn snappy_compress_fragment(input: &[u8], out: &mut Vec<u8>) {
    let input_size = input.len();
    let table_size = snappy_table_size(input_size);
    let mut table = vec![0u16; table_size];
    let mask = (2 * (table_size - 1)) as u32;

    let mut ip = 0usize;
    let ip_end = input_size;

    const K_INPUT_MARGIN_BYTES: usize = 15;
    if input_size >= K_INPUT_MARGIN_BYTES {
        let ip_limit = input_size - K_INPUT_MARGIN_BYTES;

        'outer: loop {
            let next_emit = ip;
            ip += 1;
            let mut data = load64(input, ip);
            let mut skip: u32 = 32;
            let mut candidate = 0usize;

            // Step 1: look for a 4-byte match, first with the unrolled
            // 16-byte scan, then with the skipping heuristic.
            let mut have_match = false;
            if ip_limit >= ip + 16 {
                let delta = ip;
                'scan: for j in 0..4 {
                    for k in 0..4 {
                        let i = 4 * j + k;
                        let dword = data as u32;
                        let te = snappy_table_index(dword, mask);
                        candidate = table[te] as usize;
                        table[te] = (delta + i) as u16;
                        if load32(input, candidate) == dword {
                            ip += i;
                            have_match = true;
                            break 'scan;
                        }
                        data >>= 8;
                    }
                    data = load64(input, ip + 4 * j + 4);
                }
                if !have_match {
                    ip += 16;
                    skip += 16;
                }
            }
            if !have_match {
                loop {
                    let te = snappy_table_index(data as u32, mask);
                    let bytes_between_hash_lookups = skip >> 5;
                    skip += bytes_between_hash_lookups;
                    let next_ip = ip + bytes_between_hash_lookups as usize;
                    if next_ip > ip_limit {
                        ip = next_emit;
                        break 'outer;
                    }
                    candidate = table[te] as usize;
                    table[te] = ip as u16;
                    if data as u32 == load32(input, candidate) {
                        break;
                    }
                    data = u64::from(load32(input, next_ip));
                    ip = next_ip;
                }
            }

            // Step 2: emit the pending literal bytes.
            snappy_emit_literal(out, &input[next_emit..ip]);

            // Step 3: emit copies while the bytes right after keep matching.
            loop {
                let base = ip;
                let matched = 4 + snappy_find_match_length(input, candidate + 4, ip + 4, ip_end);
                ip += matched;
                let offset = base - candidate;
                snappy_emit_copy(out, offset, matched);
                if ip >= ip_limit {
                    break 'outer;
                }
                data = load64(input, ip);
                let te = snappy_table_index(load32(input, ip - 1), mask);
                table[te] = (ip - 1) as u16;
                let te = snappy_table_index(data as u32, mask);
                candidate = table[te] as usize;
                table[te] = ip as u16;
                if data as u32 != load32(input, candidate) {
                    break;
                }
            }
        }
    }

    // emit_remainder
    if ip < ip_end {
        snappy_emit_literal(out, &input[ip..ip_end]);
    }
}

/// `snappy::Compress()`: varint length prefix followed by 64 KiB fragments.
fn snappy_compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(snappy_max_compressed_length(input.len()));
    let mut len = input.len();
    while len >= 0x80 {
        out.push((len as u8) | 0x80);
        len >>= 7;
    }
    out.push(len as u8);
    for fragment in input.chunks(SNAPPY_BLOCK_SIZE) {
        snappy_compress_fragment(fragment, &mut out);
    }
    out
}

// ------------------------------------------------------------------- hap

fn hap_write_section_header(
    out: &mut Vec<u8>,
    header_length: usize,
    section_length: usize,
    section_type: u8,
) {
    let long = header_length == 8;
    let l = if long { 0 } else { section_length };
    out.push(l as u8);
    out.push((l >> 8) as u8);
    out.push((l >> 16) as u8);
    out.push(section_type);
    if long {
        out.extend_from_slice(&(section_length as u32).to_le_bytes());
    }
}

/// HAP encoder.
pub struct HapEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,

    width: i32,
    height: i32,
    tex_fmt: i32,
    compressor: i32,
    chunk_count_opt: i32,

    chunk_count: i32,
    tex_size: usize,
    max_snappy: usize,
}

impl Default for HapEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            tex_fmt: HAP_FMT_RGBDXT1,
            compressor: HAP_COMP_SNAPPY,
            chunk_count_opt: 1,
            chunk_count: 0,
            tex_size: 0,
            max_snappy: 0,
        }
    }
}

impl HapEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `format` option (`hap`, `hap_alpha`, `hap_q`).
    pub fn set_format(&mut self, fmt: i32) -> Result<(), i32> {
        if !(HAP_FMT_RGBDXT1..=HAP_FMT_YCOCGDXT5).contains(&fmt) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.tex_fmt = fmt;
        Ok(())
    }

    /// `chunks` option.
    pub fn set_chunk_count(&mut self, n: i32) {
        self.chunk_count_opt = n;
    }

    /// `compressor` option (`none` / `snappy`).
    pub fn set_compressor(&mut self, c: i32) -> Result<(), i32> {
        if c != HAP_COMP_NONE && c != HAP_COMP_SNAPPY {
            return Err(AVERROR_INVALIDDATA);
        }
        self.compressor = c;
        Ok(())
    }

    fn tex_ratio(&self) -> usize {
        match self.tex_fmt {
            HAP_FMT_RGBDXT1 => 8,
            _ => 16,
        }
    }

    fn header_length(&self) -> usize {
        if self.chunk_count > 1 {
            8 + 4 + (5 * self.chunk_count as usize + 8)
        } else {
            8
        }
    }

    fn compress_texture(&self, frame: &AVFrame, out: &mut [u8]) {
        let stride = frame.linesize[0] as isize;
        let plane = frame.plane(0);
        let w_block = self.width as usize / TEXTURE_BLOCK_W;
        let h_block = self.height as usize / TEXTURE_BLOCK_H;
        let tex_ratio = self.tex_ratio();
        for y in 0..h_block {
            for x in 0..w_block {
                let base =
                    (y * TEXTURE_BLOCK_H) as isize * stride + (x * TEXTURE_BLOCK_W) as isize * 4;
                let block = crate::texturedspenc::Block::new(plane, base, stride);
                let off = (y * w_block + x) * tex_ratio;
                match self.tex_fmt {
                    HAP_FMT_RGBDXT1 => {
                        crate::texturedspenc::dxt1_block(&mut out[off..off + 8], &block)
                    }
                    HAP_FMT_RGBADXT5 => {
                        crate::texturedspenc::dxt5_block(&mut out[off..off + 16], &block)
                    }
                    _ => crate::texturedspenc::dxt5ys_block(&mut out[off..off + 16], &block),
                }
            }
        }
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        if frame.width != self.width || frame.height != self.height {
            return Err(AVERROR_INVALIDDATA);
        }
        if frame.format != AV_PIX_FMT_RGBA {
            return Err(AVERROR_INVALIDDATA);
        }
        let tex_size = self.tex_size;
        let mut tex = vec![0u8; tex_size];
        self.compress_texture(frame, &mut tex);

        let mut data = Vec::new();
        let mut sizes: Vec<usize> = Vec::new();
        let mut compressors: Vec<i32> = Vec::new();
        if self.compressor == HAP_COMP_NONE || self.chunk_count == 1 {
            // Single chunk: try snappy for the compressed mode, raw otherwise.
            let comp = if self.compressor == HAP_COMP_SNAPPY {
                let c = snappy_compress(&tex);
                if c.len() >= tex.len() {
                    (tex.clone(), HAP_COMP_NONE)
                } else {
                    (c, HAP_COMP_SNAPPY)
                }
            } else {
                (tex.clone(), HAP_COMP_NONE)
            };
            sizes.push(comp.0.len());
            compressors.push(comp.1);
            data.extend_from_slice(&comp.0);
        } else {
            let chunk_size = tex_size / self.chunk_count as usize;
            for i in 0..self.chunk_count as usize {
                let src = &tex[i * chunk_size..(i + 1) * chunk_size];
                let c = snappy_compress(src);
                if c.len() >= src.len() {
                    data.extend_from_slice(src);
                    sizes.push(src.len());
                    compressors.push(HAP_COMP_NONE);
                } else {
                    data.extend_from_slice(&c);
                    sizes.push(c.len());
                    compressors.push(HAP_COMP_SNAPPY);
                }
            }
        }

        let header_length = self.header_length();
        let frame_length = header_length + data.len();
        let mut pkt = Vec::with_capacity(frame_length);
        if self.chunk_count == 1 {
            hap_write_section_header(
                &mut pkt,
                8,
                frame_length - 8,
                (compressors[0] | self.tex_fmt) as u8,
            );
        } else {
            hap_write_section_header(
                &mut pkt,
                8,
                frame_length - 8,
                (HAP_COMP_COMPLEX | self.tex_fmt) as u8,
            );
            hap_write_section_header(
                &mut pkt,
                4,
                5 * self.chunk_count as usize + 8,
                HAP_ST_DECODE_INSTRUCTIONS,
            );
            hap_write_section_header(
                &mut pkt,
                4,
                self.chunk_count as usize,
                HAP_ST_COMPRESSOR_TABLE,
            );
            for &c in &compressors {
                pkt.push((c >> 4) as u8);
            }
            hap_write_section_header(
                &mut pkt,
                4,
                self.chunk_count as usize * 4,
                HAP_ST_SIZE_TABLE,
            );
            for &s in &sizes {
                pkt.extend_from_slice(&(s as u32).to_le_bytes());
            }
        }
        pkt.extend_from_slice(&data);
        Ok(AVPacket::new(&pkt))
    }
}

impl Encoder for HapEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let w = par.width;
        let h = par.height;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w % 4 != 0 || h % 4 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = w;
        self.height = h;

        let tex_ratio = self.tex_ratio();
        self.tex_size = (w as usize / TEXTURE_BLOCK_W)
            .checked_mul(h as usize / TEXTURE_BLOCK_H)
            .and_then(|v| v.checked_mul(tex_ratio))
            .ok_or(AVERROR_INVALIDDATA)?;

        let mut corrected = self.chunk_count_opt.clamp(1, HAP_MAX_CHUNKS);
        if self.compressor == HAP_COMP_NONE {
            corrected = 1;
            self.max_snappy = self.tex_size;
        } else {
            while (self.tex_size / tex_ratio) % corrected as usize != 0 {
                corrected -= 1;
            }
            self.max_snappy = snappy_max_compressed_length(self.tex_size / corrected as usize);
        }
        self.chunk_count = corrected;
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
                let pkt = self.encode_frame(f)?;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_HAP
    }

    fn name(&self) -> &'static str {
        "hap"
    }
}
