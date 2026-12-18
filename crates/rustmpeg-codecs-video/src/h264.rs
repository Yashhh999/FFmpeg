//! H.264 / AVC decoder.
//!
//! Port of FFmpeg release/9.1 `libavcodec/h264dec.c`, `h264_slice.c`,
//! `h264_cavlc.c`, `h264_mb.c`, `h264_loopfilter.c`, `h264_ps.c`,
//! `h264_refs.c`, `h264data.c`, `h264dsp.c`, `h264idct.c`, `h264pred.c`,
//! `h264chroma.c`, `h264_parse.c`, `h2645_parse.c` and the
//! `h264_qpel`/`h264_chroma`/`h264_pred`/`h264_idct`/`h264_dsp` C templates.
//!
//! # Feature matrix
//!
//! Oracle-verified pixel-exact (`-cpuflags 0` FFmpeg 9.1 as the oracle):
//! - CAVLC and CABAC entropy coding; Annex B and AVCC (`avcC`) extradata;
//!   arbitrary packetization (NAL units may span packets).
//! - I slices with I16x16/I4x4 intra (all prediction modes, DC edge
//!   adaptation), full IDCT, luma DC/chroma DC dequantisation, chroma
//!   prediction, 4:2:0 8-bit, frame pictures, cropping, deblocking.
//! - P slices: 16x16/16x8/8x16/8x8 and sub-8x8 partitions, reference list
//!   construction/reordering, multi-reference, P_SKIP with MV prediction,
//!   qpel luma (6-tap) and bilinear chroma motion compensation, edge
//!   emulation, weighted prediction.
//! - B slices: B_16x16/16x8/8x16/8x8 and sub-8x8 partitions, L0/L1/bi-pred
//!   motion compensation, direct mode (spatial and temporal), reference
//!   lists L0/L1, B_SKIP, weighted bi-prediction (explicit and implicit).
//! - SPS/PPS: scaling lists, VUI, POC types 0/1/2, MMCO and sliding-window
//!   reference marking, DPB output reordering.
//! - Multiple slices per picture (row-based and mid-row `slice-max-size`
//!   boundaries): per-slice CABAC/QP restart, cross-slice neighbour masking
//!   and deblocking.
//! - High profile 8x8 transform for intra (I8x8) and inter macroblocks
//!   (CAVLC and CABAC residual decoding).
//! - Bit depths 8..14 through a 16-bit internal sample pipeline (the C
//!   bit_depth template): 8-bit and High 10 (10-bit) 4:2:0 are oracle-exact.
//!   The SPS bit depth drives IDCT, intra prediction, MC, weighted
//!   prediction and deblocking.
//!
//! Not implemented (rejected or ignored, never a panic):
//! - Field pictures (PAFF), MBAFF, FMO/ASO, data partitioning, separate
//!   colour planes.
//! - Chroma formats other than 4:2:0 (monochrome, 4:2:2, 4:4:4) are
//!   rejected with AVERROR_PATCHWELCOME.
//! - Bit depth 11 and 13 are rejected like upstream; 9/12/14 share the
//!   generic path but have no oracle fixture.
//! - `error_resilience.c` is not ported: a frame with a damaged slice is
//!   output with the macroblocks decoded so far.
//! - SEI messages are skipped; film grain/stereo3d/CC side data is not
//!   exported.

#[path = "h264_tables.rs"]
mod tables;

#[path = "h264_cabac.rs"]
mod cabac;

use tables::*;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

type H264Result<T> = Result<T, i32>;

// ===========================================================================
// Bit reader (libavcodec/get_bits.h, UNCHECKED_BITSTREAM_READER semantics)
// ===========================================================================

/// MSB-first bit reader. Reads past the end return zero bits (the C decoder
/// relies on zero padding beyond the RBSP); `bits_left()` may go negative
/// exactly like `get_bits_left()` upstream.
#[derive(Clone)]
struct BitReader {
    buf: Vec<u8>,
    index: usize,
    size_in_bits: usize,
}

impl BitReader {
    fn new(data: &[u8], size_in_bits: usize) -> Self {
        Self { buf: data.to_vec(), index: 0, size_in_bits }
    }

    fn new_bytes(data: &[u8]) -> Self {
        Self::new(data, data.len() * 8)
    }

    #[inline]
    fn bits_left(&self) -> isize {
        self.size_in_bits as isize - self.index as isize
    }

    #[inline]
    fn bits_count(&self) -> usize {
        self.index
    }

    #[inline]
    fn get_bits1(&mut self) -> u32 {
        let byte = self.index >> 3;
        let shift = 7 - (self.index & 7);
        let v = if byte < self.buf.len() { (self.buf[byte] >> shift) & 1 } else { 0 };
        self.index += 1;
        v as u32
    }

    #[inline]
    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v: u32 = 0;
        for _ in 0..n {
            v = (v << 1) | self.get_bits1();
        }
        v
    }

    #[inline]
    fn show_bits(&self, n: u32) -> u32 {
        let mut c = self.clone();
        c.get_bits(n)
    }

    #[inline]
    fn skip_bits(&mut self, n: u32) {
        self.index = self.index.saturating_add(n as usize);
    }

    #[inline]
    fn skip_bits1(&mut self) {
        self.skip_bits(1);
    }

    /// `align_get_bits`: skip to the next byte boundary.
    #[inline]
    fn align(&mut self) {
        let n = (8 - (self.index & 7)) & 7;
        self.skip_bits(n as u32);
    }

    /// `get_ue_golomb_long`: unbounded unsigned Exp-Golomb. A code longer
    /// than 32 bits returns `u32::MAX` (the C expression `get_bits_long(32)-1`
    /// after skipping 31 zero bits).
    fn ue_long(&mut self) -> u32 {
        let mut lz = 0u32;
        while lz < 32 && self.get_bits1() == 0 {
            lz += 1;
        }
        if lz >= 32 {
            return u32::MAX;
        }
        (1u32 << lz) - 1 + self.get_bits(lz)
    }

    /// `get_ue_golomb`: like `ue_long` but treats over-long codes as errors
    /// (returns `None`; C returns AVERROR_INVALIDDATA).
    fn ue(&mut self) -> Option<u32> {
        let mut lz = 0u32;
        while lz < 32 && self.get_bits1() == 0 {
            lz += 1;
        }
        if lz >= 32 {
            return None;
        }
        Some((1u32 << lz) - 1 + self.get_bits(lz))
    }

    /// `get_ue_golomb` without the range check (value used as `u32`).
    fn ue_u32(&mut self) -> u32 {
        self.ue().unwrap_or(u32::MAX)
    }

    /// `get_ue_golomb_31`: 9-bit lookahead; values needing more than 9 bits
    /// return the out-of-range marker 32.
    fn ue31(&mut self) -> u32 {
        let p = self.show_bits(9);
        let lz = (p << (32 - 9)).leading_zeros().min(9);
        if lz >= 5 {
            // Incomplete code in the 9-bit window: C skips the full code
            // length (19 bits when the window is all zero) and returns the
            // out-of-range marker.
            self.skip_bits(if lz >= 9 { 19 } else { 2 * lz + 1 });
            return 32;
        }
        self.skip_bits(lz + 1);
        (1u32 << lz) - 1 + self.get_bits(lz)
    }

    /// `get_se_golomb`.
    fn se(&mut self) -> i32 {
        let k = self.ue_long();
        if k & 1 != 0 {
            (k.wrapping_add(1) / 2) as i32
        } else {
            -((k / 2) as i32)
        }
    }

    fn se_long(&mut self) -> i32 {
        self.se()
    }

    /// Copy `dst.len()` bytes starting at the current bit position (which
    /// must be byte aligned, as after `align_get_bits`).
    fn read_bytes(&mut self, dst: &mut [u8]) {
        let byte = self.index >> 3;
        for (i, d) in dst.iter_mut().enumerate() {
            *d = self.buf.get(byte + i).copied().unwrap_or(0);
        }
        self.index += dst.len() * 8;
    }
}

/// `av_log2` (libavutil/intmath.h): floor(log2(v)), 0 for v == 0.
#[inline]
fn av_log2(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

/// Copy raw PCM samples (bit_depth-bit fields, MSB first) into the three
/// planes of `pic` at macroblock (mx, my): 16x16 luma then the two chroma
/// planes, exactly like h264_mb_template.c.
fn pcm_samples_to_planes(
    pic: &mut Picture,
    raw: &[u8],
    total_bits: usize,
    bd: u32,
    hsub: usize,
    vsub: usize,
    mx: usize,
    my: usize,
) {
    let cw = 16 >> hsub;
    let ch = 16 >> vsub;
    if bd == 8 {
        for y in 0..16 {
            for x in 0..16 {
                pic.planes[0].set((mx + x) as isize, (my + y) as isize, raw[y * 16 + x] as Sample);
            }
        }
        let mut base = 256;
        for p in 1..3 {
            for y in 0..ch {
                for x in 0..cw {
                    pic.planes[p].set(
                        ((mx >> hsub) + x) as isize,
                        ((my >> vsub) + y) as isize,
                        raw[base + y * cw + x] as Sample,
                    );
                }
            }
            base += cw * ch;
        }
    } else {
        let mut pcm = BitReader::new(raw, total_bits);
        for y in 0..16 {
            for x in 0..16 {
                pic.planes[0].set(
                    (mx + x) as isize,
                    (my + y) as isize,
                    pcm.get_bits(bd) as Sample,
                );
            }
        }
        for p in 1..3 {
            for y in 0..ch {
                for x in 0..cw {
                    let v = pcm.get_bits(bd) as Sample;
                    pic.planes[p].set(
                        ((mx >> hsub) + x) as isize,
                        ((my >> vsub) + y) as isize,
                        v,
                    );
                }
            }
        }
    }
}

/// Map (bit depth, chroma format) to the matching AV_PIX_FMT_* value. The
/// numeric ids beyond the ones named in rustmpeg-util come from the upstream
/// AVPixelFormat enum.
fn pixel_format(bd: u32, chroma_format_idc: i32) -> i32 {
    match chroma_format_idc {
        2 => match bd {
            8 => AV_PIX_FMT_YUV422P,
            9 => 70,
            10 => AV_PIX_FMT_YUV422P10LE,
            12 => 127,
            _ => 129,
        },
        3 => match bd {
            8 => AV_PIX_FMT_YUV444P,
            9 => 66,
            10 => AV_PIX_FMT_YUV444P10LE,
            12 => 131,
            _ => 133,
        },
        _ => match bd {
            8 => AV_PIX_FMT_YUV420P,
            9 => 60,
            10 => AV_PIX_FMT_YUV420P10LE,
            12 => 123,
            _ => 125,
        },
    }
}

// ===========================================================================
// VLC decoding (libavcodec/vlc.c get_vlc2 semantics)
// ===========================================================================

#[derive(Clone, Copy)]
struct VlcEntry {
    code: u32,
    len: u8,
    sym: i16,
}

/// A canonical VLC table built from per-symbol `(len, code)` pairs.
/// Decoding reads one bit at a time and binary-searches the entries of the
/// current length; equivalent to `get_vlc2` for our tables (all codes are
/// prefix codes and the symbol values are the C table indices).
struct VlcTable {
    entries: Vec<VlcEntry>,
    /// `by_len[l]` = range of entries with length `l`.
    by_len: [(u32, u32); 33],
    max_len: u8,
}

impl VlcTable {
    fn new(len: &[u8], bits: &[u32]) -> Self {
        let mut entries: Vec<VlcEntry> = Vec::new();
        for (sym, (&l, &c)) in len.iter().zip(bits.iter()).enumerate() {
            if l > 0 {
                entries.push(VlcEntry { code: c, len: l, sym: sym as i16 });
            }
        }
        entries.sort_by_key(|e| (e.len, e.code));
        let mut by_len = [(0u32, 0u32); 33];
        let mut i = 0usize;
        for l in 0..33usize {
            let start = i;
            while i < entries.len() && entries[i].len as usize == l {
                i += 1;
            }
            by_len[l] = (start as u32, i as u32);
        }
        let max_len = entries.iter().map(|e| e.len).max().unwrap_or(0);
        Self { entries, by_len, max_len }
    }

    /// `get_vlc2`; returns -1 when no code matches within `max_len` bits.
    fn get(&self, gb: &mut BitReader) -> i32 {
        let mut code = 0u32;
        for l in 1..=self.max_len as usize {
            code = (code << 1) | gb.get_bits1();
            let (a, b) = self.by_len[l];
            if a == b {
                continue;
            }
            let range = &self.entries[a as usize..b as usize];
            if let Ok(pos) = range.binary_search_by_key(&code, |e| e.code) {
                return range[pos].sym as i32;
            }
        }
        -1
    }
}

// ===========================================================================
// NAL unit splitting (libavcodec/h2645_parse.c)
// ===========================================================================

const H264_NAL_SLICE: u8 = 1;
const H264_NAL_DPA: u8 = 2;
const H264_NAL_IDR_SLICE: u8 = 5;
const H264_NAL_SEI: u8 = 6;
const H264_NAL_SPS: u8 = 7;
const H264_NAL_PPS: u8 = 8;
const H264_NAL_AUD: u8 = 9;
const H264_NAL_END_SEQUENCE: u8 = 10;
const H264_NAL_END_STREAM: u8 = 11;
const H264_NAL_FILLER_DATA: u8 = 12;
const H264_NAL_SPS_EXT: u8 = 13;

/// One parsed NAL unit: unescaped RBSP payload plus header fields.
struct Nal {
    data: Vec<u8>,
    ref_idc: u8,
    typ: u8,
    size_bits: usize,
}

/// `ff_h2645_extract_rbsp`: remove emulation prevention bytes, stopping at a
/// following start code (Annex B) or at `length` (length-prefixed input).
fn extract_rbsp(src: &[u8], length: usize) -> (Vec<u8>, usize) {
    let length = length.min(src.len());
    let mut dst = Vec::with_capacity(length);
    // Fast path: no escaped zero. Mirrors the STARTCODE_TEST scan.
    let mut i = 0usize;
    while i + 2 < length {
        if src[i] == 0 && src[i + 1] == 0 && (src[i + 2] == 3 || src[i + 2] == 1) {
            break;
        }
        i += 1;
    }
    if i + 2 >= length {
        // No escaped zero and no start code: whole buffer.
        return (src[..length].to_vec(), length);
    }
    dst.extend_from_slice(&src[..i]);
    let mut si = i;
    while si + 2 < length {
        if src[si + 2] > 3 {
            dst.push(src[si]);
            dst.push(src[si + 1]);
            si += 2;
        } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
            if src[si + 2] == 3 {
                dst.push(0);
                dst.push(0);
                si += 3;
                continue;
            } else {
                // Next start code: stop here.
                return (dst, si);
            }
        }
        dst.push(src[si]);
        si += 1;
    }
    while si < length {
        dst.push(src[si]);
        si += 1;
    }
    (dst, si)
}

/// `get_bit_length`: strip trailing zero bytes and the RBSP stop bit.
fn get_bit_length(data: &[u8], min_size: usize, skip_trailing_zeros: bool) -> usize {
    let mut size = data.len();
    if skip_trailing_zeros {
        while size > 0 && data[size - 1] == 0 {
            size -= 1;
        }
    }
    if size == 0 {
        return 0;
    }
    if size <= min_size {
        if data.len() < min_size {
            return 0;
        }
        size = min_size;
        return size * 8;
    }
    let v = data[size - 1];
    let trailing_padding = if v != 0 { v.trailing_zeros() as usize + 1 } else { 0 };
    size * 8 - trailing_padding
}

/// `ff_h2645_packet_split` for H.264, reduced to what the decoder needs.
fn split_nals(buf: &[u8], nal_length_size: usize, is_avc: bool) -> H264Result<Vec<Nal>> {
    let mut nals = Vec::new();
    if is_avc {
        let mut pos = 0usize;
        while pos + nal_length_size <= buf.len() {
            let mut len = 0usize;
            for i in 0..nal_length_size {
                len = (len << 8) | buf[pos + i] as usize;
            }
            pos += nal_length_size;
            if len > buf.len() - pos {
                break;
            }
            let (rbsp, _consumed) = extract_rbsp(&buf[pos..pos + len], len);
            pos += len;
            push_nal(&mut nals, rbsp, true)?;
        }
    } else {
        let mut pos = 0usize;
        // Find the first start code.
        while pos + 3 <= buf.len() {
            if buf[pos] == 0 && buf[pos + 1] == 0 && buf[pos + 2] == 1 {
                break;
            }
            pos += 1;
        }
        while pos + 3 <= buf.len() {
            let start = pos + 3;
            // Find the next start code.
            let mut next = start;
            while next + 3 <= buf.len() {
                if buf[next] == 0 && buf[next + 1] == 0 && buf[next + 2] == 1 {
                    break;
                }
                next += 1;
            }
            let end = if next + 3 <= buf.len() { next } else { buf.len() };
            if start < end {
                let (rbsp, _consumed) = extract_rbsp(&buf[start..end], end - start);
                push_nal(&mut nals, rbsp, false)?;
            }
            pos = next;
            if pos + 3 > buf.len() {
                break;
            }
        }
    }
    Ok(nals)
}

fn push_nal(nals: &mut Vec<Nal>, rbsp: Vec<u8>, short_padding: bool) -> H264Result<()> {
    if rbsp.is_empty() {
        return Ok(());
    }
    let size_bits = get_bit_length(&rbsp, 1, !short_padding || true);
    if rbsp.is_empty() || size_bits == 0 {
        return Ok(());
    }
    // Parse the NAL header (h264_parse_nal_header).
    let mut gb = BitReader::new(&rbsp, size_bits);
    if gb.get_bits1() != 0 {
        return Ok(()); // forbidden bit set: skip NALU
    }
    let ref_idc = gb.get_bits(2) as u8;
    let typ = gb.get_bits(5) as u8;
    nals.push(Nal { data: rbsp, ref_idc, typ, size_bits });
    Ok(())
}

// ===========================================================================
// Parameter sets (libavcodec/h264_ps.c)
// ===========================================================================

const MAX_SPS_COUNT: usize = 32;
const MAX_PPS_COUNT: usize = 256;
const MAX_LOG2_MAX_FRAME_NUM: i32 = 16;
const MIN_LOG2_MAX_FRAME_NUM: i32 = 4;

/// `H2645VUI` subset used by this decoder.
#[derive(Clone, Default)]
struct Vui {
    sar_num: i32,
    sar_den: i32,
    bitstream_restriction_flag: bool,
    num_reorder_frames: i32,
    max_dec_frame_buffering: i32,
}

#[derive(Clone)]
struct Sps {
    sps_id: u32,
    profile_idc: u8,
    constraint_set_flags: u8,
    level_idc: u8,
    chroma_format_idc: i32,
    bit_depth_luma: i32,
    bit_depth_chroma: i32,
    transform_bypass: bool,
    scaling_matrix4: [[u8; 16]; 6],
    scaling_matrix8: [[u8; 64]; 6],
    scaling_matrix_present: bool,
    scaling_matrix_present_mask: u16,
    log2_max_frame_num: i32,
    poc_type: i32,
    log2_max_poc_lsb: i32,
    delta_pic_order_always_zero_flag: bool,
    offset_for_non_ref_pic: i32,
    offset_for_top_to_bottom_field: i32,
    poc_cycle_length: i32,
    offset_for_ref_frame: [i32; 256],
    ref_frame_count: i32,
    gaps_in_frame_num_allowed_flag: bool,
    mb_width: i32,
    mb_height: i32,
    frame_mbs_only_flag: bool,
    mb_aff: bool,
    direct_8x8_inference_flag: bool,
    crop: bool,
    crop_left: i32,
    crop_right: i32,
    crop_top: i32,
    crop_bottom: i32,
    vui_parameters_present_flag: bool,
    vui: Vui,
    /// `time_offset_length` default from h264_ps.c.
    time_offset_length: i32,
}

impl Default for Sps {
    fn default() -> Self {
        Self {
            sps_id: 0,
            profile_idc: 0,
            constraint_set_flags: 0,
            level_idc: 0,
            chroma_format_idc: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            transform_bypass: false,
            scaling_matrix4: [[16; 16]; 6],
            scaling_matrix8: [[16; 64]; 6],
            scaling_matrix_present: false,
            scaling_matrix_present_mask: 0,
            log2_max_frame_num: 4,
            poc_type: 0,
            log2_max_poc_lsb: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            poc_cycle_length: 0,
            offset_for_ref_frame: [0; 256],
            ref_frame_count: 0,
            gaps_in_frame_num_allowed_flag: false,
            mb_width: 0,
            mb_height: 0,
            frame_mbs_only_flag: true,
            mb_aff: false,
            direct_8x8_inference_flag: true,
            crop: false,
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 0,
            vui_parameters_present_flag: false,
            vui: Vui::default(),
            time_offset_length: 24,
        }
    }
}

/// `PPS` (dequant tables omitted from `Debug` and kept boxed).
#[derive(Clone)]
struct Pps {
    pps_id: u32,
    sps_id: i32,
    cabac: bool,
    pic_order_present: bool,
    slice_group_count: i32,
    ref_count: [i32; 2],
    weighted_pred: bool,
    weighted_bipred_idc: i32,
    init_qp: i32,
    init_qs: i32,
    chroma_qp_index_offset: [i32; 2],
    deblocking_filter_parameters_present: bool,
    constrained_intra_pred: bool,
    redundant_pic_cnt_present: bool,
    transform_8x8_mode: bool,
    scaling_matrix4: [[u8; 16]; 6],
    scaling_matrix8: [[u8; 64]; 6],
    pic_scaling_matrix_present_mask: u16,
    /// `dequant4_coeff[6][QP_MAX_NUM+1][16]`.
    dequant4_coeff: Box<[[[u32; 16]; QP_MAX_NUM + 1]; 6]>,
    /// `dequant8_coeff[6][QP_MAX_NUM+1][64]`.
    dequant8_coeff: Box<[[[u32; 64]; QP_MAX_NUM + 1]; 6]>,
    /// `chroma_qp_table[2][QP_MAX_NUM+1]`.
    chroma_qp_table: [[u8; QP_MAX_NUM + 1]; 2],
    chroma_qp_diff: bool,
}

impl Pps {
    fn new() -> Self {
        Self {
            pps_id: 0,
            sps_id: 0,
            cabac: false,
            pic_order_present: false,
            slice_group_count: 1,
            ref_count: [1, 1],
            weighted_pred: false,
            weighted_bipred_idc: 0,
            init_qp: 26,
            init_qs: 26,
            chroma_qp_index_offset: [0, 0],
            deblocking_filter_parameters_present: false,
            constrained_intra_pred: false,
            redundant_pic_cnt_present: false,
            transform_8x8_mode: false,
            scaling_matrix4: [[16; 16]; 6],
            scaling_matrix8: [[16; 64]; 6],
            pic_scaling_matrix_present_mask: 0,
            dequant4_coeff: Box::new([[[0; 16]; QP_MAX_NUM + 1]; 6]),
            dequant8_coeff: Box::new([[[0; 64]; QP_MAX_NUM + 1]; 6]),
            chroma_qp_table: [[0; QP_MAX_NUM + 1]; 2],
            chroma_qp_diff: false,
        }
    }
}

/// `decode_scaling_list` (h264_ps.c).
fn decode_scaling_list(
    gb: &mut BitReader,
    factors: &mut [u8],
    size: usize,
    jvt_list: &[u8],
    fallback_list: &[u8],
    mask: &mut u16,
    pos: u32,
) -> H264Result<()> {
    let scan: &[u8] = if size == 16 { &ZIGZAG_SCAN } else { &ZIGZAG_DIRECT };
    let mut last = 8i32;
    let mut next = 8i32;
    let seq_scaling_list_present_flag = gb.get_bits1();
    *mask |= (seq_scaling_list_present_flag as u16) << pos;
    if seq_scaling_list_present_flag == 0 {
        factors[..size].copy_from_slice(&fallback_list[..size]);
    } else {
        for i in 0..size {
            if next != 0 {
                let v = gb.se();
                if !(-128..=127).contains(&v) {
                    return Err(AVERROR_INVALIDDATA);
                }
                next = (last + v) & 0xff;
            }
            if i == 0 && next == 0 {
                factors[..size].copy_from_slice(&jvt_list[..size]);
                break;
            }
            last = if next != 0 { next } else { last };
            factors[scan[i] as usize] = last as u8;
        }
    }
    Ok(())
}

/// `decode_scaling_matrices`; returns non-zero if a matrix was written.
/// The SPS fallback state is passed by value to avoid aliasing the output
/// matrices.
#[allow(clippy::too_many_arguments)]
fn decode_scaling_matrices(
    gb: &mut BitReader,
    sps_scaling_present: bool,
    sps_m4: &[[u8; 16]; 6],
    sps_m8: &[[u8; 64]; 6],
    chroma_format_idc: i32,
    pps_transform_8x8: bool,
    is_sps: bool,
    present_flag: bool,
    mask: &mut u16,
    scaling_matrix4: &mut [[u8; 16]; 6],
    scaling_matrix8: &mut [[u8; 64]; 6],
) -> H264Result<i32> {
    let mut ret = 0i32;
    *mask = 0;
    let fallback_sps = !is_sps && sps_scaling_present;
    let fallback0 = if fallback_sps { &sps_m4[0] } else { &DEFAULT_SCALING4[0] };
    let fallback1 = if fallback_sps { &sps_m4[3] } else { &DEFAULT_SCALING4[1] };
    let fallback2 = if fallback_sps { &sps_m8[0] } else { &DEFAULT_SCALING8[0] };
    let fallback3 = if fallback_sps { &sps_m8[3] } else { &DEFAULT_SCALING8[1] };
    if present_flag {
        let jvt4 = &DEFAULT_SCALING4[0];
        let jvt4b = &DEFAULT_SCALING4[1];
        let jvt8 = &DEFAULT_SCALING8[0];
        let jvt8b = &DEFAULT_SCALING8[1];
        // The C code decodes Cr before Cb in the file order (matrix 1 then 2).
        let m0 = scaling_matrix4[0];
        decode_scaling_list(gb, &mut scaling_matrix4[0], 16, jvt4, fallback0, mask, 0)?;
        decode_scaling_list(gb, &mut scaling_matrix4[1], 16, jvt4, &m0, mask, 1)?;
        let m1v = scaling_matrix4[1];
        decode_scaling_list(gb, &mut scaling_matrix4[2], 16, jvt4, &m1v, mask, 2)?;
        decode_scaling_list(gb, &mut scaling_matrix4[3], 16, jvt4b, fallback1, mask, 3)?;
        let m3 = scaling_matrix4[3];
        decode_scaling_list(gb, &mut scaling_matrix4[4], 16, jvt4b, &m3, mask, 4)?;
        let m4 = scaling_matrix4[4];
        decode_scaling_list(gb, &mut scaling_matrix4[5], 16, jvt4b, &m4, mask, 5)?;
        let eight = is_sps || pps_transform_8x8;
        if eight {
            decode_scaling_list(gb, &mut scaling_matrix8[0], 64, jvt8, fallback2, mask, 6)?;
            decode_scaling_list(gb, &mut scaling_matrix8[3], 64, jvt8b, fallback3, mask, 7)?;
            if chroma_format_idc == 3 {
                let m0 = scaling_matrix8[0];
                decode_scaling_list(gb, &mut scaling_matrix8[1], 64, jvt8, &m0, mask, 8)?;
                let m3 = scaling_matrix8[3];
                decode_scaling_list(gb, &mut scaling_matrix8[4], 64, jvt8b, &m3, mask, 9)?;
                let m1 = scaling_matrix8[1];
                decode_scaling_list(gb, &mut scaling_matrix8[2], 64, jvt8, &m1, mask, 10)?;
                let m4 = scaling_matrix8[4];
                decode_scaling_list(gb, &mut scaling_matrix8[5], 64, jvt8b, &m4, mask, 11)?;
            }
        }
        if ret == 0 {
            ret = i32::from(is_sps);
        }
    }
    Ok(ret)
}

impl Sps {
    /// `ff_h264_decode_seq_parameter_set` (h264_ps.c).
    fn parse(gb: &mut BitReader) -> H264Result<Sps> {
        let mut sps = Sps::default();
        sps.time_offset_length = 24;
        let profile_idc = gb.get_bits(8) as u8;
        let mut constraint_set_flags = 0u8;
        for i in 0..6 {
            constraint_set_flags |= (gb.get_bits1() as u8) << i;
        }
        gb.skip_bits(2);
        let level_idc = gb.get_bits(8) as u8;
        let sps_id = gb.ue31();
        if sps_id >= MAX_SPS_COUNT as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.sps_id = sps_id;
        sps.profile_idc = profile_idc;
        sps.constraint_set_flags = constraint_set_flags;
        sps.level_idc = level_idc;

        if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 144) {
            sps.chroma_format_idc = gb.ue31() as i32;
            if sps.chroma_format_idc > 3 {
                return Err(AVERROR_INVALIDDATA);
            } else if sps.chroma_format_idc == 3 {
                let residual_color_transform_flag = gb.get_bits1();
                if residual_color_transform_flag != 0 {
                    // separate colour planes unsupported
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            sps.bit_depth_luma = gb.ue31() as i32 + 8;
            sps.bit_depth_chroma = gb.ue31() as i32 + 8;
            if sps.bit_depth_chroma != sps.bit_depth_luma {
                return Err(AVERROR_INVALIDDATA);
            }
            if !(8..=14).contains(&sps.bit_depth_luma)
                || !(8..=14).contains(&sps.bit_depth_chroma)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            sps.transform_bypass = gb.get_bits1() != 0;
            let present = gb.get_bits1() != 0;
            let fb4 = sps.scaling_matrix4;
            let fb8 = sps.scaling_matrix8;
            let fb_present = sps.scaling_matrix_present;
            let chroma = sps.chroma_format_idc;
            let ret = decode_scaling_matrices(
                gb,
                fb_present,
                &fb4,
                &fb8,
                chroma,
                false,
                true,
                present,
                &mut sps.scaling_matrix_present_mask,
                &mut sps.scaling_matrix4,
                &mut sps.scaling_matrix8,
            )?;
            if ret != 0 {
                sps.scaling_matrix_present = true;
            }
        } else {
            sps.chroma_format_idc = 1;
            sps.bit_depth_luma = 8;
            sps.bit_depth_chroma = 8;
        }

        let log2_max_frame_num_minus4 = gb.ue31() as i32;
        if !(MIN_LOG2_MAX_FRAME_NUM - 4..=MAX_LOG2_MAX_FRAME_NUM - 4)
            .contains(&log2_max_frame_num_minus4)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.log2_max_frame_num = log2_max_frame_num_minus4 + 4;

        sps.poc_type = gb.ue31() as i32;
        match sps.poc_type {
            0 => {
                let t = gb.ue31() as i32;
                if t > 12 {
                    return Err(AVERROR_INVALIDDATA);
                }
                sps.log2_max_poc_lsb = t + 4;
            }
            1 => {
                sps.delta_pic_order_always_zero_flag = gb.get_bits1() != 0;
                sps.offset_for_non_ref_pic = gb.se_long();
                sps.offset_for_top_to_bottom_field = gb.se_long();
                sps.poc_cycle_length = gb.ue_u32() as i32;
                if sps.poc_cycle_length as u32 >= 256 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..sps.poc_cycle_length.max(0) as usize {
                    sps.offset_for_ref_frame[i] = gb.se_long();
                }
            }
            2 => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }

        sps.ref_frame_count = gb.ue31() as i32;
        if sps.ref_frame_count > 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.gaps_in_frame_num_allowed_flag = gb.get_bits1() != 0;
        sps.mb_width = gb.ue_u32() as i32 + 1;
        sps.mb_height = gb.ue_u32() as i32 + 1;
        sps.frame_mbs_only_flag = gb.get_bits1() != 0;
        if sps.mb_height >= i32::MAX / 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.mb_height *= if sps.frame_mbs_only_flag { 1 } else { 2 };
        sps.mb_aff = if !sps.frame_mbs_only_flag { gb.get_bits1() != 0 } else { false };
        if sps.mb_width >= i32::MAX / 16 || sps.mb_height >= i32::MAX / 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        // av_image_check_size bounds (same practical limit).
        if 16 * sps.mb_width > 32768 * 16 || 16 * sps.mb_height > 32768 * 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.direct_8x8_inference_flag = gb.get_bits1() != 0;
        sps.crop = gb.get_bits1() != 0;
        if sps.crop {
            let crop_left = gb.ue_u32();
            let crop_right = gb.ue_u32();
            let crop_top = gb.ue_u32();
            let crop_bottom = gb.ue_u32();
            let width = 16 * sps.mb_width;
            let height = 16 * sps.mb_height;
            let vsub = if sps.chroma_format_idc == 1 { 1 } else { 0 };
            let hsub = if sps.chroma_format_idc == 1 || sps.chroma_format_idc == 2 { 1 } else { 0 };
            let step_x = 1 << hsub;
            let step_y = (2 - i32::from(sps.frame_mbs_only_flag)) << vsub;
            if (crop_left as i32) > i32::MAX / 4 / step_x
                || (crop_right as i32) > i32::MAX / 4 / step_x
                || (crop_top as i32) > i32::MAX / 4 / step_y
                || (crop_bottom as i32) > i32::MAX / 4 / step_y
                || (crop_left + crop_right) as i32 * step_x >= width
                || (crop_top + crop_bottom) as i32 * step_y >= height
            {
                return Err(AVERROR_INVALIDDATA);
            }
            sps.crop_left = crop_left as i32 * step_x;
            sps.crop_right = crop_right as i32 * step_x;
            sps.crop_top = crop_top as i32 * step_y;
            sps.crop_bottom = crop_bottom as i32 * step_y;
        }
        sps.vui.sar_num = 0;
        sps.vui.sar_den = 1;
        sps.vui_parameters_present_flag = gb.get_bits1() != 0;
        if sps.vui_parameters_present_flag {
            parse_vui(gb, &mut sps)?;
        }
        Ok(sps)
    }
}

/// `decode_vui_parameters` + `ff_h2645_decode_common_vui_params`.
fn parse_vui(gb: &mut BitReader, sps: &mut Sps) -> H264Result<()> {
    // aspect_ratio_info
    if gb.get_bits1() != 0 {
        let aspect_ratio_idc = gb.get_bits(8);
        if aspect_ratio_idc == 255 {
            let num = gb.get_bits(16) as i32;
            let den = gb.get_bits(16) as i32;
            if num != 0 && den != 0 {
                sps.vui.sar_num = num;
                sps.vui.sar_den = den;
            }
        }
    }
    // overscan
    if gb.get_bits1() != 0 {
        gb.skip_bits1();
    }
    // video signal type
    if gb.get_bits1() != 0 {
        gb.skip_bits(3);
        gb.skip_bits1(); // video_full_range
        if gb.get_bits1() != 0 {
            gb.skip_bits(24); // colour primaries/transfer/matrix
        }
    }
    // chroma loc
    if gb.get_bits1() != 0 {
        gb.ue31();
        gb.ue31();
    }
    // Truncated-VUI guard (h264_ps.c).
    if gb.show_bits(1) != 0 && gb.bits_left() < 10 {
        return Ok(());
    }
    // timing info
    let timing_info_present_flag = gb.get_bits1();
    if timing_info_present_flag != 0 {
        let num_units_in_tick = gb.get_bits(32);
        let time_scale = gb.get_bits(32);
        let _ = (num_units_in_tick, time_scale);
        gb.skip_bits1(); // fixed_frame_rate_flag
    }
    // nal hrd
    let nal_hrd = gb.get_bits1() != 0;
    if nal_hrd {
        skip_hrd(gb)?;
    }
    let vcl_hrd = gb.get_bits1() != 0;
    if vcl_hrd {
        skip_hrd(gb)?;
    }
    if nal_hrd || vcl_hrd {
        gb.skip_bits1(); // low_delay_hrd_flag
    }
    // pic_struct_present_flag
    gb.skip_bits1();
    if gb.bits_left() <= 0 {
        return Ok(());
    }
    sps.vui.bitstream_restriction_flag = gb.get_bits1() != 0;
    if sps.vui.bitstream_restriction_flag {
        gb.skip_bits1(); // motion_vectors_over_pic_boundaries
        gb.ue31(); // max_bytes_per_pic_denom
        gb.ue31(); // max_bits_per_mb_denom
        gb.ue31(); // log2_max_mv_length_horizontal
        gb.ue31(); // log2_max_mv_length_vertical
        sps.vui.num_reorder_frames = gb.ue31() as i32;
        sps.vui.max_dec_frame_buffering = gb.ue31() as i32;
        if gb.bits_left() < 0 {
            sps.vui.num_reorder_frames = 0;
            sps.vui.bitstream_restriction_flag = false;
        }
        if sps.vui.num_reorder_frames > 16 {
            sps.vui.num_reorder_frames = 16;
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(())
}

fn skip_hrd(gb: &mut BitReader) -> H264Result<()> {
    let cpb_count = gb.ue31() as i32 + 1;
    if cpb_count > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip_bits(4);
    gb.skip_bits(4);
    for _ in 0..cpb_count {
        gb.ue_long();
        gb.ue_long();
        gb.skip_bits1();
    }
    gb.skip_bits(20);
    Ok(())
}

/// `build_qp_table`: chroma QP mapping.
fn build_qp_table(out: &mut [u8; QP_MAX_NUM + 1], index: i32, depth: i32) {
    // ff_h264_chroma_qp[d][i] for d = depth-8, i = clipped qp.
    let d = (depth - 8) as i32;
    let max_qp = 51 + 6 * d;
    // 8-bit base mapping (from CHROMA_QP_TABLE_END(8)).
    const BASE: [u8; 52] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38,
        39, 39, 39, 39,
    ];
    for (i, slot) in out.iter_mut().enumerate() {
        let m = (i as i32 + index).clamp(0, max_qp);
        let v = if m < 6 * d { m } else { 6 * d + BASE[((m - 6 * d).min(51)) as usize] as i32 };
        *slot = v as u8;
    }
}

impl Pps {
    /// `ff_h264_decode_picture_parameter_set` (h264_ps.c).
    fn parse(gb: &mut BitReader, bit_length: usize, sps_list: &[Option<std::rc::Rc<Sps>>; MAX_SPS_COUNT]) -> H264Result<Pps> {
        let mut pps = Pps::new();
        let pps_id = gb.ue_u32();
        if pps_id >= MAX_PPS_COUNT as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        pps.pps_id = pps_id;
        pps.sps_id = gb.ue31() as i32;
        if pps.sps_id < 0 || pps.sps_id >= MAX_SPS_COUNT as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let sps = sps_list[pps.sps_id as usize].as_ref().ok_or(AVERROR_INVALIDDATA)?;
        if !(8..=14).contains(&sps.bit_depth_luma) || sps.bit_depth_luma == 11 || sps.bit_depth_luma == 13 {
            return Err(AVERROR_INVALIDDATA);
        }
        pps.cabac = gb.get_bits1() != 0;
        pps.pic_order_present = gb.get_bits1() != 0;
        pps.slice_group_count = gb.ue_u32() as i32 + 1;
        if pps.slice_group_count > 1 {
            // FMO unsupported
            return Err(AVERROR_INVALIDDATA);
        }
        pps.ref_count[0] = gb.ue_u32() as i32 + 1;
        pps.ref_count[1] = gb.ue_u32() as i32 + 1;
        if pps.ref_count[0] - 1 > 31 || pps.ref_count[1] - 1 > 31 {
            return Err(AVERROR_INVALIDDATA);
        }
        let qp_bd_offset = 6 * (sps.bit_depth_luma - 8);
        pps.weighted_pred = gb.get_bits1() != 0;
        pps.weighted_bipred_idc = gb.get_bits(2) as i32;
        pps.init_qp = ((gb.se() as u32).wrapping_add(26).wrapping_add(qp_bd_offset as u32)) as i32;
        pps.init_qs = ((gb.se() as u32).wrapping_add(26).wrapping_add(qp_bd_offset as u32)) as i32;
        pps.chroma_qp_index_offset[0] = gb.se();
        if !(-12..=12).contains(&pps.chroma_qp_index_offset[0]) {
            return Err(AVERROR_INVALIDDATA);
        }
        pps.deblocking_filter_parameters_present = gb.get_bits1() != 0;
        pps.constrained_intra_pred = gb.get_bits1() != 0;
        pps.redundant_pic_cnt_present = gb.get_bits1() != 0;

        pps.scaling_matrix4 = sps.scaling_matrix4;
        pps.scaling_matrix8 = sps.scaling_matrix8;
        let bits_left = bit_length as isize - gb.bits_count() as isize;
        let more_rbsp = !(matches!(sps.profile_idc, 66 | 77 | 88) && (sps.constraint_set_flags & 7) != 0);
        if bits_left > 0 && more_rbsp {
            pps.transform_8x8_mode = gb.get_bits1() != 0;
            let pic_scaling_matrix_present_flag = gb.get_bits1();
            let fb4 = sps.scaling_matrix4;
            let fb8 = sps.scaling_matrix8;
            let fb_present = sps.scaling_matrix_present;
            let chroma = sps.chroma_format_idc;
            let t8 = pps.transform_8x8_mode;
            decode_scaling_matrices(
                gb,
                fb_present,
                &fb4,
                &fb8,
                chroma,
                t8,
                false,
                pic_scaling_matrix_present_flag != 0,
                &mut pps.pic_scaling_matrix_present_mask,
                &mut pps.scaling_matrix4,
                &mut pps.scaling_matrix8,
            )?;
            pps.chroma_qp_index_offset[1] = gb.se();
            if !(-12..=12).contains(&pps.chroma_qp_index_offset[1]) {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            pps.chroma_qp_index_offset[1] = pps.chroma_qp_index_offset[0];
        }

        build_qp_table(&mut pps.chroma_qp_table[0], pps.chroma_qp_index_offset[0], sps.bit_depth_luma);
        build_qp_table(&mut pps.chroma_qp_table[1], pps.chroma_qp_index_offset[1], sps.bit_depth_luma);
        init_dequant_tables(&mut pps, sps);
        pps.chroma_qp_diff = pps.chroma_qp_index_offset[0] != pps.chroma_qp_index_offset[1];
        Ok(pps)
    }

    #[inline]
    fn chroma_qp(&self, t: usize, qscale: i32) -> i32 {
        self.chroma_qp_table[t][(qscale.clamp(0, QP_MAX_NUM as i32 - 1)) as usize] as i32
    }
}

/// `init_dequant4_coeff_table` / `init_dequant8_coeff_table` / `init_dequant_tables`.
fn init_dequant_tables(pps: &mut Pps, sps: &Sps) {
    let max_qp = 51 + 6 * (sps.bit_depth_luma - 8);
    for i in 0..6 {
        for q in 0..=max_qp as usize {
            let shift = (q / 6) as u32 + 2;
            let idx = q % 6;
            for x in 0..16 {
                let dst = (x >> 2) | ((x << 2) & 0xF);
                pps.dequant4_coeff[i][q][dst] = ((DEQUANT4_COEFF_INIT[idx][(x & 1) + ((x >> 2) & 1)] as u32)
                    * pps.scaling_matrix4[i][x] as u32)
                    << shift;
            }
        }
    }
    for coeff in pps.dequant8_coeff.iter_mut() {
        for row in coeff.iter_mut() {
            *row = [0; 64];
        }
    }
    if pps.transform_8x8_mode {
        for i in 0..6 {
            for q in 0..=max_qp as usize {
                let shift = (q / 6) as u32;
                let idx = q % 6;
                for x in 0..64 {
                    let dst = (x >> 3) | ((x & 7) << 3);
                    pps.dequant8_coeff[i][q][dst] = ((DEQUANT8_COEFF_INIT[idx]
                        [DEQUANT8_COEFF_INIT_SCAN[((x >> 1) & 12) | (x & 3)] as usize] as u32)
                        * pps.scaling_matrix8[i][x] as u32)
                        << shift;
                }
            }
        }
    }
    if sps.transform_bypass {
        for i in 0..6 {
            for x in 0..16 {
                pps.dequant4_coeff[i][0][x] = 1 << 6;
            }
            if pps.transform_8x8_mode {
                for i in 0..6 {
                    for x in 0..64 {
                        pps.dequant8_coeff[i][0][x] = 1 << 6;
                    }
                }
            }
        }
    }
}

// ===========================================================================
// Pictures and reference management (h264_picture.c / h264_refs.c)
// ===========================================================================

const PICT_TOP_FIELD: u8 = 1;
const PICT_BOTTOM_FIELD: u8 = 2;
const PICT_FRAME: u8 = 3;
const DELAYED_PIC_REF: u8 = 1 << 2;
const H264_MAX_DPB_FRAMES: usize = 16;
const H264_MAX_PICTURE_COUNT: usize = 36;

// MMCO opcodes (h264_parse.h).
const MMCO_END: u32 = 0;
const MMCO_SHORT2UNUSED: u32 = 1;
const MMCO_LONG2UNUSED: u32 = 2;
const MMCO_SHORT2LONG: u32 = 3;
const MMCO_SET_MAX_LONG: u32 = 4;
const MMCO_RESET: u32 = 5;
const MMCO_LONG: u32 = 6;

/// Border (in pixels) around every plane so prediction can read neighbours
/// outside the visible picture without bounds checks (the C decoder reads
/// frame padding in these places).
const BORDER: usize = 32;

/// Internal sample type: 16-bit words hold every supported bit depth (8-12).
type Sample = u16;

#[derive(Clone)]
struct Plane {
    data: Vec<Sample>,
    stride: usize,
}

impl Plane {
    fn new(w: usize, h: usize) -> Self {
        let stride = w + 2 * BORDER;
        Self { data: vec![0; stride * (h + 2 * BORDER)], stride }
    }

    #[inline]
    fn idx(&self, x: isize, y: isize) -> usize {
        let yy = (y + BORDER as isize) as usize;
        let xx = (x + BORDER as isize) as usize;
        yy * self.stride + xx
    }

    #[inline]
    fn get(&self, x: isize, y: isize) -> Sample {
        self.data[self.idx(x, y)]
    }

    #[inline]
    fn set(&mut self, x: isize, y: isize, v: Sample) {
        let i = self.idx(x, y);
        self.data[i] = v;
    }

    /// Re-fetch dimensions from the buffer: the visible width/height are
    /// implied by the callers; this helper exists for clarity in MC code.
    fn fill(&mut self, v: Sample) {
        self.data.fill(v);
    }
}

/// One decoded picture (DPB entry). Indexed storage: the pool owns all
/// pictures and references are indices, mirroring the C pointer DPB without
/// aliasing issues.
struct Picture {
    used: bool,
    width: usize,
    height: usize,
    mb_width: usize,
    mb_height: usize,
    mb_stride: usize,
    b_stride: usize,
    planes: [Plane; 3],
    /// `mb_type[mb_stride*(mb_height+2)]`, offset by MB_OFF.
    mb_type: Vec<u32>,
    qscale_table: Vec<i8>,
    cbp_table: Vec<u16>,
    /// `chroma_pred_mode_table[mb_stride * (mb_height+1)]`.
    chroma_pred_mode_table: Vec<u8>,
    /// `direct_table[4 * mb_stride * (mb_height+1)]`.
    direct_table: Vec<u8>,
    /// `non_zero_count[mb_stride * (mb_height+1)][48]`.
    non_zero_count: Vec<[u8; 48]>,
    motion_val: [Vec<[i16; 2]>; 2],
    ref_index: [Vec<i8>; 2],
    /// `slice_table[mb_stride*(mb_height+2)]`, offset by MB_OFF.
    slice_table: Vec<u16>,
    /// Per-slice `ref2frm[list][64]` (index = slice_num - 1).
    ref2frm: Vec<[[i32; 64]; 2]>,
    /// Per-slice deblocking parameters `[enabled, alpha_offset,
    /// beta_offset, qp_thresh]` (index = slice_num - 1).
    slice_deblock: Vec<[i32; 4]>,
    /// PPS used by the (first) slice of this picture.
    pps: Option<std::rc::Rc<Pps>>,
    ref_count: [i32; 2],
    /// Reference POCs per list, stored for direct-mode colocated mapping.
    ref_poc: [[i32; 32]; 2],
    field_poc: [i32; 2],
    poc: i32,
    frame_num: i32,
    long_ref: bool,
    reference: u8,
    mmco_reset: bool,
    key_frame: bool,
    recovered: bool,
    invalid_gap: bool,
    gray: bool,
    output_done: bool,
    pict_type: i32,
    crop: [usize; 4],
}

/// Offset applied to `mb_type`, `qscale_table` and `slice_table` so the
/// negative neighbour indices used by the C decoder are valid.
const MB_OFF_EXTRA: usize = 2;

impl Picture {
    fn new() -> Self {
        Self {
            used: false,
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            b_stride: 0,
            planes: [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)],
            mb_type: Vec::new(),
            qscale_table: Vec::new(),
            cbp_table: Vec::new(),
            chroma_pred_mode_table: Vec::new(),
            direct_table: Vec::new(),
            non_zero_count: Vec::new(),
            motion_val: [Vec::new(), Vec::new()],
            ref_index: [Vec::new(), Vec::new()],
            slice_table: Vec::new(),
            ref2frm: Vec::new(),
            slice_deblock: Vec::new(),
            pps: None,
            ref_count: [0, 0],
            ref_poc: [[0; 32]; 2],
            field_poc: [i32::MAX, i32::MAX],
            poc: 0,
            frame_num: 0,
            long_ref: false,
            reference: 0,
            mmco_reset: false,
            key_frame: false,
            recovered: false,
            invalid_gap: false,
            gray: false,
            output_done: false,
            pict_type: 0,
            crop: [0; 4],
        }
    }

    fn mb_off(&self) -> usize {
        MB_OFF_EXTRA * self.mb_stride + 1
    }

    /// Allocate (or reallocate) the picture's tables for the given geometry.
    fn alloc(&mut self, width: usize, height: usize, mb_width: usize, mb_height: usize) {
        let mb_stride = mb_width + 1;
        let b_stride = mb_width * 4;
        self.width = width;
        self.height = height;
        self.mb_width = mb_width;
        self.mb_height = mb_height;
        self.mb_stride = mb_stride;
        self.b_stride = b_stride;
        self.planes[0] = Plane::new(width, height);
        self.planes[1] = Plane::new(width / 2, height / 2);
        self.planes[2] = Plane::new(width / 2, height / 2);
        let big = mb_stride * (mb_height + 2 * MB_OFF_EXTRA);
        self.mb_type = vec![0; big];
        self.qscale_table = vec![0; big];
        self.cbp_table = vec![0; mb_stride * (mb_height + 1)];
        self.chroma_pred_mode_table = vec![0; mb_stride * (mb_height + 1)];
        self.direct_table = vec![0; 4 * mb_stride * (mb_height + 1)];
        self.non_zero_count = vec![[0u8; 48]; mb_stride * (mb_height + 1)];
        self.slice_table = vec![0xFFFF; big];
        for l in 0..2 {
            self.motion_val[l] = vec![[0i16; 2]; b_stride * mb_height * 4 + 8];
            self.ref_index[l] = vec![0i8; 4 * mb_stride * mb_height + 8];
        }
        self.ref2frm.clear();
        self.slice_deblock.clear();
        self.field_poc = [i32::MAX, i32::MAX];
        self.poc = 0;
        self.long_ref = false;
        self.reference = 0;
        self.mmco_reset = false;
        self.key_frame = false;
        self.recovered = false;
        self.invalid_gap = false;
        self.gray = false;
        self.output_done = false;
        self.ref_count = [0, 0];
    }

    #[inline]
    fn mb_type_at(&self, xy: isize) -> u32 {
        let i = xy + self.mb_off() as isize;
        if i >= 0 && (i as usize) < self.mb_type.len() {
            self.mb_type[i as usize]
        } else {
            0
        }
    }

    #[inline]
    fn mb_type_set(&mut self, xy: usize, v: u32) {
        let o = self.mb_off();
        self.mb_type[xy + o] = v;
    }

    #[inline]
    fn qscale_at(&self, xy: isize) -> i32 {
        let i = xy + self.mb_off() as isize;
        if i >= 0 && (i as usize) < self.qscale_table.len() {
            self.qscale_table[i as usize] as i32
        } else {
            0
        }
    }

    #[inline]
    fn qscale_set(&mut self, xy: usize, v: i32) {
        let o = self.mb_off();
        self.qscale_table[xy + o] = v as i8;
    }

    #[inline]
    fn slice_at(&self, xy: isize) -> u16 {
        let i = xy + self.mb_off() as isize;
        if i >= 0 && (i as usize) < self.slice_table.len() {
            self.slice_table[i as usize]
        } else {
            0xFFFF
        }
    }

    #[inline]
    fn slice_set(&mut self, xy: usize, v: u16) {
        let o = self.mb_off();
        self.slice_table[xy + o] = v;
    }

    #[inline]
    fn chroma_pred_mode_at(&self, xy: isize) -> u8 {
        if xy >= 0 && (xy as usize) < self.chroma_pred_mode_table.len() {
            self.chroma_pred_mode_table[xy as usize]
        } else {
            0
        }
    }

    #[inline]
    fn chroma_pred_mode_set(&mut self, xy: usize, v: u8) {
        if xy < self.chroma_pred_mode_table.len() {
            self.chroma_pred_mode_table[xy] = v;
        }
    }

    #[inline]
    fn direct_at(&self, i: usize) -> u8 {
        self.direct_table.get(i).copied().unwrap_or(0)
    }
}

/// One entry of a reference list (H264Ref), simplified to frame pictures.
#[derive(Clone, Copy, Default)]
struct RefEntry {
    /// Pool index of the referenced picture.
    parent: Option<usize>,
    poc: i32,
    pic_id: i32,
    reference: u8,
}

/// `H264POCContext`.
#[derive(Clone)]
struct PocCtx {
    poc_lsb: i32,
    poc_msb: i32,
    delta_poc_bottom: i32,
    delta_poc: [i32; 2],
    frame_num: i32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    frame_num_offset: i32,
    prev_frame_num_offset: i32,
    prev_frame_num: i32,
}

impl Default for PocCtx {
    fn default() -> Self {
        Self {
            poc_lsb: 0,
            poc_msb: 0,
            delta_poc_bottom: 0,
            delta_poc: [0, 0],
            frame_num: 0,
            prev_poc_msb: 1 << 16,
            prev_poc_lsb: -1,
            frame_num_offset: 0,
            prev_frame_num_offset: 0,
            prev_frame_num: -1,
        }
    }
}

/// One memory management control operation.
#[derive(Clone, Copy, Default)]
struct Mmco {
    opcode: u32,
    short_pic_num: i32,
    long_arg: i32,
}

/// Parsed slice header (h264_slice.c `h264_slice_header_parse`).
#[derive(Clone)]
struct SliceHeader {
    first_mb_addr: usize,
    slice_type: i32,
    slice_type_nos: i32,
    slice_type_fixed: bool,
    pps_id: u32,
    frame_num: i32,
    picture_structure: u8,
    mb_field_decoding_flag: bool,
    curr_pic_num: i32,
    max_pic_num: i32,
    idr_pic_id: u32,
    poc_lsb: i32,
    delta_poc_bottom: i32,
    delta_poc: [i32; 2],
    redundant_pic_count: u32,
    direct_spatial_mv_pred: bool,
    ref_count: [i32; 2],
    list_count: i32,
    cabac_init_idc: u32,
    qscale: i32,
    chroma_qp: [i32; 2],
    deblocking_filter: i32,
    slice_alpha_c0_offset: i32,
    slice_beta_offset: i32,
    explicit_ref_marking: bool,
    mmco: [Mmco; 6],
    nb_mmco: usize,
    nal_ref_idc: u8,
    nal_type: u8,
    is_idr: bool,
    /// ref_pic_list_modification ops per list.
    ref_mods: [Vec<(u32, u32)>; 2],
    /// Weighted prediction table present?
    use_weight: i32,
    luma_log2_weight_denom: i32,
    chroma_log2_weight_denom: i32,
    luma_weight: [[[i32; 2]; 2]; 48],
    chroma_weight: [[[[i32; 2]; 2]; 2]; 48],
    luma_weight_flag: [i32; 2],
    chroma_weight_flag: [i32; 2],
    use_weight_chroma: i32,
}

impl Default for SliceHeader {
    fn default() -> Self {
        Self {
            first_mb_addr: 0,
            slice_type: 0,
            slice_type_nos: 0,
            slice_type_fixed: false,
            pps_id: 0,
            frame_num: 0,
            picture_structure: 0,
            mb_field_decoding_flag: false,
            curr_pic_num: 0,
            max_pic_num: 0,
            idr_pic_id: 0,
            poc_lsb: 0,
            delta_poc_bottom: 0,
            delta_poc: [0, 0],
            redundant_pic_count: 0,
            direct_spatial_mv_pred: false,
            ref_count: [0, 0],
            list_count: 0,
            cabac_init_idc: 0,
            qscale: 0,
            chroma_qp: [0, 0],
            deblocking_filter: 1,
            slice_alpha_c0_offset: 0,
            slice_beta_offset: 0,
            explicit_ref_marking: false,
            mmco: [Mmco::default(); 6],
            nb_mmco: 0,
            nal_ref_idc: 0,
            nal_type: 0,
            is_idr: false,
            ref_mods: [Vec::new(), Vec::new()],
            use_weight: 0,
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight: [[[0; 2]; 2]; 48],
            chroma_weight: [[[[0; 2]; 2]; 2]; 48],
            luma_weight_flag: [0; 2],
            chroma_weight_flag: [0; 2],
            use_weight_chroma: 0,
        }
    }
}

// AV_PICTURE_TYPE_*
const AV_PICTURE_TYPE_I: i32 = 1;const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;
const AV_PICTURE_TYPE_SI: i32 = 6;
const AV_PICTURE_TYPE_SP: i32 = 7;

/// `ff_h264_golomb_to_pict_type[5]` (h264data.c).
const GOLOMB_TO_PICT_TYPE: [i32; 5] = [
    AV_PICTURE_TYPE_P,
    AV_PICTURE_TYPE_B,
    AV_PICTURE_TYPE_I,
    AV_PICTURE_TYPE_SP,
    AV_PICTURE_TYPE_SI,
];

/// `scan8[16*3+3]` (h264_parse.h).
const SCAN8: [u8; 16 * 3 + 3] = [
    4 + 1 * 8, 5 + 1 * 8, 4 + 2 * 8, 5 + 2 * 8,
    6 + 1 * 8, 7 + 1 * 8, 6 + 2 * 8, 7 + 2 * 8,
    4 + 3 * 8, 5 + 3 * 8, 4 + 4 * 8, 5 + 4 * 8,
    6 + 3 * 8, 7 + 3 * 8, 6 + 4 * 8, 7 + 4 * 8,
    4 + 6 * 8, 5 + 6 * 8, 4 + 7 * 8, 5 + 7 * 8,
    6 + 6 * 8, 7 + 6 * 8, 6 + 7 * 8, 7 + 7 * 8,
    4 + 8 * 8, 5 + 8 * 8, 4 + 9 * 8, 5 + 9 * 8,
    6 + 8 * 8, 7 + 8 * 8, 6 + 9 * 8, 7 + 9 * 8,
    4 + 11 * 8, 5 + 11 * 8, 4 + 12 * 8, 5 + 12 * 8,
    6 + 11 * 8, 7 + 11 * 8, 6 + 12 * 8, 7 + 12 * 8,
    4 + 13 * 8, 5 + 13 * 8, 4 + 14 * 8, 5 + 14 * 8,
    6 + 13 * 8, 7 + 13 * 8, 6 + 14 * 8, 7 + 14 * 8,
    0 + 0 * 8, 0 + 5 * 8, 0 + 10 * 8,
];

const LUMA_DC_BLOCK_INDEX: usize = 48;
const CHROMA_DC_BLOCK_INDEX: usize = 49;

/// `left_block_options[0]` (h264_mvpred.h).
const LEFT_BLOCK: [u8; 16] = [0, 1, 2, 3, 7, 10, 8, 11, 3, 7, 11, 15, 17, 33, 21, 37];

const LTOP: usize = 0;
const LBOT: usize = 1;

/// H.264 decoder state; also hosts the single active slice context.
pub struct H264Decoder {
    // parameter sets
    sps_list: [Option<std::rc::Rc<Sps>>; MAX_SPS_COUNT],
    pps_list: [Option<std::rc::Rc<Pps>>; MAX_PPS_COUNT],
    cur_sps: Option<std::rc::Rc<Sps>>,
    cur_pps: Option<std::rc::Rc<Pps>>,
    // geometry (from the current SPS)
    width: usize,
    height: usize,
    mb_width: usize,
    mb_height: usize,
    mb_stride: usize,
    b_stride: usize,
    // DPB
    pool: Vec<Picture>,
    cur: Option<Picture>,
    cur_idx: usize,
    short_ref: Vec<usize>,
    long_ref: [Option<usize>; 32],
    delayed: [Option<usize>; H264_MAX_DPB_FRAMES + 2],
    last_pocs: [i32; H264_MAX_DPB_FRAMES],
    next_outputed_poc: i32,
    poc: PocCtx,
    mmco_reset: bool,
    frame_recovered: bool,
    has_b_frames: i32,
    // slice state
    sl: SliceCtx,
    // output queue
    queue: VecDeque<AVFrame>,
    /// Input bytes waiting for a complete NAL unit.
    pending: Vec<u8>,
    flushed: bool,
    eof: bool,
    par: Option<AVCodecParameters>,
    // NAL decoding state
    nal_ref_idc: u8,
    nal_unit_type: u8,
    is_avc: bool,
    nal_length_size: usize,
    current_slice: u16,
    picture_structure: u8,
    droppable: bool,
    picture_idr: bool,
    frame_num_picture_intra_only: bool,
    mmco: [Mmco; 6],
    nb_mmco: usize,
    explicit_ref_marking: bool,
    // reference lists for the current slice
    ref_list: [Vec<RefEntry>; 2],
    ref_count: [i32; 2],
    list_count: i32,
    default_ref: [RefEntry; 2],
    // VUI-derived
    num_reorder_frames: i32,
    /// Active sample bit depth (SPS); the chroma depth always equals it.
    bit_depth: u32,
    /// SPS chroma_format_idc (1 = 4:2:0, 2 = 4:2:2, 3 = 4:4:4).
    chroma_format_idc: i32,
    /// Chroma subsampling shifts.
    hsub: usize,
    vsub: usize,
}

/// Per-slice decoding context (`H264SliceContext` MB-level state).
struct SliceCtx {
    // caches (sized like upstream: 5*8 = 40 entries)
    mv_cache: [[[i16; 2]; 5 * 8]; 2],
    ref_cache: [[i8; 5 * 8]; 2],
    mvd_cache: [[[u8; 2]; 5 * 8]; 2],
    direct_cache: [u8; 5 * 8],
    non_zero_count_cache: [u8; 15 * 8],
    intra4x4_pred_mode_cache: [i8; 5 * 8],
    /// Rolling 2-MB-row buffer for intra4x4 modes, indexed by
    /// `8 * (mb_xy % (2*mb_stride))`.
    intra4x4_pred_mode: Vec<i8>,
    // neighbour state for the current MB
    mb_x: usize,
    mb_y: usize,
    mb_xy: usize,
    resync_mb_x: usize,
    resync_mb_y: usize,
    topleft_mb_xy: isize,
    top_mb_xy: isize,
    topright_mb_xy: isize,
    left_mb_xy: [isize; 2],
    topleft_type: u32,
    top_type: u32,
    topright_type: u32,
    left_type: [u32; 2],
    topleft_samples_available: u32,
    top_samples_available: u32,
    left_samples_available: u32,
    topright_samples_available: u32,
    left_block: &'static [u8; 16],
    topleft_partition: i32,
    neighbor_transform_size: i32,
    // MB state
    mb_skip_run: i32,
    prev_mb_skipped: bool,
    next_mb_skipped: bool,
    qscale: i32,
    chroma_qp: [i32; 2],
    last_qscale_diff: i32,
    cbp: u32,
    left_cbp: i32,
    top_cbp: i32,
    list_count: i32,
    intra16x16_pred_mode: i32,
    chroma_pred_mode: usize,
    sub_mb_type: [u32; 4],
    ref2frm: [[i32; 64]; 2],
    /// Direct-mode POC scaling per list-0 reference.
    dist_scale_factor: [i32; 32],
    /// Colocated picture reference remapping for direct temporal mode.
    map_col_to_list0: [[i32; 48]; 2],
    /// `pwt.implicit_weight[ref0][ref1][parity]` (flattened, `(r0*48+r1)*2+p`).
    implicit_weight: Vec<i32>,
    col_parity: i32,
    col_fieldoff: i32,
    /// Rolling 2-MB-row buffer for MVDs, indexed like `mb2br_xy`.
    mvd_table: [Vec<[u8; 2]>; 2],
    /// CABAC arithmetic decoder + context states.
    cabac: cabac::Cabac,
    slice_num: u16,
    deblocking_filter: i32,
    slice_alpha_c0_offset: i32,
    slice_beta_offset: i32,
    qp_thresh: i32,
    // residual coefficient storage: [block index][16 coefficients]
    mb: [i32; 16 * 48],
    mb_luma_dc: [[i32; 16]; 3],
    // per-MB scan tables selected by qscale
    scan: [u8; 16],
    scan8x8: [u8; 64],
    // scratch buffers
    edge_emu_buffer: Vec<Sample>,
    bipred_scratchpad: Vec<Sample>,
    qpel_scratch: Vec<Sample>,
    // data for the current slice header
    sh: SliceHeader,
    // current SPS/PPS of this slice
    sps: Option<std::rc::Rc<Sps>>,
    pps: Option<std::rc::Rc<Pps>>,
    first_slice: bool,
    linesize: usize,
    uvlinesize: usize,
    mb_linesize: usize,
    mb_uvlinesize: usize,
}

impl SliceCtx {
    fn new() -> Self {
        let mut ref_cache = [[0i8; 5 * 8]; 2];
        // ff_h264_slice_context_init: the three unused cache slots that
        // fetch_diagonal_mv can read as the diagonal neighbour are preset to
        // PART_NOT_AVAILABLE and never written again.
        for list in 0..2 {
            ref_cache[list][SCAN8[5] as usize + 1] = PART_NOT_AVAILABLE as i8;
            ref_cache[list][SCAN8[7] as usize + 1] = PART_NOT_AVAILABLE as i8;
            ref_cache[list][SCAN8[13] as usize + 1] = PART_NOT_AVAILABLE as i8;
        }
        Self {
            mv_cache: [[[0; 2]; 5 * 8]; 2],
            ref_cache,
            mvd_cache: [[[0; 2]; 5 * 8]; 2],
            direct_cache: [0; 5 * 8],
            non_zero_count_cache: [0; 15 * 8],
            intra4x4_pred_mode_cache: [0; 5 * 8],
            intra4x4_pred_mode: Vec::new(),
            mb_x: 0,
            mb_y: 0,
            mb_xy: 0,
            resync_mb_x: 0,
            resync_mb_y: 0,
            topleft_mb_xy: -1,
            top_mb_xy: -1,
            topright_mb_xy: -1,
            left_mb_xy: [-1, -1],
            topleft_type: 0,
            top_type: 0,
            topright_type: 0,
            left_type: [0, 0],
            topleft_samples_available: 0xFFFF,
            top_samples_available: 0xFFFF,
            left_samples_available: 0xFFFF,
            topright_samples_available: 0xEEEA,
            left_block: &LEFT_BLOCK,
            topleft_partition: -1,
            neighbor_transform_size: 0,
            mb_skip_run: -1,
            prev_mb_skipped: false,
            next_mb_skipped: false,
            qscale: 0,
            chroma_qp: [0, 0],
            last_qscale_diff: 0,
            cbp: 0,
            left_cbp: 0,
            top_cbp: 0,
            list_count: 0,
            intra16x16_pred_mode: 0,
            chroma_pred_mode: 0,
            sub_mb_type: [0; 4],
            ref2frm: [[0; 64]; 2],
            dist_scale_factor: [0; 32],
            map_col_to_list0: [[0; 48]; 2],
            implicit_weight: vec![0; 48 * 48 * 2],
            col_parity: 0,
            col_fieldoff: 0,
            mvd_table: [Vec::new(), Vec::new()],
            cabac: cabac::Cabac::new(),
            slice_num: 0,
            deblocking_filter: 1,
            slice_alpha_c0_offset: 0,
            slice_beta_offset: 0,
            qp_thresh: 0,
            mb: [0; 16 * 48],
            mb_luma_dc: [[0; 16]; 3],
            scan: [0; 16],
            scan8x8: [0; 64],
            edge_emu_buffer: vec![0; 32 * 32],
            bipred_scratchpad: vec![0; 64 * 32],
            qpel_scratch: vec![0; 32 * 32],
            sh: SliceHeader::default(),
            sps: None,
            pps: None,
            first_slice: false,
            linesize: 0,
            uvlinesize: 0,
            mb_linesize: 0,
            mb_uvlinesize: 0,
        }
    }
}

impl H264Decoder {
    /// Create an empty decoder.
    #[must_use]
    pub fn new() -> Self {
        let mut pool = Vec::with_capacity(H264_MAX_PICTURE_COUNT);
        for _ in 0..H264_MAX_PICTURE_COUNT {
            pool.push(Picture::new());
        }
        Self {
            sps_list: std::array::from_fn(|_| None),
            pps_list: std::array::from_fn(|_| None),
            cur_sps: None,
            cur_pps: None,
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            b_stride: 0,
            pool,
            cur: None,
            cur_idx: 0,
            short_ref: Vec::new(),
            long_ref: [None; 32],
            delayed: [None; H264_MAX_DPB_FRAMES + 2],
            last_pocs: [i32::MIN; H264_MAX_DPB_FRAMES],
            next_outputed_poc: i32::MIN,
            poc: PocCtx::default(),
            mmco_reset: false,
            frame_recovered: false,
            has_b_frames: 0,
            sl: SliceCtx::new(),
            queue: VecDeque::new(),
            pending: Vec::new(),
            flushed: false,
            eof: false,
            par: None,
            nal_ref_idc: 0,
            nal_unit_type: 0,
            is_avc: false,
            nal_length_size: 0,
            current_slice: 0,
            picture_structure: PICT_FRAME,
            droppable: false,
            picture_idr: false,
            frame_num_picture_intra_only: false,
            mmco: [Mmco::default(); 6],
            nb_mmco: 0,
            explicit_ref_marking: false,
            ref_list: [Vec::new(), Vec::new()],
            ref_count: [0, 0],
            list_count: 0,
            default_ref: [RefEntry::default(); 2],
            num_reorder_frames: 0,
            bit_depth: 8,
            chroma_format_idc: 1,
            hsub: 1,
            vsub: 1,
        }
    }

    fn find_free_picture(&self) -> Option<usize> {
        self.pool.iter().position(|p| !p.used)
    }

    fn long_ref_count(&self) -> usize {
        self.long_ref.iter().filter(|l| l.is_some()).count()
    }

    fn free_if_unused(&mut self, idx: usize) {
        if self.pool[idx].reference == 0 {
            self.pool[idx].used = false;
        }
    }

    /// `unreference_pic`: returns true when the picture left the reference set.
    fn unreference_pic(&mut self, idx: usize, refmask: u8) -> bool {
        self.pool[idx].reference &= refmask;
        if self.pool[idx].reference != 0 {
            return false;
        }
        for d in self.delayed.iter().flatten() {
            if *d == idx {
                self.pool[idx].reference = DELAYED_PIC_REF;
                break;
            }
        }
        true
    }

    fn find_short(&self, frame_num: i32) -> Option<usize> {
        for (i, &p) in self.short_ref.iter().enumerate() {
            if self.pool[p].frame_num == frame_num {
                return Some(i);
            }
        }
        None
    }

    fn remove_short_at_index(&mut self, i: usize) {
        self.short_ref.remove(i);
    }

    fn remove_short(&mut self, frame_num: i32, ref_mask: u8) -> Option<usize> {
        if let Some(i) = self.find_short(frame_num) {
            let pic = self.short_ref[i];
            if self.unreference_pic(pic, ref_mask) {
                self.remove_short_at_index(i);
                self.free_if_unused(pic);
            }
            Some(pic)
        } else {
            None
        }
    }

    fn remove_long(&mut self, i: usize, ref_mask: u8) -> Option<usize> {
        let pic = self.long_ref[i]?;
        if self.unreference_pic(pic, ref_mask) {
            self.pool[pic].long_ref = false;
            self.long_ref[i] = None;
            self.free_if_unused(pic);
        }
        Some(pic)
    }

    fn remove_all_refs(&mut self) {
        for i in 0..16 {
            self.remove_long(i, 0);
        }
        for p in std::mem::take(&mut self.short_ref) {
            self.unreference_pic(p, 0);
            self.free_if_unused(p);
        }
        self.default_ref = [RefEntry::default(); 2];
    }

    /// `idr()`: clear all references and POC history.
    fn idr(&mut self) {
        self.remove_all_refs();
        self.poc.prev_frame_num = 0;
        self.poc.prev_frame_num_offset = 0;
        self.poc.prev_poc_msb = 1 << 16;
        self.poc.prev_poc_lsb = -1;
        self.last_pocs = [i32::MIN; H264_MAX_DPB_FRAMES];
    }

    /// `ff_h264_flush_change` (seek/flush).
    fn flush_change(&mut self) {
        self.next_outputed_poc = i32::MIN;
        self.idr();
        self.poc.prev_frame_num = -1;
        if self.cur.is_some() {
            self.pool[self.cur_idx].reference = 0;
            let cur = self.cur_idx;
            for d in self.delayed.iter_mut() {
                if *d == Some(cur) {
                    *d = None;
                }
            }
        }
        self.mmco_reset = true;
        self.current_slice = 0;
        self.frame_recovered = false;
        self.has_b_frames = 0;
    }

    /// `ff_h264_execute_ref_pic_marking` (frames only).
    fn execute_ref_pic_marking(&mut self, mmco_list: &[Mmco], explicit: bool) -> H264Result<()> {
        let cur = self.cur_idx;
        let ref_frame_count = self.cur_sps.as_ref().map(|s| s.ref_frame_count).unwrap_or(0);
        let mut mmcos: Vec<Mmco> = Vec::new();
        if !explicit {
            // generate_sliding_window_mmcos
            if !self.short_ref.is_empty()
                && self.long_ref_count() + self.short_ref.len() >= ref_frame_count.max(0) as usize
            {
                let last = *self.short_ref.last().unwrap();
                mmcos.push(Mmco {
                    opcode: MMCO_SHORT2UNUSED,
                    short_pic_num: self.pool[last].frame_num,
                    long_arg: 0,
                });
            }
        } else {
            mmcos.extend_from_slice(mmco_list);
        }

        let mut current_ref_assigned = false;
        let mut err: H264Result<()> = Ok(());
        for m in &mmcos {
            match m.opcode {
                MMCO_SHORT2UNUSED | MMCO_SHORT2LONG => {
                    let frame_num = m.short_pic_num;
                    if let Some(j) = self.find_short(frame_num) {
                        if m.opcode == MMCO_SHORT2UNUSED {
                            self.remove_short(frame_num, 0);
                        } else {
                            let pic = self.short_ref[j];
                            if self.long_ref[m.long_arg as usize] != Some(pic) {
                                self.remove_long(m.long_arg as usize, 0);
                            }
                            self.remove_short_at_index(j);
                            self.long_ref[m.long_arg as usize] = Some(pic);
                            self.pool[pic].long_ref = true;
                        }
                    } else if m.opcode != MMCO_SHORT2LONG
                        || self.long_ref[m.long_arg as usize].is_none()
                        || self.pool[self.long_ref[m.long_arg as usize].unwrap()].frame_num != frame_num
                    {
                        err = Err(AVERROR_INVALIDDATA);
                    }
                }
                MMCO_LONG2UNUSED => {
                    let j = m.long_arg as usize;
                    self.remove_long(j, 0);
                }
                MMCO_LONG => {
                    let la = m.long_arg as usize;
                    if !self.short_ref.is_empty() && self.short_ref[0] == cur {
                        self.remove_short_at_index(0);
                    }
                    if self.pool[cur].long_ref {
                        for j in 0..32 {
                            if self.long_ref[j] == Some(cur) {
                                self.remove_long(j, 0);
                            }
                        }
                    }
                    if self.long_ref[la] != Some(cur) {
                        self.remove_long(la, 0);
                        self.long_ref[la] = Some(cur);
                        self.pool[cur].long_ref = true;
                    }
                    self.pool[cur].reference |= PICT_FRAME;
                    current_ref_assigned = true;
                }
                MMCO_SET_MAX_LONG => {
                    for j in m.long_arg as usize..16 {
                        self.remove_long(j, 0);
                    }
                }
                MMCO_RESET => {
                    while !self.short_ref.is_empty() {
                        let f = self.pool[self.short_ref[0]].frame_num;
                        self.remove_short(f, 0);
                    }
                    for j in 0..16 {
                        self.remove_long(j, 0);
                    }
                    self.poc.frame_num = 0;
                    self.pool[cur].frame_num = 0;
                    self.mmco_reset = true;
                    self.pool[cur].mmco_reset = true;
                    self.last_pocs = [i32::MIN; H264_MAX_DPB_FRAMES];
                }
                _ => {}
            }
        }

        if !current_ref_assigned {
            if !self.short_ref.is_empty() && self.short_ref[0] == cur {
                self.pool[cur].reference |= PICT_FRAME;
            } else if self.pool[cur].long_ref {
                err = Err(AVERROR_INVALIDDATA);
            } else {
                let f = self.pool[cur].frame_num;
                self.remove_short(f, 0);
                self.short_ref.insert(0, cur);
                self.pool[cur].reference |= PICT_FRAME;
            }
        }

        if self.long_ref_count() + self.short_ref.len() > ref_frame_count.max(1) as usize {
            err = Err(AVERROR_INVALIDDATA);
            if self.long_ref_count() > 0 && self.short_ref.is_empty() {
                if let Some(i) = (0..16).find(|&i| self.long_ref[i].is_some()) {
                    self.remove_long(i, 0);
                }
            } else if !self.short_ref.is_empty() {
                let pic = *self.short_ref.last().unwrap();
                let f = self.pool[pic].frame_num;
                self.remove_short(f, 0);
            }
        }

        let cur_frame_num = self.pool[cur].frame_num;
        let log2_max_frame_num = self.cur_sps.as_ref().map(|s| s.log2_max_frame_num).unwrap_or(4);
        let invalid: Vec<i32> = self
            .short_ref
            .iter()
            .filter(|&&p| self.pool[p].invalid_gap)
            .map(|&p| self.pool[p].frame_num)
            .collect();
        for f in invalid {
            let d = ((cur_frame_num - f) as u32 & ((1u32 << log2_max_frame_num) - 1)) as i32;
            if d > ref_frame_count {
                self.remove_short(f, 0);
            }
        }
        err
    }

    /// `h264_select_output_frame` (h264_slice.c), including the delayed
    /// picture queue that drives display order.
    fn select_output_frame(&mut self) {
        let cur = self.cur_idx;
        self.pool[cur].mmco_reset = self.mmco_reset;
        self.mmco_reset = false;

        let bitstream_restriction = self
            .cur_sps
            .as_ref()
            .map(|s| s.vui.bitstream_restriction_flag)
            .unwrap_or(false);
        if bitstream_restriction {
            self.has_b_frames = self.has_b_frames.max(self.num_reorder_frames);
        }

        let poc = self.pool[cur].poc;
        let mut i = 0usize;
        loop {
            if i == H264_MAX_DPB_FRAMES || poc < self.last_pocs[i] {
                if i > 0 {
                    self.last_pocs[i - 1] = poc;
                }
                break;
            } else if i > 0 {
                self.last_pocs[i - 1] = self.last_pocs[i];
            }
            i += 1;
        }
        let mut out_of_order = H264_MAX_DPB_FRAMES - i;
        let pict_type_b = self.pool[cur].pict_type == AV_PICTURE_TYPE_B;
        if pict_type_b
            || (self.last_pocs[H264_MAX_DPB_FRAMES - 2] > i32::MIN
                && self.last_pocs[H264_MAX_DPB_FRAMES - 1] as i64
                    - self.last_pocs[H264_MAX_DPB_FRAMES - 2] as i64
                    > 2)
        {
            out_of_order = out_of_order.max(1);
        }
        if out_of_order == H264_MAX_DPB_FRAMES {
            for j in 1..H264_MAX_DPB_FRAMES {
                self.last_pocs[j] = i32::MIN;
            }
            self.last_pocs[0] = poc;
            self.pool[cur].mmco_reset = true;
        } else if self.has_b_frames < out_of_order as i32 && !bitstream_restriction {
            self.has_b_frames = out_of_order as i32;
        }

        let mut pics = 0usize;
        while self.delayed[pics].is_some() {
            pics += 1;
        }
        self.delayed[pics] = Some(cur);
        pics += 1;
        if self.pool[cur].reference == 0 {
            self.pool[cur].reference = DELAYED_PIC_REF;
        }

        let mut out = self.delayed[0].unwrap();
        let mut out_idx = 0usize;
        let mut i = 1usize;
        while let Some(d) = self.delayed[i] {
            if self.pool[d].key_frame || self.pool[d].mmco_reset {
                break;
            }
            if self.pool[d].poc < self.pool[out].poc {
                out = d;
                out_idx = i;
            }
            i += 1;
        }

        if self.has_b_frames == 0
            && (self.pool[self.delayed[0].unwrap()].key_frame
                || self.pool[self.delayed[0].unwrap()].mmco_reset)
        {
            self.next_outputed_poc = i32::MIN;
        }
        let ooo = self.pool[out].poc < self.next_outputed_poc;
        if ooo || pics > self.has_b_frames as usize {
            self.pool[out].reference &= !DELAYED_PIC_REF;
            let mut j = out_idx;
            while self.delayed[j].is_some() {
                self.delayed[j] = self.delayed[j + 1];
                j += 1;
            }
        }
        if !ooo && pics > self.has_b_frames as usize {
            // h->next_output_pic = out
            if out_idx == 0
                && self.delayed[0].is_some()
                && (self.pool[self.delayed[0].unwrap()].key_frame
                    || self.pool[self.delayed[0].unwrap()].mmco_reset)
            {
                self.next_outputed_poc = i32::MIN;
            } else {
                self.next_outputed_poc = self.pool[out].poc;
            }
            self.frame_recovered |= self.pool[out].recovered;
            self.output_picture(out);
        }
    }

    /// `output_frame` + `finalize_frame`: convert a DPB picture into an
    /// `AVFrame` (cropped to the display size) and queue it.
    fn output_picture(&mut self, idx: usize) {
        let pic = &self.pool[idx];
        let [crop_l, crop_t, crop_r, crop_b] = pic.crop;
        let w = pic.width.saturating_sub(crop_l + crop_r);
        let h = pic.height.saturating_sub(crop_t + crop_b);
        let bd = self.bit_depth;
        let (hsub, vsub) = (self.hsub, self.vsub);
        let mut frame = AVFrame::new();
        frame.width = w as i32;
        frame.height = h as i32;
        frame.format = pixel_format(bd, self.chroma_format_idc);
        frame.pts = rustmpeg_util::AV_NOPTS_VALUE;
        frame.time_base = rustmpeg_util::AVRational::new(1, 25);
        let cw = w >> hsub;
        let ch = h >> vsub;
        let bytes = if bd == 8 { 1 } else { 2 };
        let mut planes: [Vec<u8>; 3] = [
            vec![0u8; w * h * bytes],
            vec![0u8; cw * ch * bytes],
            vec![0u8; cw * ch * bytes],
        ];
        for p in 0..3 {
            let (pw, ph, hs, vs) = if p == 0 { (w, h, 0, 0) } else { (cw, ch, hsub, vsub) };
            for y in 0..ph {
                for x in 0..pw {
                    let v = pic.planes[p]
                        .get(((crop_l >> hs) + x) as isize, ((crop_t >> vs) + y) as isize);
                    if bd == 8 {
                        planes[p][y * pw + x] = v as u8;
                    } else {
                        let o = (y * pw + x) * 2;
                        planes[p][o..o + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        frame.linesize[0] = (w * bytes) as i32;
        frame.linesize[1] = (cw * bytes) as i32;
        frame.linesize[2] = (cw * bytes) as i32;
        for (i, p) in planes.iter().enumerate() {
            frame.buf[i] = Some(AVBuffer::from_bytes(p));
        }
        self.queue.push_back(frame);
    }

    /// `ff_h264_init_poc` (h264_parse.c).
    fn init_poc(&mut self, nal_ref_idc: u8) -> H264Result<()> {
        let sps = self.cur_sps.as_ref().ok_or(AVERROR_INVALIDDATA)?.clone();
        let pc = &mut self.poc;
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        pc.frame_num_offset = pc.prev_frame_num_offset;
        if pc.frame_num < pc.prev_frame_num {
            pc.frame_num_offset += max_frame_num;
        }
        let mut field_poc = [0i32; 2];
        if sps.poc_type == 0 {
            let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
            if pc.prev_poc_lsb < 0 {
                pc.prev_poc_lsb = pc.poc_lsb;
            }
            if pc.poc_lsb < pc.prev_poc_lsb && pc.prev_poc_lsb - pc.poc_lsb >= max_poc_lsb / 2 {
                pc.poc_msb = pc.prev_poc_msb + max_poc_lsb;
            } else if pc.poc_lsb > pc.prev_poc_lsb && pc.prev_poc_lsb - pc.poc_lsb < -max_poc_lsb / 2 {
                pc.poc_msb = pc.prev_poc_msb - max_poc_lsb;
            } else {
                pc.poc_msb = pc.prev_poc_msb;
            }
            field_poc[0] = pc.poc_msb + pc.poc_lsb;
            field_poc[1] = field_poc[0] + pc.delta_poc_bottom;
        } else if sps.poc_type == 1 {
            let mut abs_frame_num = if sps.poc_cycle_length != 0 {
                pc.frame_num_offset + pc.frame_num
            } else {
                0
            };
            if nal_ref_idc == 0 && abs_frame_num > 0 {
                abs_frame_num -= 1;
            }
            let mut expected_delta_per_poc_cycle = 0i64;
            for i in 0..sps.poc_cycle_length as usize {
                expected_delta_per_poc_cycle += sps.offset_for_ref_frame[i] as i64;
            }
            let mut expectedpoc = 0i64;
            if abs_frame_num > 0 {
                let poc_cycle_cnt = (abs_frame_num - 1) / sps.poc_cycle_length;
                let frame_num_in_poc_cycle = (abs_frame_num - 1) % sps.poc_cycle_length;
                expectedpoc = poc_cycle_cnt as i64 * expected_delta_per_poc_cycle;
                for i in 0..=frame_num_in_poc_cycle as usize {
                    expectedpoc += sps.offset_for_ref_frame[i] as i64;
                }
            }
            if nal_ref_idc == 0 {
                expectedpoc += sps.offset_for_non_ref_pic as i64;
            }
            if expectedpoc + pc.delta_poc[0] as i64 != (expectedpoc + pc.delta_poc[0] as i64) as i32 as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            field_poc[0] = (expectedpoc + pc.delta_poc[0] as i64) as i32;
            field_poc[1] = field_poc[0] + sps.offset_for_top_to_bottom_field + pc.delta_poc[1];
        } else {
            let mut poc = 2 * (pc.frame_num_offset + pc.frame_num);
            if nal_ref_idc == 0 {
                poc -= 1;
            }
            field_poc[0] = poc;
            field_poc[1] = poc;
        }
        let poc = field_poc[0].min(field_poc[1]);
        if let Some(c) = self.cur.as_mut() {
            c.field_poc = field_poc;
            c.poc = poc;
        }
        Ok(())
    }

    /// `h264_frame_start` (h264_slice.c): allocate the current picture.
    fn frame_start(&mut self) -> H264Result<()> {
        let idx = self.find_free_picture().ok_or(AVERROR_INVALIDDATA)?;
        self.pool[idx].used = true;
        let (w, h, mbw, mbh) = (self.width, self.height, self.mb_width, self.mb_height);
        let mut pic = std::mem::replace(&mut self.pool[idx], Picture::new());
        pic.alloc(w, h, mbw, mbh);
        pic.used = true;
        pic.frame_num = self.poc.frame_num;
        pic.pict_type = self.sl.sh.slice_type;
        pic.reference = 0;
        if let Some(s) = self.cur_sps.as_ref() {
            pic.crop = [
                s.crop_left.max(0) as usize,
                s.crop_top.max(0) as usize,
                s.crop_right.max(0) as usize,
                s.crop_bottom.max(0) as usize,
            ];
        }
        self.cur = Some(pic);
        self.cur_idx = idx;
        Ok(())
    }
}

// ===========================================================================
// Slice header parsing (h264_slice.c h264_slice_header_parse)
// ===========================================================================

impl H264Decoder {
    /// `ff_h264_parse_ref_count` (h264_parse.c).
    fn parse_ref_count(
        gb: &mut BitReader,
        pps: &Pps,
        slice_type_nos: i32,
        picture_structure: u8,
    ) -> H264Result<([i32; 2], i32)> {
        let mut ref_count = [pps.ref_count[0], pps.ref_count[1]];
        let list_count;
        if slice_type_nos != AV_PICTURE_TYPE_I {
            let max0 = if picture_structure == PICT_FRAME { 15 } else { 31 };
            let max1 = max0;
            let num_ref_idx_active_override_flag = gb.get_bits1();
            if num_ref_idx_active_override_flag != 0 {
                ref_count[0] = gb.ue_u32() as i32 + 1;
                if slice_type_nos == AV_PICTURE_TYPE_B {
                    ref_count[1] = gb.ue_u32() as i32 + 1;
                } else {
                    ref_count[1] = 1;
                }
            }
            list_count = if slice_type_nos == AV_PICTURE_TYPE_B { 2 } else { 1 };
            if ref_count[0] - 1 > max0 || (list_count == 2 && ref_count[1] - 1 > max1) {
                return Err(AVERROR_INVALIDDATA);
            } else if ref_count[1] - 1 > max1 {
                ref_count[1] = 0;
            }
        } else {
            list_count = 0;
            ref_count = [0, 0];
        }
        Ok((ref_count, list_count))
    }

    /// `ff_h264_decode_ref_pic_list_reordering` (h264_refs.c).
    fn parse_ref_pic_list_reordering(
        gb: &mut BitReader,
        sh: &mut SliceHeader,
    ) -> H264Result<()> {
        for list in 0..sh.list_count as usize {
            if gb.get_bits1() == 0 {
                continue;
            }
            let mut index = 0usize;
            loop {
                let op = gb.ue31();
                if op == 3 {
                    break;
                }
                if index >= sh.ref_count[list] as usize {
                    return Err(AVERROR_INVALIDDATA);
                } else if op > 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let val = gb.ue_long();
                sh.ref_mods[list].push((op, val));
                index += 1;
            }
        }
        Ok(())
    }

    /// `ff_h264_pred_weight_table` (h264_parse.c).
    fn parse_weight_table(gb: &mut BitReader, sps: &Sps, sh: &mut SliceHeader) -> H264Result<()> {
        sh.use_weight = 0;
        sh.use_weight_chroma = 0;
        sh.luma_log2_weight_denom = gb.ue31() as i32;
        if sh.luma_log2_weight_denom > 7 {
            sh.luma_log2_weight_denom = 0;
        }
        let luma_def = 1 << sh.luma_log2_weight_denom;
        let mut chroma_def = 0;
        if sps.chroma_format_idc != 0 {
            sh.chroma_log2_weight_denom = gb.ue31() as i32;
            if sh.chroma_log2_weight_denom > 7 {
                sh.chroma_log2_weight_denom = 0;
            }
            chroma_def = 1 << sh.chroma_log2_weight_denom;
        }
        for list in 0..2 {
            sh.luma_weight_flag[list] = 0;
            sh.chroma_weight_flag[list] = 0;
            for i in 0..sh.ref_count[list].max(0) as usize {
                let luma_weight_flag = gb.get_bits1();
                if luma_weight_flag != 0 {
                    sh.luma_weight[i][list][0] = gb.se();
                    sh.luma_weight[i][list][1] = gb.se();
                    if !(-128..=127).contains(&sh.luma_weight[i][list][0])
                        || !(-128..=127).contains(&sh.luma_weight[i][list][1])
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if sh.luma_weight[i][list][0] != luma_def || sh.luma_weight[i][list][1] != 0 {
                        sh.use_weight = 1;
                        sh.luma_weight_flag[list] = 1;
                    }
                } else {
                    sh.luma_weight[i][list][0] = luma_def;
                    sh.luma_weight[i][list][1] = 0;
                }
                if sps.chroma_format_idc != 0 {
                    let chroma_weight_flag = gb.get_bits1();
                    if chroma_weight_flag != 0 {
                        for j in 0..2 {
                            sh.chroma_weight[i][list][j][0] = gb.se();
                            sh.chroma_weight[i][list][j][1] = gb.se();
                            if !(-128..=127).contains(&sh.chroma_weight[i][list][j][0])
                                || !(-128..=127).contains(&sh.chroma_weight[i][list][j][1])
                            {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            if sh.chroma_weight[i][list][j][0] != chroma_def
                                || sh.chroma_weight[i][list][j][1] != 0
                            {
                                sh.use_weight_chroma = 1;
                                sh.chroma_weight_flag[list] = 1;
                            }
                        }
                    } else {
                        for j in 0..2 {
                            sh.chroma_weight[i][list][j][0] = chroma_def;
                            sh.chroma_weight[i][list][j][1] = 0;
                        }
                    }
                }
                if sh.picture_structure == PICT_FRAME {
                    let (a, b) = (16 + 2 * i, 16 + 2 * i + 1);
                    sh.luma_weight[a][list] = sh.luma_weight[i][list];
                    sh.luma_weight[b][list] = sh.luma_weight[i][list];
                    if sps.chroma_format_idc != 0 {
                        for j in 0..2 {
                            sh.chroma_weight[a][list][j] = sh.chroma_weight[i][list][j];
                            sh.chroma_weight[b][list][j] = sh.chroma_weight[i][list][j];
                        }
                    }
                }
            }
            if sh.slice_type_nos != AV_PICTURE_TYPE_B {
                break;
            }
        }
        sh.use_weight = i32::from(sh.use_weight != 0 || sh.use_weight_chroma != 0);
        Ok(())
    }

    /// `ff_h264_decode_ref_pic_marking` (h264_refs.c).
    fn parse_ref_pic_marking(
        gb: &mut BitReader,
        sh: &mut SliceHeader,
    ) -> H264Result<()> {
        let mut nb_mmco = 0usize;
        if sh.nal_type == H264_NAL_IDR_SLICE {
            gb.skip_bits1(); // no_output_of_prior_pics / broken_link in this branch
            if gb.get_bits1() != 0 {
                sh.mmco[0] = Mmco { opcode: MMCO_LONG, short_pic_num: 0, long_arg: 0 };
                nb_mmco = 1;
            }
            sh.explicit_ref_marking = true;
        } else {
            sh.explicit_ref_marking = gb.get_bits1() != 0;
            if sh.explicit_ref_marking {
                let mut i = 0usize;
                while i < sh.mmco.len() {
                    let opcode = gb.ue31();
                    sh.mmco[i].opcode = opcode;
                    if opcode == MMCO_SHORT2UNUSED || opcode == MMCO_SHORT2LONG {
                        sh.mmco[i].short_pic_num = ((sh.curr_pic_num - gb.ue_long() as i32 - 1)
                            & (sh.max_pic_num - 1))
                            as i32;
                    }
                    if opcode == MMCO_SHORT2LONG
                        || opcode == MMCO_LONG2UNUSED
                        || opcode == MMCO_LONG
                        || opcode == MMCO_SET_MAX_LONG
                    {
                        let long_arg = gb.ue31();
                        if long_arg >= 32
                            || (long_arg >= 16
                                && !(opcode == MMCO_SET_MAX_LONG && long_arg == 16)
                                && !(opcode == MMCO_LONG2UNUSED && sh.picture_structure != PICT_FRAME))
                        {
                            sh.nb_mmco = i;
                            return Err(AVERROR_INVALIDDATA);
                        }
                        sh.mmco[i].long_arg = long_arg as i32;
                    }
                    if opcode > MMCO_LONG {
                        sh.nb_mmco = i;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if opcode == MMCO_END {
                        break;
                    }
                    i += 1;
                }
                nb_mmco = i;
            }
        }
        sh.nb_mmco = nb_mmco;
        Ok(())
    }

    /// `h264_slice_header_parse` (h264_slice.c).
    fn parse_slice_header(
        &mut self,
        gb: &mut BitReader,
        nal: &Nal,
        first_slice: bool,
    ) -> H264Result<SliceHeader> {
        let mut sh = SliceHeader::default();
        sh.nal_ref_idc = nal.ref_idc;
        sh.nal_type = nal.typ;
        sh.is_idr = nal.typ == H264_NAL_IDR_SLICE;

        sh.first_mb_addr = gb.ue_long() as usize;
        let mut slice_type = gb.ue31();
        if slice_type > 9 {
            return Err(AVERROR_INVALIDDATA);
        }
        if slice_type > 4 {
            slice_type -= 5;
            sh.slice_type_fixed = true;
        }
        slice_type = GOLOMB_TO_PICT_TYPE[slice_type as usize] as u32;
        sh.slice_type = slice_type as i32;
        sh.slice_type_nos = (slice_type as i32) & 3;

        if nal.typ == H264_NAL_IDR_SLICE && sh.slice_type_nos != AV_PICTURE_TYPE_I {
            return Err(AVERROR_INVALIDDATA);
        }

        sh.pps_id = gb.ue_u32();
        if sh.pps_id >= MAX_PPS_COUNT as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pps = self.pps_list[sh.pps_id as usize]
            .clone()
            .ok_or(AVERROR_INVALIDDATA)?;
        let sps = self
            .sps_list
            .get(pps.sps_id.max(0) as usize)
            .and_then(|s| s.clone())
            .ok_or(AVERROR_INVALIDDATA)?;

        sh.frame_num = gb.get_bits(sps.log2_max_frame_num as u32) as i32;
        if !first_slice && self.poc.frame_num != sh.frame_num {
            return Err(AVERROR_INVALIDDATA);
        }

        if sps.frame_mbs_only_flag {
            sh.picture_structure = PICT_FRAME;
        } else {
            let field_pic_flag = gb.get_bits1();
            if field_pic_flag != 0 {
                let bottom_field_flag = gb.get_bits1();
                sh.picture_structure = if bottom_field_flag != 0 {
                    PICT_BOTTOM_FIELD
                } else {
                    PICT_TOP_FIELD
                };
            } else {
                sh.picture_structure = PICT_FRAME;
            }
        }
        sh.mb_field_decoding_flag = sh.picture_structure != PICT_FRAME;

        if sh.picture_structure == PICT_FRAME {
            sh.curr_pic_num = sh.frame_num;
            sh.max_pic_num = 1 << sps.log2_max_frame_num;
        } else {
            sh.curr_pic_num = 2 * sh.frame_num + 1;
            sh.max_pic_num = 1 << (sps.log2_max_frame_num + 1);
        }

        if nal.typ == H264_NAL_IDR_SLICE {
            let idr_pic_id = gb.ue_long();
            if idr_pic_id < 65536 {
                sh.idr_pic_id = idr_pic_id;
            }
        }

        sh.poc_lsb = 0;
        sh.delta_poc_bottom = 0;
        if sps.poc_type == 0 {
            sh.poc_lsb = gb.get_bits(sps.log2_max_poc_lsb as u32) as i32;
            if pps.pic_order_present && sh.picture_structure == PICT_FRAME {
                sh.delta_poc_bottom = gb.se();
            }
        }
        sh.delta_poc = [0, 0];
        if sps.poc_type == 1 && !sps.delta_pic_order_always_zero_flag {
            sh.delta_poc[0] = gb.se();
            if pps.pic_order_present && sh.picture_structure == PICT_FRAME {
                sh.delta_poc[1] = gb.se();
            }
        }

        sh.redundant_pic_count = 0;
        if pps.redundant_pic_cnt_present {
            sh.redundant_pic_count = gb.ue_u32();
        }

        if sh.slice_type_nos == AV_PICTURE_TYPE_B {
            sh.direct_spatial_mv_pred = gb.get_bits1() != 0;
        }

        let (ref_count, list_count) =
            Self::parse_ref_count(gb, &pps, sh.slice_type_nos, sh.picture_structure)?;
        sh.ref_count = ref_count;
        sh.list_count = list_count;

        if sh.slice_type_nos != AV_PICTURE_TYPE_I {
            Self::parse_ref_pic_list_reordering(gb, &mut sh)?;
        }

        sh.use_weight = 0;
        if (pps.weighted_pred && sh.slice_type_nos == AV_PICTURE_TYPE_P)
            || (pps.weighted_bipred_idc == 1 && sh.slice_type_nos == AV_PICTURE_TYPE_B)
        {
            Self::parse_weight_table(gb, &sps, &mut sh)?;
        }

        sh.explicit_ref_marking = false;
        if nal.ref_idc != 0 {
            if let Err(e) = Self::parse_ref_pic_marking(gb, &mut sh) {
                // err_recognition default: not EXPLODE, so the error is
                // tolerated (the mmco list may be partial).
                if sh.nb_mmco == 0 && e == AVERROR_INVALIDDATA {
                    // Keep parsing like C does (it only errors with EXPLODE).
                }
            }
        }

        if sh.slice_type_nos != AV_PICTURE_TYPE_I && pps.cabac {
            let tmp = gb.ue31();
            if tmp > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            sh.cabac_init_idc = tmp;
        }

        self.sl.last_qscale_diff = 0;
        let tmp = (pps.init_qp as u32).wrapping_add(gb.se() as u32);
        if tmp > 51 + 6 * (sps.bit_depth_luma - 8) as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        sh.qscale = tmp as i32;
        sh.chroma_qp[0] = pps.chroma_qp(0, sh.qscale);
        sh.chroma_qp[1] = pps.chroma_qp(1, sh.qscale);
        if sh.slice_type == AV_PICTURE_TYPE_SP {
            gb.get_bits1();
        }
        if sh.slice_type == AV_PICTURE_TYPE_SP || sh.slice_type == AV_PICTURE_TYPE_SI {
            gb.se();
        }

        sh.deblocking_filter = 1;
        sh.slice_alpha_c0_offset = 0;
        sh.slice_beta_offset = 0;
        if pps.deblocking_filter_parameters_present {
            let tmp = gb.ue31();
            if tmp > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            sh.deblocking_filter = tmp as i32;
            if sh.deblocking_filter < 2 {
                sh.deblocking_filter ^= 1;
            }
            if sh.deblocking_filter != 0 {
                let a = gb.se();
                let b = gb.se();
                if !(-6..=6).contains(&a) || !(-6..=6).contains(&b) {
                    return Err(AVERROR_INVALIDDATA);
                }
                sh.slice_alpha_c0_offset = a * 2;
                sh.slice_beta_offset = b * 2;
            }
        }

        self.cur_pps = Some(pps.clone());
        self.cur_sps = Some(sps.clone());
        self.num_reorder_frames = sps.vui.num_reorder_frames;
        // st->gb is advanced past the header by the caller.
        self.sl.pps = Some(pps);
        self.sl.sps = Some(sps);
        Ok(sh)
    }
}

// ===========================================================================
// Picture setup: field start/end, reference list construction
// ===========================================================================

impl H264Decoder {
    /// `h264_init_ps` (h264_slice.c), reduced: adopt the current SPS/PPS
    /// and (re)allocate geometry-dependent state.
    fn init_ps(&mut self) -> H264Result<()> {
        let sps = self.cur_sps.clone().ok_or(AVERROR_INVALIDDATA)?;
        self.bit_depth = sps.bit_depth_luma as u32;
        self.chroma_format_idc = sps.chroma_format_idc;
        if sps.chroma_format_idc != 1 {
            // Only 4:2:0 is implemented; monochrome/4:2:2/4:4:4 are not.
            return Err(AVERROR_PATCHWELCOME);
        }
        self.hsub = usize::from(sps.chroma_format_idc == 1 || sps.chroma_format_idc == 2);
        self.vsub = usize::from(sps.chroma_format_idc == 1);
        let mbw = sps.mb_width as usize;
        let mbh = sps.mb_height as usize;
        if mbw != self.mb_width || mbh != self.mb_height {
            self.mb_width = mbw;
            self.mb_height = mbh;
            self.mb_stride = mbw + 1;
            self.b_stride = mbw * 4;
            self.width = 16 * mbw;
            self.height = 16 * mbh;
            self.sl.intra4x4_pred_mode = vec![0i8; 2 * self.mb_stride * 8];
            for l in 0..2 {
                self.sl.mvd_table[l] = vec![[0u8; 2]; 16 * self.mb_stride];
            }
        }
        Ok(())
    }

    /// Move the current picture back into its pool slot.
    fn cur_to_pool(&mut self) {
        if let Some(p) = self.cur.take() {
            self.pool[self.cur_idx] = p;
        }
    }

    /// Finish the picture currently being decoded (`ff_h264_field_end`
    /// plus output selection).
    fn finish_picture(&mut self) {
        if self.current_slice == 0 {
            return;
        }
        self.deblock_picture();
        self.cur_to_pool();
        if !self.droppable {
            let sh = self.sl.sh.clone();
            let list: Vec<Mmco> = sh.mmco[..sh.nb_mmco.min(sh.mmco.len())].to_vec();
            let _ = self.execute_ref_pic_marking(&list, sh.explicit_ref_marking);
            self.poc.prev_poc_msb = self.poc.poc_msb;
            self.poc.prev_poc_lsb = self.poc.poc_lsb;
        }
        self.poc.prev_frame_num_offset = self.poc.frame_num_offset;
        self.poc.prev_frame_num = self.poc.frame_num;
        self.current_slice = 0;
        self.select_output_frame();
        self.free_if_unused(self.cur_idx);
    }

    /// Create a "gap" picture for a missing frame_num (`h264_field_start`
    /// gap loop). The picture duplicates the most recent reference (or is
    /// grey) and takes part in reference marking.
    fn fill_frame_num_gap(&mut self) -> H264Result<()> {
        let sps = self.cur_sps.clone().ok_or(AVERROR_INVALIDDATA)?;
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        let prev = self.short_ref.first().copied();
        self.frame_start()?;
        let idx = self.cur_idx;
        self.pool[idx].frame_num = (self.poc.prev_frame_num + 1) % max_frame_num;
        self.pool[idx].invalid_gap = !sps.gaps_in_frame_num_allowed_flag;
        if let Some(prev_idx) = prev {
            // Copy the previous reference's planes (FFmpeg duplicates the
            // frame buffer) and set a POC one display step ahead.
            let (pw, ph) = (self.pool[prev_idx].planes[0].stride, self.pool[prev_idx].planes[0].data.len());
            let src: Vec<Sample> = std::mem::take(&mut self.pool[prev_idx].planes[0].data);
            self.pool[idx].planes[0].data = if self.pool[idx].planes[0].data.len() == src.len() {
                src
            } else {
                let mut v = vec![0 as Sample; ph];
                let n = v.len().min(pw);
                v[..n].copy_from_slice(&src[..n]);
                v
            };
            for p in 1..3 {
                let src: Vec<Sample> = std::mem::take(&mut self.pool[prev_idx].planes[p].data);
                self.pool[idx].planes[p].data = src;
            }
            // Restore the source picture's planes (they were moved out).
            for p in 0..3 {
                self.pool[prev_idx].planes[p] = Plane::new(
                    self.pool[prev_idx].width >> if p > 0 { 1 } else { 0 },
                    self.pool[prev_idx].height >> if p > 0 { 1 } else { 0 },
                );
            }
            self.pool[idx].poc = self.pool[prev_idx].poc + 2;
            self.pool[idx].field_poc = [self.pool[idx].poc; 2];
        } else {
            for p in 0..3 {
                self.pool[idx].planes[p].fill(if p == 0 { 0 } else { 1 << (self.bit_depth - 1) });
            }
            self.pool[idx].poc = 0;
        }
        let mut pic = self.cur.take().unwrap();
        pic.used = true;
        self.pool[idx] = pic;
        self.cur_idx = idx;
        let _ = self.execute_ref_pic_marking(&[], false)?;
        self.poc.prev_frame_num = self.pool[idx].frame_num;
        Ok(())
    }

    /// `h264_field_start` (h264_slice.c) for frame pictures.
    fn field_start(&mut self, sh: &SliceHeader) -> H264Result<()> {
        self.init_ps()?;
        let sps = self.cur_sps.clone().ok_or(AVERROR_INVALIDDATA)?;
        if sps.vui.bitstream_restriction_flag && self.has_b_frames < sps.vui.num_reorder_frames {
            self.has_b_frames = sps.vui.num_reorder_frames;
        }
        self.droppable = sh.nal_ref_idc == 0;
        self.picture_structure = sh.picture_structure;
        self.poc.frame_num = sh.frame_num;
        self.poc.poc_lsb = sh.poc_lsb;
        self.poc.delta_poc_bottom = sh.delta_poc_bottom;
        self.poc.delta_poc = sh.delta_poc;

        // Shorten frame num gaps.
        if self.poc.frame_num != self.poc.prev_frame_num {
            let max_frame_num = 1i32 << sps.log2_max_frame_num;
            let mut unwrap_prev = self.poc.prev_frame_num;
            if unwrap_prev > self.poc.frame_num {
                unwrap_prev -= max_frame_num;
            }
            if (self.poc.frame_num - unwrap_prev) > sps.ref_frame_count {
                let mut u = (self.poc.frame_num - sps.ref_frame_count) - 1;
                if u < 0 {
                    u += max_frame_num;
                }
                self.poc.prev_frame_num = u;
            }
        }

        while self.poc.frame_num != self.poc.prev_frame_num
            && self.poc.frame_num != (self.poc.prev_frame_num + 1) % (1 << sps.log2_max_frame_num)
        {
            if !sps.gaps_in_frame_num_allowed_flag {
                self.last_pocs = [i32::MIN; H264_MAX_DPB_FRAMES];
            }
            self.fill_frame_num_gap()?;
        }

        self.frame_start()?;
        self.init_poc(sh.nal_ref_idc)?;
        self.picture_idr = sh.is_idr;
        if sh.is_idr {
            self.pool[self.cur_idx].recovered = true;
            self.frame_recovered = true;
        }
        self.pool[self.cur_idx].recovered |= self.frame_recovered;
        self.pool[self.cur_idx].key_frame = sh.is_idr;
        Ok(())
    }

    /// `h264_slice_init` (h264_slice.c): start a slice.
    fn slice_init(&mut self) -> H264Result<()> {
        let (mbw, mbh) = (self.mb_width, self.mb_height);
        let first_mb_addr = self.sl.sh.first_mb_addr;
        if first_mb_addr >= mbw * mbh {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sl.resync_mb_x = first_mb_addr % mbw;
        self.sl.resync_mb_y = first_mb_addr / mbw;
        self.sl.mb_x = self.sl.resync_mb_x;
        self.sl.mb_y = self.sl.resync_mb_y;

        self.build_ref_list()?;
        let pps = self.cur_pps.clone().unwrap();
        if pps.weighted_bipred_idc == 2 && self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
            self.implicit_weight_table();
        }
        if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B && !self.sl.sh.direct_spatial_mv_pred {
            self.direct_dist_scale_factor();
        }
        self.direct_ref_list_init();

        self.sl.qp_thresh = 15
            - self.sl.slice_alpha_c0_offset.min(self.sl.slice_beta_offset)
            - {
                let pps = self.cur_pps.clone().unwrap();
                0.max(pps.chroma_qp_index_offset[0]).max(pps.chroma_qp_index_offset[1])
            }
            + 6 * (self.cur_sps.as_ref().unwrap().bit_depth_luma - 8);

        self.sl.list_count = self.list_count;
        self.current_slice = self.current_slice.wrapping_add(1);
        self.sl.slice_num = self.current_slice;

        // ref2frm (stored per picture for the loop filter).
        for list in 0..self.list_count as usize {
            let mut id_list = [60i32; 16];
            for i in 0..16 {
                if i < self.ref_count[list] as usize {
                    if let Some(p) = self.ref_list[list][i].parent {
                        if let Some(k) = self.short_ref.iter().position(|&q| q == p) {
                            id_list[i] = k as i32;
                        } else if let Some(k) = self.long_ref.iter().position(|&q| q == Some(p)) {
                            id_list[i] = self.short_ref.len() as i32 + k as i32;
                        }
                    }
                }
            }
            self.sl.ref2frm[list][0] = -1;
            self.sl.ref2frm[list][1] = -1;
            for i in 0..16 {
                self.sl.ref2frm[list][i + 2] =
                    4 * id_list[i] + (self.ref_list[list][i].reference & 3) as i32;
            }
            self.sl.ref2frm[list][18] = -1;
            self.sl.ref2frm[list][19] = -1;
        }
        let sn = (self.sl.slice_num as usize) - 1;
        if let Some(c) = self.cur.as_mut() {
            if c.ref2frm.len() <= sn {
                c.ref2frm.resize(sn + 1, [[0; 64]; 2]);
            }
            c.ref2frm[sn] = self.sl.ref2frm;
            c.ref_count = self.ref_count;
        }
        Ok(())
    }

    /// `h264_initialise_ref_list` + `ff_h264_build_ref_list` (frames only).
    fn build_ref_list(&mut self) -> H264Result<()> {
        let sh = self.sl.sh.clone();
        let mut lens = [0usize; 2];
        if sh.slice_type_nos == AV_PICTURE_TYPE_B {
            let cur_poc = self.cur.as_ref().map(|c| c.poc).unwrap_or(0);
            for list in 0..2usize {
                let mut sorted: Vec<usize> = Vec::new();
                self.add_sorted(&mut sorted, cur_poc, 1 ^ list as i32);
                self.add_sorted(&mut sorted, cur_poc, list as i32);
                let mut out: Vec<RefEntry> = Vec::new();
                self.build_def_list(&mut out, &sorted, PICT_FRAME, false);
                let long: Vec<usize> = (0..16).filter_map(|i| self.long_ref[i]).collect();
                self.build_def_list(&mut out, &long, PICT_FRAME, true);
                lens[list] = out.len();
                out.resize(32, RefEntry::default());
                self.ref_list[list] = out;
            }
            if lens[0] == lens[1] && lens[1] > 1 {
                let same = (0..lens[0]).all(|i| {
                    self.ref_list[0][i].parent.is_some()
                        && self.ref_list[0][i].parent == self.ref_list[1][i].parent
                });
                if same {
                    self.ref_list[1].swap(0, 1);
                }
            }
        } else {
            // initialise list 0: short-term refs (most recent first), then long.
            let mut list0: Vec<RefEntry> = Vec::new();
            let short: Vec<usize> = self.short_ref.clone();
            self.build_def_list(&mut list0, &short, PICT_FRAME, false);
            let long: Vec<usize> = (0..16).filter_map(|i| self.long_ref[i]).collect();
            self.build_def_list(&mut list0, &long, PICT_FRAME, true);
            self.ref_list[0] = list0;
            self.ref_list[1].clear();
            // C uses fixed 48-entry arrays; keep at least 32 entries so the
            // reordering loop can index freely.
            self.ref_list[0].resize(32, RefEntry::default());
            self.ref_list[1].resize(32, RefEntry::default());
        }
        self.ref_count = sh.ref_count;
        self.list_count = sh.list_count;
        self.default_ref[0] = self.ref_list[0].first().copied().unwrap_or_default();
        self.default_ref[1] = self.ref_list[1].first().copied().unwrap_or_default();

        for list in 0..self.list_count as usize {
            let mut pred = sh.curr_pic_num;
            for (index, &(op, val)) in sh.ref_mods[list].iter().enumerate() {
                let (ref_parent, pic_id): (Option<usize>, i32);
                match op {
                    0 | 1 => {
                        let abs_diff = val + 1;
                        if abs_diff > sh.max_pic_num as u32 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if op == 0 {
                            pred -= abs_diff as i32;
                        } else {
                            pred += abs_diff as i32;
                        }
                        pred &= sh.max_pic_num - 1;
                        let frame_num = pred;
                        let mut found = None;
                        for (idx, &p) in self.short_ref.iter().enumerate().rev() {
                            if self.pool[p].frame_num == frame_num
                                && self.pool[p].reference & PICT_FRAME != 0
                            {
                                found = Some(idx);
                                break;
                            }
                        }
                        ref_parent = found.map(|i| self.short_ref[i]);
                        pic_id = pred;
                    }
                    2 => {
                        pic_id = val as i32;
                        let li = val as usize;
                        ref_parent = if li < 32 {
                            self.long_ref[li].filter(|&p| self.pool[p].reference & PICT_FRAME != 0)
                        } else {
                            None
                        };
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
                if ref_parent.is_none() {
                    if index < self.ref_list[list].len() {
                        self.ref_list[list][index] = RefEntry::default();
                    }
                } else {
                    let mut i = index;
                    while i + 1 < self.ref_count[list] as usize && i + 1 < self.ref_list[list].len() {
                        let p = self.ref_list[list][i + 1];
                        if p.parent.is_some() && p.pic_id == pic_id {
                            break;
                        }
                        i += 1;
                    }
                    while i > index {
                        self.ref_list[list][i] = self.ref_list[list][i - 1];
                        i -= 1;
                    }
                    if let Some(p) = ref_parent {
                        self.ref_list[list][index] = RefEntry {
                            parent: Some(p),
                            poc: self.pool[p].poc,
                            pic_id,
                            reference: PICT_FRAME,
                        };
                    }
                }
            }
        }

        // Missing reference substitution.
        for list in 0..self.list_count as usize {
            for index in 0..self.ref_count[list].max(0) as usize {
                let bad = match self.ref_list[list].get(index) {
                    None => true,
                    Some(e) => e.parent.is_none() || (e.reference & 3) != 3,
                };
                if bad {
                    self.last_pocs = [i32::MIN; H264_MAX_DPB_FRAMES];
                    let d = self.default_ref[list];
                    if d.parent.is_some() {
                        if index < self.ref_list[list].len() {
                            self.ref_list[list][index] = d;
                        }
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            if self.ref_list[list].len() < 32 {
                self.ref_list[list].resize(32, RefEntry::default());
            }
        }
        Ok(())
    }

    /// `add_sorted` (h264_refs.c): emit short-term refs by POC order.
    fn add_sorted(&mut self, sorted: &mut Vec<usize>, limit0: i32, dir: i32) {
        let src: Vec<usize> = self.short_ref.clone();
        let mut limit = limit0;
        loop {
            let mut best_poc = if dir != 0 { i32::MIN } else { i32::MAX };
            let mut best: Option<usize> = None;
            for &p in &src {
                let poc = self.pool[p].poc;
                if ((((poc > limit) as i32) ^ dir) != 0)
                    && ((((poc < best_poc) as i32) ^ dir) != 0)
                {
                    best_poc = poc;
                    best = Some(p);
                }
            }
            match best {
                None => break,
                Some(p) => {
                    sorted.push(p);
                    limit = self.pool[p].poc - dir;
                }
            }
        }
    }

    /// `build_def_list` (h264_refs.c) for frame pictures.
    fn build_def_list(&self, out: &mut Vec<RefEntry>, src: &[usize], sel: u8, is_long: bool) {
        for (i, &p) in src.iter().enumerate() {
            let pic = &self.pool[p];
            if pic.reference & sel != 0 {
                out.push(RefEntry {
                    parent: Some(p),
                    poc: pic.poc,
                    pic_id: if is_long { i as i32 } else { pic.frame_num },
                    reference: PICT_FRAME,
                });
            }
        }
    }

    /// `ff_h264_direct_ref_list_init` (h264_direct.c), frame pictures only.
    fn direct_ref_list_init(&mut self) {
        let list_count = self.list_count;
        let ref_count = self.ref_count;
        let mut counts = [0i32; 2];
        let mut pocs = [[0i32; 32]; 2];
        for list in 0..list_count.max(0) as usize {
            counts[list] = ref_count[list];
            for j in 0..ref_count[list].max(0) as usize {
                if j < self.ref_list[list].len() {
                    if let Some(p) = self.ref_list[list][j].parent {
                        pocs[list][j] = 4 * self.pool[p].frame_num
                            + (self.ref_list[list][j].reference & 3) as i32;
                    }
                }
            }
        }
        if let Some(c) = self.cur.as_mut() {
            c.ref_count = counts;
            c.ref_poc = pocs;
        }
        self.sl.col_fieldoff = 0;
        if list_count != 2 || ref_count[1] == 0 {
            return;
        }
        let cur_poc = self.cur.as_ref().map(|c| c.poc).unwrap_or(0);
        let col_poc = self
            .ref_list[1]
            .first()
            .and_then(|e| e.parent)
            .map(|p| self.pool[p].field_poc)
            .unwrap_or([i32::MAX; 2]);
        let col_parity = if col_poc[0] == i32::MAX && col_poc[1] == i32::MAX {
            1
        } else {
            i32::from(
                (col_poc[0] as i64 - cur_poc as i64).abs()
                    >= (col_poc[1] as i64 - cur_poc as i64).abs(),
            )
        };
        self.sl.col_parity = col_parity;
        if self.sl.sh.slice_type_nos != AV_PICTURE_TYPE_B || self.sl.sh.direct_spatial_mv_pred {
            return;
        }
        for list in 0..2 {
            self.fill_colmap(list, col_parity as usize, col_parity as usize);
        }
    }

    /// `implicit_weight_table` (h264_slice.c), frame pictures.
    fn implicit_weight_table(&mut self) {
        let cur_poc = self.cur.as_ref().map(|c| c.poc).unwrap_or(0);
        let rc0 = self.ref_count[0].max(0) as usize;
        let rc1 = self.ref_count[1].max(0) as usize;
        self.sl.sh.luma_weight_flag = [0; 2];
        self.sl.sh.chroma_weight_flag = [0; 2];
        if rc0 == 1 && rc1 == 1 {
            let p0 = self.ref_list[0].first().map(|e| e.poc).unwrap_or(0);
            let p1 = self.ref_list[1].first().map(|e| e.poc).unwrap_or(0);
            if p0 as i64 + p1 as i64 == 2 * cur_poc as i64 {
                self.sl.sh.use_weight = 0;
                self.sl.sh.use_weight_chroma = 0;
                return;
            }
        }
        self.sl.sh.use_weight = 2;
        self.sl.sh.use_weight_chroma = 2;
        self.sl.sh.luma_log2_weight_denom = 5;
        self.sl.sh.chroma_log2_weight_denom = 5;
        for ref0 in 0..rc0.min(48) {
            let poc0 = self.ref_list[0].get(ref0).map(|e| e.poc).unwrap_or(0);
            let long0 = self.ref_list[0]
                .get(ref0)
                .and_then(|e| e.parent)
                .map(|p| self.pool[p].long_ref)
                .unwrap_or(false);
            for ref1 in 0..rc1.min(48) {
                let mut w = 32i32;
                let poc1 = self.ref_list[1].get(ref1).map(|e| e.poc).unwrap_or(0);
                let long1 = self.ref_list[1]
                    .get(ref1)
                    .and_then(|e| e.parent)
                    .map(|p| self.pool[p].long_ref)
                    .unwrap_or(false);
                if !long0 && !long1 {
                    let td = clip_int8((poc1 - poc0) as i64);
                    if td != 0 {
                        let tb = clip_int8((cur_poc - poc0) as i64);
                        let tx = (16384 + (td.abs() >> 1)) / td;
                        let dsf = (tb * tx + 32) >> 8;
                        if (-64..=128).contains(&dsf) {
                            w = 64 - dsf;
                        }
                    }
                }
                let base = (ref0 * 48 + ref1) * 2;
                self.sl.implicit_weight[base] = w;
                self.sl.implicit_weight[base + 1] = w;
            }
        }
    }

    /// `fill_colmap` (h264_direct.c), frame pictures.
    fn fill_colmap(&mut self, list: usize, field: usize, colfield: usize) {
        let ref1 = match self.ref_list[1].first().and_then(|e| e.parent) {
            Some(p) => p,
            None => return,
        };
        let ref1_count = self.pool[ref1].ref_count[list] as usize;
        let ref1_poc = self.pool[ref1].ref_poc[list];
        let end = self.ref_count[0].max(0) as usize;
        let mut cur: Vec<(i32, i32)> = Vec::new(); // (frame_num*4+ref&3, cur_ref)
        for j in 0..end.min(32) {
            if let Some(p) = self.ref_list[0][j].parent {
                cur.push((
                    4 * self.pool[p].frame_num + (self.ref_list[0][j].reference & 3) as i32,
                    j as i32,
                ));
            }
        }
        let mut map = [0i32; 48];
        for rfield in 0..2 {
            for old_ref in 0..ref1_count.min(32) {
                let poc = ref1_poc[old_ref] | 3;
                // FIXME MBAFF specific code omitted (frame pictures only).
                for &(key, cur_ref) in &cur {
                    if key == poc {
                        if rfield == field {
                            map[old_ref] = cur_ref;
                        }
                        break;
                    }
                }
            }
        }
        self.sl.map_col_to_list0[list] = map;
    }

    /// `ff_h264_direct_dist_scale_factor` + `get_scale_factor`.
    fn direct_dist_scale_factor(&mut self) {
        let poc = self.cur.as_ref().map(|c| c.poc).unwrap_or(0);
        let poc1 = self.ref_list[1].first().map(|e| e.poc).unwrap_or(0);
        let mut dist = [0i32; 32];
        for i in 0..self.ref_count[0].max(0) as usize {
            dist[i] = self.get_scale_factor(poc, poc1, i);
        }
        self.sl.dist_scale_factor = dist;
    }

    fn get_scale_factor(&self, poc: i32, poc1: i32, i: usize) -> i32 {
        let poc0 = self.ref_list[0].get(i).map(|e| e.poc).unwrap_or(0);
        let pocdiff = poc1 as i64 - poc0 as i64;
        let td = clip_int8(pocdiff);
        let long_ref = self.ref_list[0]
            .get(i)
            .and_then(|e| e.parent)
            .map(|p| self.pool[p].long_ref)
            .unwrap_or(false);
        if td == 0 || long_ref {
            256
        } else {
            let pocdiff0 = poc as i64 - poc0 as i64;
            let tb = clip_int8(pocdiff0);
            let tx = (16384 + (td.abs() >> 1)) / td;
            clip_intp2(((tb * tx + 32) >> 6) as i32, 10)
        }
    }
}

/// `av_clip_int8`.
#[inline]
fn clip_int8(a: i64) -> i32 {
    a.clamp(-128, 127) as i32
}

/// `av_clip_intp2`.
#[inline]
fn clip_intp2(a: i32, p: u32) -> i32 {
    if (a as u32).wrapping_add(1u32 << p) & !((2u32 << p) - 1) != 0 {
        ((a >> 31) ^ ((1 << p) - 1)) as i32
    } else {
        a
    }
}

// ===========================================================================
// IDCT (libavcodec/h264idct_template.c, 8-bit)
// ===========================================================================

#[inline]
fn clip_pixel(x: i32, bd: u32) -> Sample {
    x.clamp(0, (1 << bd) - 1) as Sample
}

/// Store a predicted value exactly like the C `pixel` assignment: truncate to
/// the sample type of the active bit depth (uint8_t for 8-bit, uint16_t above).
#[inline]
fn store_pixel(v: i32, bd: u32) -> Sample {
    if bd == 8 { (v as u8) as Sample } else { v as Sample }
}

/// Store a DCT coefficient like the C `dctcoef` assignment: int16_t at 8-bit
/// (the value wraps), int32_t above.
#[inline]
fn coef_store(v: i32, bd: u32) -> i32 {
    if bd == 8 { v as i16 as i32 } else { v }
}

/// `ff_h264_idct_add`.
fn idct_add(dst: &mut [Sample], off: usize, stride: usize, block: &mut [i32; 16], bd: u32) {
    block[0] = coef_store(block[0].wrapping_add(1 << 5), bd);
    for i in 0..4 {
        let b0 = block[i];
        let b1 = block[i + 4];
        let b2 = block[i + 8];
        let b3 = block[i + 12];
        let z0 = (b0 as u32).wrapping_add(b2 as u32);
        let z1 = (b0 as u32).wrapping_sub(b2 as u32);
        let z2 = ((b1 >> 1) as u32).wrapping_sub(b3 as u32);
        let z3 = (b1 as u32).wrapping_add((b3 >> 1) as u32);
        block[i] = coef_store(z0.wrapping_add(z3) as i32, bd);
        block[i + 4] = coef_store(z1.wrapping_add(z2) as i32, bd);
        block[i + 8] = coef_store(z1.wrapping_sub(z2) as i32, bd);
        block[i + 12] = coef_store(z0.wrapping_sub(z3) as i32, bd);
    }
    for i in 0..4 {
        let b0 = block[0 + 4 * i];
        let b1 = block[1 + 4 * i];
        let b2 = block[2 + 4 * i];
        let b3 = block[3 + 4 * i];
        let z0 = (b0 as u32).wrapping_add(b2 as u32);
        let z1 = (b0 as u32).wrapping_sub(b2 as u32);
        let z2 = ((b1 >> 1) as u32).wrapping_sub(b3 as u32);
        let z3 = (b1 as u32).wrapping_add((b3 >> 1) as u32);
        let o = off + i;
        dst[o] = clip_pixel(dst[o] as i32 + ((z0.wrapping_add(z3) as i32) >> 6), bd);
        dst[o + stride] =
            clip_pixel(dst[o + stride] as i32 + ((z1.wrapping_add(z2) as i32) >> 6), bd);
        dst[o + 2 * stride] =
            clip_pixel(dst[o + 2 * stride] as i32 + ((z1.wrapping_sub(z2) as i32) >> 6), bd);
        dst[o + 3 * stride] =
            clip_pixel(dst[o + 3 * stride] as i32 + ((z0.wrapping_sub(z3) as i32) >> 6), bd);
    }
    block.fill(0);
}

/// `ff_h264_idct_dc_add`.
fn idct_dc_add(dst: &mut [Sample], off: usize, stride: usize, block: &mut [i32; 16], bd: u32) {
    let dc = (block[0] + 32) >> 6;
    block[0] = 0;
    for j in 0..4 {
        for i in 0..4 {
            let o = off + j * stride + i;
            dst[o] = clip_pixel(dst[o] as i32 + dc, bd);
        }
    }
}

/// `ff_h264_idct8_add`.
fn idct8_add(dst: &mut [Sample], off: usize, stride: usize, block: &mut [i32; 64], bd: u32) {
    block[0] = coef_store(block[0].wrapping_add(32), bd);
    for i in 0..8 {
        let b = |k: usize| block[i + k * 8];
        let (b0, b1, b2, b3, b4, b5, b6, b7) = (b(0), b(1), b(2), b(3), b(4), b(5), b(6), b(7));
        let a0 = (b0 as u32).wrapping_add(b4 as u32);
        let a2 = (b0 as u32).wrapping_sub(b4 as u32);
        let a4 = ((b2 >> 1) as u32).wrapping_sub(b6 as u32);
        let a6 = ((b6 >> 1) as u32).wrapping_add(b2 as u32);
        let c0 = a0.wrapping_add(a6);
        let c2 = a2.wrapping_add(a4);
        let c4 = a2.wrapping_sub(a4);
        let c6 = a0.wrapping_sub(a6);
        let a1 = ((-b3) as u32)
            .wrapping_add(b5 as u32)
            .wrapping_sub(b7 as u32)
            .wrapping_sub((b7 >> 1) as u32) as i32;
        let a3 = (b1 as u32)
            .wrapping_add(b7 as u32)
            .wrapping_sub(b3 as u32)
            .wrapping_sub((b3 >> 1) as u32) as i32;
        let a5 = ((-b1) as u32)
            .wrapping_add(b7 as u32)
            .wrapping_add(b5 as u32)
            .wrapping_add((b5 >> 1) as u32) as i32;
        let a7 = (b3 as u32)
            .wrapping_add(b5 as u32)
            .wrapping_add(b1 as u32)
            .wrapping_add((b1 >> 1) as u32) as i32;
        let c1 = ((a7 >> 2) as u32).wrapping_add(a1 as u32) as i32;
        let c3 = (a3 as u32).wrapping_add((a5 >> 2) as u32) as i32;
        let c5 = ((a3 >> 2) as u32).wrapping_sub(a5 as u32) as i32;
        let c7 = (a7 as u32).wrapping_sub((a1 >> 2) as u32) as i32;
        block[i + 0 * 8] = coef_store(c0.wrapping_add(c7 as u32) as i32, bd);
        block[i + 7 * 8] = coef_store(c0.wrapping_sub(c7 as u32) as i32, bd);
        block[i + 1 * 8] = coef_store(c2.wrapping_add(c5 as u32) as i32, bd);
        block[i + 6 * 8] = coef_store(c2.wrapping_sub(c5 as u32) as i32, bd);
        block[i + 2 * 8] = coef_store(c4.wrapping_add(c3 as u32) as i32, bd);
        block[i + 5 * 8] = coef_store(c4.wrapping_sub(c3 as u32) as i32, bd);
        block[i + 3 * 8] = coef_store(c6.wrapping_add(c1 as u32) as i32, bd);
        block[i + 4 * 8] = coef_store(c6.wrapping_sub(c1 as u32) as i32, bd);
    }
    for i in 0..8 {
        let b = |k: usize| block[i * 8 + k];
        let (b0, b1, b2, b3, b4, b5, b6, b7) = (b(0), b(1), b(2), b(3), b(4), b(5), b(6), b(7));
        let a0 = (b0 as u32).wrapping_add(b4 as u32);
        let a2 = (b0 as u32).wrapping_sub(b4 as u32);
        let a4 = ((b2 >> 1) as u32).wrapping_sub(b6 as u32);
        let a6 = ((b6 >> 1) as u32).wrapping_add(b2 as u32);
        let c0 = a0.wrapping_add(a6);
        let c2 = a2.wrapping_add(a4);
        let c4 = a2.wrapping_sub(a4);
        let c6 = a0.wrapping_sub(a6);
        let a1 = ((0u32.wrapping_sub(b3 as u32)) as i32)
            .wrapping_add(b5)
            .wrapping_sub(b7)
            .wrapping_sub(b7 >> 1);
        let a3 = (b1 as u32 as i32)
            .wrapping_add(b7)
            .wrapping_sub(b3)
            .wrapping_sub(b3 >> 1);
        let a5 = ((0u32.wrapping_sub(b1 as u32)) as i32)
            .wrapping_add(b7)
            .wrapping_add(b5)
            .wrapping_add(b5 >> 1);
        let a7 = (b3 as u32 as i32)
            .wrapping_add(b5)
            .wrapping_add(b1)
            .wrapping_add(b1 >> 1);
        let c1 = ((a7 >> 2) as u32).wrapping_add(a1 as u32);
        let c3 = (a3 as u32).wrapping_add((a5 >> 2) as u32);
        let c5 = ((a3 >> 2) as u32).wrapping_sub(a5 as u32);
        let c7 = (a7 as u32).wrapping_sub((a1 >> 2) as u32);
        let o = off + i;
        dst[o + 0 * stride] = clip_pixel(dst[o + 0 * stride] as i32 + ((c0.wrapping_add(c7) as i32) >> 6), bd);
        dst[o + 1 * stride] = clip_pixel(dst[o + 1 * stride] as i32 + ((c2.wrapping_add(c5) as i32) >> 6), bd);
        dst[o + 2 * stride] = clip_pixel(dst[o + 2 * stride] as i32 + ((c4.wrapping_add(c3) as i32) >> 6), bd);
        dst[o + 3 * stride] = clip_pixel(dst[o + 3 * stride] as i32 + ((c6.wrapping_add(c1) as i32) >> 6), bd);
        dst[o + 4 * stride] = clip_pixel(dst[o + 4 * stride] as i32 + ((c6.wrapping_sub(c1) as i32) >> 6), bd);
        dst[o + 5 * stride] = clip_pixel(dst[o + 5 * stride] as i32 + ((c4.wrapping_sub(c3) as i32) >> 6), bd);
        dst[o + 6 * stride] = clip_pixel(dst[o + 6 * stride] as i32 + ((c2.wrapping_sub(c5) as i32) >> 6), bd);
        dst[o + 7 * stride] = clip_pixel(dst[o + 7 * stride] as i32 + ((c0.wrapping_sub(c7) as i32) >> 6), bd);
    }
    block.fill(0);
}

/// `ff_h264_idct8_dc_add`.
fn idct8_dc_add(dst: &mut [Sample], off: usize, stride: usize, block: &mut [i32; 64], bd: u32) {
    let dc = (block[0] + 32) >> 6;
    block[0] = 0;
    for j in 0..8 {
        for i in 0..8 {
            let o = off + j * stride + i;
            dst[o] = clip_pixel(dst[o] as i32 + dc, bd);
        }
    }
}

/// `ff_h264_luma_dc_dequant_idct`: transform the 16 DC coefficients and
/// scatter them into the 16 luma blocks of `output` (stride 16).
fn luma_dc_dequant_idct(output: &mut [i32; 16 * 48], input: &[i32; 16], qmul: i32, bd: u32) {
    const STRIDE: usize = 16;
    let x_offset = [0usize, 2 * STRIDE, 8 * STRIDE, 10 * STRIDE];
    let mut temp = [0i32; 16];
    for i in 0..4 {
        let z0 = input[4 * i] + input[4 * i + 1];
        let z1 = input[4 * i] - input[4 * i + 1];
        let z2 = input[4 * i + 2] - input[4 * i + 3];
        let z3 = input[4 * i + 2] + input[4 * i + 3];
        temp[4 * i] = z0.wrapping_add(z3);
        temp[4 * i + 1] = z0.wrapping_sub(z3);
        temp[4 * i + 2] = z1.wrapping_sub(z2);
        temp[4 * i + 3] = z1.wrapping_add(z2);
    }
    for i in 0..4 {
        let offset = x_offset[i];
        let z0 = (temp[i] as u32).wrapping_add(temp[8 + i] as u32);
        let z1 = (temp[i] as u32).wrapping_sub(temp[8 + i] as u32);
        let z2 = (temp[4 + i] as u32).wrapping_sub(temp[12 + i] as u32);
        let z3 = (temp[4 + i] as u32).wrapping_add(temp[12 + i] as u32);
        let q = qmul as u32;
        output[STRIDE * 0 + offset] = coef_store((z0.wrapping_add(z3).wrapping_mul(q).wrapping_add(128)) as i32 >> 8, bd);
        output[STRIDE * 1 + offset] = coef_store((z1.wrapping_add(z2).wrapping_mul(q).wrapping_add(128)) as i32 >> 8, bd);
        output[STRIDE * 4 + offset] = coef_store((z1.wrapping_sub(z2).wrapping_mul(q).wrapping_add(128)) as i32 >> 8, bd);
        output[STRIDE * 5 + offset] = coef_store((z0.wrapping_sub(z3).wrapping_mul(q).wrapping_add(128)) as i32 >> 8, bd);
    }
}

/// `ff_h264_chroma_dc_dequant_idct` on the 4 chroma DC coefficients stored
/// at `block[o], block[o+16], block[o+32], block[o+48]`.
fn chroma_dc_dequant_idct(block: &mut [i32], o: usize, qmul: i32, bd: u32) {
    const STRIDE: usize = 16 * 2;
    const XSTRIDE: usize = 16;
    let mut a = block[STRIDE * 0 + o + XSTRIDE * 0] as u32;
    let mut b = block[STRIDE * 0 + o + XSTRIDE * 1] as u32;
    let mut c = block[STRIDE * 1 + o + XSTRIDE * 0] as u32;
    let d = block[STRIDE * 1 + o + XSTRIDE * 1] as u32;
    let q = qmul as u32;
    let e = a.wrapping_sub(b);
    a = a.wrapping_add(b);
    b = c.wrapping_sub(d);
    c = c.wrapping_add(d);
    block[STRIDE * 0 + o + XSTRIDE * 0] = coef_store((a.wrapping_add(c).wrapping_mul(q)) as i32 >> 7, bd);
    block[STRIDE * 0 + o + XSTRIDE * 1] = coef_store((e.wrapping_add(b).wrapping_mul(q)) as i32 >> 7, bd);
    block[STRIDE * 1 + o + XSTRIDE * 0] = coef_store((a.wrapping_sub(c).wrapping_mul(q)) as i32 >> 7, bd);
    block[STRIDE * 1 + o + XSTRIDE * 1] = coef_store((e.wrapping_sub(b).wrapping_mul(q)) as i32 >> 7, bd);
}

// ===========================================================================
// Intra prediction (libavcodec/h264pred_template.c, 8-bit)
// ===========================================================================

/// `pred4x4_*`: 4x4 luma prediction. `tr` is the top-right vector for the
/// modes that need it (DIAG_DOWN_LEFT, VERT_LEFT); the caller replicates the
/// last top sample when the top-right block is unavailable.
fn pred4x4(dst: &mut [Sample], off: usize, stride: usize, mode: usize, tr: [Sample; 4], bd: u32) {
    let get = |d: &[Sample], x: isize, y: isize| -> i32 {
        d[(off as isize + y * stride as isize + x) as usize] as i32
    };
    let t = [get(dst, 0, -1), get(dst, 1, -1), get(dst, 2, -1), get(dst, 3, -1)];
    let l = [get(dst, -1, 0), get(dst, -1, 1), get(dst, -1, 2), get(dst, -1, 3)];
    let lt = get(dst, -1, -1);
    let t4 = tr[0] as i32;
    let t5 = tr[1] as i32;
    let t6 = tr[2] as i32;
    let t7 = tr[3] as i32;
    let mut put = |x: usize, y: usize, v: i32| {
        dst[off + y * stride + x] = store_pixel(v, bd);
    };
    match mode {
        0 => {
            // vertical
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, t[x]);
                }
            }
        }
        1 => {
            // horizontal
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, l[y]);
                }
            }
        }
        2 => {
            // dc
            let dc = (t[0] + t[1] + t[2] + t[3] + l[0] + l[1] + l[2] + l[3] + 4) >> 3;
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, dc);
                }
            }
        }
        3 => {
            // down-left
            put(0, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(1, 0, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(0, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(2, 0, (t[2] + 2 * t[3] + t4 + 2) >> 2);
            put(1, 1, (t[2] + 2 * t[3] + t4 + 2) >> 2);
            put(0, 2, (t[2] + 2 * t[3] + t4 + 2) >> 2);
            put(3, 0, (t[3] + 2 * t4 + t5 + 2) >> 2);
            put(2, 1, (t[3] + 2 * t4 + t5 + 2) >> 2);
            put(1, 2, (t[3] + 2 * t4 + t5 + 2) >> 2);
            put(0, 3, (t[3] + 2 * t4 + t5 + 2) >> 2);
            put(3, 1, (t4 + 2 * t5 + t6 + 2) >> 2);
            put(2, 2, (t4 + 2 * t5 + t6 + 2) >> 2);
            put(1, 3, (t4 + 2 * t5 + t6 + 2) >> 2);
            put(3, 2, (t5 + 2 * t6 + t7 + 2) >> 2);
            put(2, 3, (t5 + 2 * t6 + t7 + 2) >> 2);
            put(3, 3, (t6 + 3 * t7 + 2) >> 2);
        }
        4 => {
            // down-right
            put(0, 3, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(0, 2, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(1, 3, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(0, 1, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(1, 2, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(2, 3, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(0, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(1, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(2, 2, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(3, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(1, 0, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(2, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(3, 2, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(2, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(3, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(3, 0, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
        }
        5 => {
            // vertical-right
            put(0, 0, (lt + t[0] + 1) >> 1);
            put(1, 2, (lt + t[0] + 1) >> 1);
            put(1, 0, (t[0] + t[1] + 1) >> 1);
            put(2, 2, (t[0] + t[1] + 1) >> 1);
            put(2, 0, (t[1] + t[2] + 1) >> 1);
            put(3, 2, (t[1] + t[2] + 1) >> 1);
            put(3, 0, (t[2] + t[3] + 1) >> 1);
            put(0, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(1, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(1, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(2, 3, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(2, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(3, 3, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(3, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(0, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(0, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
        }
        6 => {
            // horizontal-down
            put(0, 0, (lt + l[0] + 1) >> 1);
            put(2, 1, (lt + l[0] + 1) >> 1);
            put(1, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(3, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(2, 0, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(3, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(0, 1, (l[0] + l[1] + 1) >> 1);
            put(2, 2, (l[0] + l[1] + 1) >> 1);
            put(1, 1, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(3, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(0, 2, (l[1] + l[2] + 1) >> 1);
            put(2, 3, (l[1] + l[2] + 1) >> 1);
            put(1, 2, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(3, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(0, 3, (l[2] + l[3] + 1) >> 1);
            put(1, 3, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
        }
        7 => {
            // vertical-left
            put(0, 0, (t[0] + t[1] + 1) >> 1);
            put(1, 0, (t[1] + t[2] + 1) >> 1);
            put(0, 2, (t[1] + t[2] + 1) >> 1);
            put(2, 0, (t[2] + t[3] + 1) >> 1);
            put(1, 2, (t[2] + t[3] + 1) >> 1);
            put(3, 0, (t[3] + t4 + 1) >> 1);
            put(2, 2, (t[3] + t4 + 1) >> 1);
            put(3, 2, (t4 + t5 + 1) >> 1);
            put(0, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(1, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(0, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(2, 1, (t[2] + 2 * t[3] + t4 + 2) >> 2);
            put(1, 3, (t[2] + 2 * t[3] + t4 + 2) >> 2);
            put(3, 1, (t[3] + 2 * t4 + t5 + 2) >> 2);
            put(2, 3, (t[3] + 2 * t4 + t5 + 2) >> 2);
            put(3, 3, (t4 + 2 * t5 + t6 + 2) >> 2);
        }
        8 => {
            // horizontal-up
            put(0, 0, (l[0] + l[1] + 1) >> 1);
            put(1, 0, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(2, 0, (l[1] + l[2] + 1) >> 1);
            put(0, 1, (l[1] + l[2] + 1) >> 1);
            put(3, 0, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(1, 1, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(2, 1, (l[2] + l[3] + 1) >> 1);
            put(0, 2, (l[2] + l[3] + 1) >> 1);
            put(3, 1, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
            put(1, 2, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
            put(1, 3, l[3]);
            put(0, 3, l[3]);
            put(2, 2, l[3]);
            put(2, 3, l[3]);
            put(3, 3, l[3]);
            put(3, 2, l[3]);
        }
        9 => {
            // left dc
            let dc = (l[0] + l[1] + l[2] + l[3] + 2) >> 2;
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, dc);
                }
            }
        }
        10 => {
            // top dc
            let dc = (t[0] + t[1] + t[2] + t[3] + 2) >> 2;
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, dc);
                }
            }
        }
        _ => {
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, 1 << (bd - 1));
                }
            }
        }
    }
}

/// `pred16x16_*` luma prediction (modes 0..6).
fn pred16x16(dst: &mut [Sample], off: usize, stride: usize, mode: usize, bd: u32) {
    let get = |d: &[Sample], x: isize, y: isize| -> i32 {
        d[(off as isize + y * stride as isize + x) as usize] as i32
    };
    match mode {
        0 => {
            // dc
            let mut dc = 0i32;
            for i in 0..16 {
                dc += get(dst, -1, i as isize) + get(dst, i as isize, -1);
            }
            let dc = (dc + 16) >> 5;
            for y in 0..16 {
                for x in 0..16 {
                    dst[off + y * stride + x] = store_pixel(dc, bd);
                }
            }
        }
        1 => {
            // horizontal
            for y in 0..16 {
                let v = get(dst, -1, y as isize) as Sample;
                for x in 0..16 {
                    dst[off + y * stride + x] = v;
                }
            }
        }
        2 => {
            // vertical
            let top: Vec<Sample> = (0..16).map(|x| get(dst, x as isize, -1) as Sample).collect();
            for y in 0..16 {
                dst[off + y * stride..off + y * stride + 16].copy_from_slice(&top);
            }
        }
        3 => {
            // plane
            let mut h = get(dst, 8, -1) - get(dst, 6, -1);
            let mut v = get(dst, -1, 8) - get(dst, -1, 6);
            for k in 2..=8i32 {
                h += k * (get(dst, (7 + k) as isize, -1) - get(dst, (7 - k) as isize, -1));
                v += k * (get(dst, -1, (7 + k) as isize) - get(dst, -1, (7 - k) as isize));
            }
            // The C index walk: src1 starts at row 8 and src2 at row 6.
            h = (5 * h + 32) >> 6;
            v = (5 * v + 32) >> 6;
            let a = 16 * (get(dst, -1, 15) + get(dst, 15, -1) + 1) - 7 * (v + h);
            let mut a = a;
            for y in 0..16 {
                let mut b = a;
                a += v;
                for x in 0..16 {
                    dst[off + y * stride + x] = (b >> 5).clamp(0, (1 << bd) - 1) as Sample;
                    b += h;
                }
            }
        }
        4 => {
            // left dc
            let mut dc = 0i32;
            for i in 0..16 {
                dc += get(dst, -1, i as isize);
            }
            let dc = (dc + 8) >> 4;
            for y in 0..16 {
                for x in 0..16 {
                    dst[off + y * stride + x] = store_pixel(dc, bd);
                }
            }
        }
        5 => {
            // top dc
            let mut dc = 0i32;
            for i in 0..16 {
                dc += get(dst, i as isize, -1);
            }
            let dc = (dc + 8) >> 4;
            for y in 0..16 {
                for x in 0..16 {
                    dst[off + y * stride + x] = store_pixel(dc, bd);
                }
            }
        }
        _ => {
            for y in 0..16 {
                for x in 0..16 {
                    dst[off + y * stride + x] = (1 << (bd - 1)) as Sample;
                }
            }
        }
    }
}

/// `pred8x8_*` chroma prediction (modes 0..6 and the mad-cow variants).
fn pred8x8(dst: &mut [Sample], off: usize, stride: usize, mode: usize, bd: u32) {
    let get = |d: &[Sample], x: isize, y: isize| -> i32 {
        d[(off as isize + y * stride as isize + x) as usize] as i32
    };
    match mode {
        0 => {
            // dc
            let mut dc0 = 0;
            let mut dc1 = 0;
            let mut dc2 = 0;
            for i in 0..4 {
                dc0 += get(dst, -1, i) + get(dst, i as isize, -1);
                dc1 += get(dst, 4 + i as isize, -1);
                dc2 += get(dst, -1, (i + 4) as isize);
            }
            let dc0 = (dc0 + 4) >> 3;
            let dc1s = (dc1 + 2) >> 2;
            let dc2s = (dc2 + 2) >> 2;
            let dc3 = (dc1 + dc2 + 4) >> 3;
            for y in 0..4 {
                for x in 0..4 {
                    dst[off + y * stride + x] = store_pixel(dc0, bd);
                    dst[off + y * stride + x + 4] = store_pixel(dc1s, bd);
                }
            }
            for y in 4..8 {
                for x in 0..4 {
                    dst[off + y * stride + x] = store_pixel(dc2s, bd);
                    dst[off + y * stride + x + 4] = store_pixel(dc3, bd);
                }
            }
        }
        1 => {
            // horizontal
            for y in 0..8 {
                let v = get(dst, -1, y as isize) as Sample;
                for x in 0..8 {
                    dst[off + y * stride + x] = v;
                }
            }
        }
        2 => {
            // vertical
            let top: Vec<Sample> = (0..8).map(|x| get(dst, x as isize, -1) as Sample).collect();
            for y in 0..8 {
                dst[off + y * stride..off + y * stride + 8].copy_from_slice(&top);
            }
        }
        3 => {
            // plane
            let mut h = get(dst, 4, -1) - get(dst, 2, -1);
            let mut v = get(dst, -1, 4) - get(dst, -1, 2);
            for k in 2..=4i32 {
                h += k * (get(dst, (3 + k) as isize, -1) - get(dst, (3 - k) as isize, -1));
                v += k * (get(dst, -1, (3 + k) as isize) - get(dst, -1, (3 - k) as isize));
            }
            h = (17 * h + 16) >> 5;
            v = (17 * v + 16) >> 5;
            let a = 16 * (get(dst, -1, 7) + get(dst, 7, -1) + 1) - 3 * (v + h);
            let mut a = a;
            for y in 0..8 {
                let mut b = a;
                a += v;
                for x in 0..8 {
                    dst[off + y * stride + x] = (b >> 5).clamp(0, (1 << bd) - 1) as Sample;
                    b += h;
                }
            }
        }
        4 => {
            // left dc
            let dc0: i32 = (0..4).map(|i| get(dst, -1, i as isize)).sum::<i32>();
            let dc2: i32 = (4..8).map(|i| get(dst, -1, i as isize)).sum::<i32>();
            let dc0 = (dc0 + 2) >> 2;
            let dc2 = (dc2 + 2) >> 2;
            for y in 0..4 {
                for x in 0..8 {
                    dst[off + y * stride + x] = store_pixel(dc0, bd);
                }
            }
            for y in 4..8 {
                for x in 0..8 {
                    dst[off + y * stride + x] = store_pixel(dc2, bd);
                }
            }
        }
        5 => {
            // top dc
            let dc0: i32 = (0..4).map(|i| get(dst, i as isize, -1)).sum::<i32>();
            let dc1: i32 = (4..8).map(|i| get(dst, i as isize, -1)).sum::<i32>();
            let dc0 = (dc0 + 2) >> 2;
            let dc1 = (dc1 + 2) >> 2;
            for y in 0..8 {
                for x in 0..4 {
                    dst[off + y * stride + x] = store_pixel(dc0, bd);
                }
                for x in 4..8 {
                    dst[off + y * stride + x] = store_pixel(dc1, bd);
                }
            }
        }
        6 => {
            for y in 0..8 {
                for x in 0..8 {
                    dst[off + y * stride + x] = (1 << (bd - 1)) as Sample;
                }
            }
        }
        7 => {
            // mad cow L0T: top dc then 4x4 dc (in place)
            pred8x8(dst, off, stride, 5, bd);
            pred4x4(dst, off, stride, 2, [0; 4], bd);
        }
        8 => {
            // mad cow 0LT
            pred8x8(dst, off, stride, 0, bd);
            pred4x4(dst, off, stride, 10, [0; 4], bd);
        }
        9 => {
            // mad cow L00
            pred8x8(dst, off, stride, 4, bd);
            pred4x4(dst, off + 4 * stride, stride, 11, [0; 4], bd);
            pred4x4(dst, off + 4 * stride + 4, stride, 11, [0; 4], bd);
        }
        _ => {
            // mad cow 0L0
            pred8x8(dst, off, stride, 4, bd);
            pred4x4(dst, off, stride, 11, [0; 4], bd);
            pred4x4(dst, off + 4, stride, 11, [0; 4], bd);
        }
    }
}

// ===========================================================================
// Motion compensation (h264qpel_template.c, h264chroma_template.c,
// h264dsp_template.c weight functions, videodsp_template.c edge emulation)
// ===========================================================================

#[inline]
fn rnd_avg(a: Sample, b: Sample) -> Sample {
    ((a as u32 + b as u32 + 1) >> 1) as Sample
}

/// Horizontal 6-tap half-pel filter (`put_h264_qpel*_h_lowpass`).
fn qpel_h(dst: &mut [Sample], doff: usize, dstride: usize, src: &[Sample], soff: usize, sstride: usize, w: usize, h: usize, bd: u32) {
    for y in 0..h {
        for x in 0..w {
            let i = soff + y * sstride + x;
            let v = (src[i] as i32 + src[i + 1] as i32) * 20
                - (src[i - 1] as i32 + src[i + 2] as i32) * 5
                + (src[i - 2] as i32 + src[i + 3] as i32);
            dst[doff + y * dstride + x] = clip_pixel((v + 16) >> 5, bd);
        }
    }
}

/// Vertical 6-tap half-pel filter (`put_h264_qpel*_v_lowpass`).
fn qpel_v(dst: &mut [Sample], doff: usize, dstride: usize, src: &[Sample], soff: usize, sstride: usize, w: usize, h: usize, bd: u32) {
    for x in 0..w {
        for y in 0..h {
            let i = soff + y * sstride + x;
            let v = (src[i] as i32 + src[i + sstride] as i32) * 20
                - (src[i - sstride] as i32 + src[i + 2 * sstride] as i32) * 5
                + (src[i - 2 * sstride] as i32 + src[i + 3 * sstride] as i32);
            dst[doff + y * dstride + x] = clip_pixel((v + 16) >> 5, bd);
        }
    }
}

/// Combined horizontal+vertical filter (`put_h264_qpel*_hv_lowpass`).
fn qpel_hv(dst: &mut [Sample], doff: usize, dstride: usize, src: &[Sample], soff: usize, sstride: usize, w: usize, h: usize, bd: u32) {
    let mut tmp = [[0i32; 16]; 21];
    // The C code starts the horizontal pass two rows above the block
    // (`src -= 2*srcStride`), so tmp row 0 is source row -2.
    for y in 0..h + 5 {
        for x in 0..w {
            let i = (soff as isize + (y as isize - 2) * sstride as isize + x as isize) as usize;
            tmp[y][x] = (src[i] as i32 + src[i + 1] as i32) * 20
                - (src[i - 1] as i32 + src[i + 2] as i32) * 5
                + (src[i - 2] as i32 + src[i + 3] as i32);
        }
    }
    for x in 0..w {
        for y in 0..h {
            let v = (tmp[y + 2][x] + tmp[y + 3][x]) * 20
                - (tmp[y + 1][x] + tmp[y + 4][x]) * 5
                + (tmp[y][x] + tmp[y + 5][x]);
            dst[doff + y * dstride + x] = clip_pixel((v + 512) >> 10, bd);
        }
    }
}

/// Average two blocks: `dst = (src1 + src2 + 1) >> 1`.
fn avg_blocks(dst: &mut [Sample], doff: usize, dstride: usize, a: &[Sample], aoff: usize, astride: usize, b: &[Sample], boff: usize, bstride: usize, w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            dst[doff + y * dstride + x] = rnd_avg(a[aoff + y * astride + x], b[boff + y * bstride + x]);
        }
    }
}

fn copy_block(dst: &mut [Sample], doff: usize, dstride: usize, src: &[Sample], soff: usize, sstride: usize, w: usize, h: usize) {
    for y in 0..h {
        dst[doff + y * dstride..doff + y * dstride + w].copy_from_slice(&src[soff + y * sstride..soff + y * sstride + w]);
    }
}

/// `put_h264_qpel{4,8,16}_mc{xy}` for one block.
fn put_qpel(
    dst: &mut [Sample],
    doff: usize,
    dstride: usize,
    src: &[Sample],
    soff: usize,
    sstride: usize,
    size: usize,
    xy: usize,
    bd: u32,
) {
    let (w, h) = (size, size);
    let mut half_h = [0u16; 16 * 16];
    let mut half_v = [0u16; 16 * 16];
    let mut half_hv = [0u16; 16 * 16];
    let mut full = [0u16; 21 * 16];
    let fstride = size;
    let foff = 2 * fstride;
    match xy {
        0 => copy_block(dst, doff, dstride, src, soff, sstride, w, h),
        1 => {
            qpel_h(&mut half_h, 0, w, src, soff, sstride, w, h, bd);
            avg_blocks(dst, doff, dstride, src, soff, sstride, &half_h, 0, w, w, h);
        }
        2 => qpel_h(dst, doff, dstride, src, soff, sstride, w, h, bd),
        3 => {
            qpel_h(&mut half_h, 0, w, src, soff, sstride, w, h, bd);
            avg_blocks(dst, doff, dstride, src, soff + 1, sstride, &half_h, 0, w, w, h);
        }
        4 => {
            copy_block(&mut full, 0, fstride, src, soff.wrapping_sub(2 * sstride), sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &full, foff, fstride, &half_v, 0, w, w, h);
        }
        5 => {
            qpel_h(&mut half_h, 0, w, src, soff, sstride, w, h, bd);
            copy_block(&mut full, 0, fstride, src, soff.wrapping_sub(2 * sstride), sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_h, 0, w, &half_v, 0, w, w, h);
        }
        6 => {
            qpel_h(&mut half_h, 0, w, src, soff, sstride, w, h, bd);
            qpel_hv(&mut half_hv, 0, w, src, soff, sstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_h, 0, w, &half_hv, 0, w, w, h);
        }
        7 => {
            qpel_h(&mut half_h, 0, w, src, soff, sstride, w, h, bd);
            copy_block(&mut full, 0, fstride, src, soff + 1 - 2 * sstride, sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_h, 0, w, &half_v, 0, w, w, h);
        }
        8 => {
            copy_block(&mut full, 0, fstride, src, soff.wrapping_sub(2 * sstride), sstride, w, h + 5);
            qpel_v(dst, doff, dstride, &full, foff, fstride, w, h, bd);
        }
        9 => {
            copy_block(&mut full, 0, fstride, src, soff.wrapping_sub(2 * sstride), sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            qpel_hv(&mut half_hv, 0, w, src, soff, sstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_v, 0, w, &half_hv, 0, w, w, h);
        }
        10 => qpel_hv(dst, doff, dstride, src, soff, sstride, w, h, bd),
        11 => {
            copy_block(&mut full, 0, fstride, src, soff + 1 - 2 * sstride, sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            qpel_hv(&mut half_hv, 0, w, src, soff, sstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_v, 0, w, &half_hv, 0, w, w, h);
        }
        12 => {
            copy_block(&mut full, 0, fstride, src, soff.wrapping_sub(2 * sstride), sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &full, foff + size, fstride, &half_v, 0, w, w, h);
        }
        13 => {
            qpel_h(&mut half_h, 0, w, src, soff + sstride, sstride, w, h, bd);
            copy_block(&mut full, 0, fstride, src, soff.wrapping_sub(2 * sstride), sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_h, 0, w, &half_v, 0, w, w, h);
        }
        14 => {
            qpel_h(&mut half_h, 0, w, src, soff + sstride, sstride, w, h, bd);
            qpel_hv(&mut half_hv, 0, w, src, soff, sstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_h, 0, w, &half_hv, 0, w, w, h);
        }
        _ => {
            qpel_h(&mut half_h, 0, w, src, soff + sstride, sstride, w, h, bd);
            copy_block(&mut full, 0, fstride, src, soff + 1 - 2 * sstride, sstride, w, h + 5);
            qpel_v(&mut half_v, 0, w, &full, foff, fstride, w, h, bd);
            avg_blocks(dst, doff, dstride, &half_h, 0, w, &half_v, 0, w, w, h);
        }
    }
}

/// `put_h264_chroma_mc{2,4,8}` (8-bit).
fn put_chroma(dst: &mut [Sample], doff: usize, dstride: usize, src: &[Sample], soff: usize, sstride: usize, w: usize, hgt: usize, x: i32, y: i32, bd: u32) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    let op = |v: i32| clip_pixel((v + 32) >> 6, bd);
    if d != 0 {
        for i in 0..hgt {
            for j in 0..w {
                let s = soff + i * sstride + j;
                dst[doff + i * dstride + j] = op(a * src[s] as i32 + b * src[s + 1] as i32 + c * src[s + sstride] as i32 + d * src[s + sstride + 1] as i32);
            }
        }
    } else if b + c != 0 {
        let e = b + c;
        let step = if c != 0 { sstride } else { 1 };
        for i in 0..hgt {
            for j in 0..w {
                let s = soff + i * sstride + j;
                dst[doff + i * dstride + j] = op(a * src[s] as i32 + e * src[s + step] as i32);
            }
        }
    } else {
        for i in 0..hgt {
            for j in 0..w {
                let s = soff + i * sstride + j;
                dst[doff + i * dstride + j] = op(a * src[s] as i32);
            }
        }
    }
}

/// `weight_h264_pixels*` (h264dsp_template.c): apply weighted prediction.
fn weight_pixels(block: &mut [Sample], off: usize, stride: usize, w: usize, hgt: usize, log2_denom: i32, weight: i32, offset: i32, bd: u32) {
    let offset = (((offset as u32) << (log2_denom + bd as i32 - 8)) as i32)
        .wrapping_add(if log2_denom > 0 { 1 << (log2_denom - 1) } else { 0 });
    for y in 0..hgt {
        for x in 0..w {
            let i = off + y * stride + x;
            let v = (block[i] as i32).wrapping_mul(weight).wrapping_add(offset) >> log2_denom;
            block[i] = clip_pixel(v, bd);
        }
    }
}

/// `biweight_h264_pixels*` (h264dsp_template.c): weighted average of the
/// destination (list0) and the scratch source (list1).
#[allow(clippy::too_many_arguments)]
fn biweight_pixels(dst: &mut [Sample], off: usize, stride: usize, src: &[Sample], soff: usize, sstride: usize, w: usize, hgt: usize, log2_denom: i32, weightd: i32, weights: i32, offset: i32, bd: u32) {
    let offset = (((offset << (bd as i32 - 8)).wrapping_add(1) | 1) as u32) << log2_denom;
    for y in 0..hgt {
        for x in 0..w {
            let i = off + y * stride + x;
            let s = src[soff + y * sstride + x] as i32;
            let v = (s.wrapping_mul(weights)
                .wrapping_add(dst[i] as i32 * weightd)
                .wrapping_add(offset as i32))
                >> (log2_denom + 1);
            dst[i] = clip_pixel(v, bd);
        }
    }
}

/// `emulated_edge_mc` (8-bit): copy a `block_w x block_h` window starting at
/// (`src_x`, `src_y`) with edge replication, from the visible picture area.
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    buf: &mut [Sample],
    buf_linesize: usize,
    src: &[Sample],
    src_linesize: usize,
    src_origin: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    let w = w.max(1);
    let h = h.max(1);
    let sx = src_x.clamp(1 - block_w as i32, w - 1);
    let sy = src_y.clamp(1 - block_h as i32, h - 1);
    let start_y = (-sy).max(0) as usize;
    let start_x = (-sx).max(0) as usize;
    let end_y = block_h.min((h - sy) as usize);
    let end_x = block_w.min((w - sx) as usize);
    for y in start_y..end_y {
        let syy = (sy + y as i32).clamp(0, h - 1) as usize;
        let src_row = src_origin + syy * src_linesize;
        for x in start_x..end_x {
            let sxx = (sx + x as i32).clamp(0, w - 1) as usize;
            buf[y * buf_linesize + x] = src[src_row + sxx];
        }
    }
    // Extend left/right.
    for y in start_y..end_y {
        let v = buf[y * buf_linesize + start_x];
        for x in 0..start_x {
            buf[y * buf_linesize + x] = v;
        }
        let v = buf[y * buf_linesize + end_x - 1];
        for x in end_x..block_w {
            buf[y * buf_linesize + x] = v;
        }
    }
    // Extend top/bottom.
    for y in 0..start_y {
        for x in 0..block_w {
            buf[y * buf_linesize + x] = buf[start_y * buf_linesize + x];
        }
    }
    for y in end_y..block_h {
        for x in 0..block_w {
            buf[y * buf_linesize + x] = buf[(end_y - 1) * buf_linesize + x];
        }
    }
}

// ===========================================================================
// CAVLC (libavcodec/h264_cavlc.c)
// ===========================================================================

/// Lazily-initialised CAVLC VLC tables and level code table.
struct Cavlc {
    coeff_token: [VlcTable; 4],
    chroma_dc_coeff_token: VlcTable,
    total_zeros: [VlcTable; 15],
    chroma_dc_total_zeros: [VlcTable; 3],
    run: [VlcTable; 7],
    /// `cavlc_level_tab[suffix_length][i]` = (level_code, bit length).
    level_tab: [[[i32; 2]; 256]; 7],
}

fn cavlc() -> &'static Cavlc {
    static C: std::sync::OnceLock<Cavlc> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let u32s16 = |v: &[u16]| -> Vec<u32> { v.iter().map(|&x| x as u32).collect() };
        let u32s = |v: &[u8]| -> Vec<u32> { v.iter().map(|&x| x as u32).collect() };
        let coeff_token: [VlcTable; 4] = std::array::from_fn(|i| {
            VlcTable::new(&COEFF_TOKEN_LEN[i], &u32s16(&COEFF_TOKEN_BITS[i]))
        });
        let chroma_dc_coeff_token = VlcTable::new(
            &CHROMA_DC_COEFF_TOKEN_LEN,
            &u32s(&CHROMA_DC_COEFF_TOKEN_BITS),
        );
        let total_zeros: [VlcTable; 15] = std::array::from_fn(|i| {
            VlcTable::new(&TOTAL_ZEROS_LEN[i], &u32s(&TOTAL_ZEROS_BITS[i]))
        });
        let chroma_dc_total_zeros: [VlcTable; 3] = std::array::from_fn(|i| {
            VlcTable::new(&CHROMA_DC_TOTAL_ZEROS_LEN[i], &u32s(&CHROMA_DC_TOTAL_ZEROS_BITS[i]))
        });
        let run: [VlcTable; 7] =
            std::array::from_fn(|i| VlcTable::new(&RUN_LEN[i], &u32s(&RUN_BITS[i])));
        // init_cavlc_level_tab
        let mut level_tab = [[[0i32; 2]; 256]; 7];
        for suffix_length in 0..7usize {
            for i in 0..256usize {
                let prefix = 8 - av_log2(2 * i as u32) as i32;
                if prefix + 1 + suffix_length as i32 <= 8 {
                    let level_code = (prefix << suffix_length)
                        + ((i as u32 >> (av_log2(i as u32) as i32 - suffix_length as i32)) as i32)
                        - (1 << suffix_length);
                    let mask = -(level_code & 1);
                    let level_code = (((2 + level_code) >> 1) ^ mask) - mask;
                    level_tab[suffix_length][i][0] = level_code;
                    level_tab[suffix_length][i][1] = prefix + 1 + suffix_length as i32;
                } else if prefix + 1 <= 8 {
                    level_tab[suffix_length][i][0] = prefix + 100;
                    level_tab[suffix_length][i][1] = prefix + 1;
                } else {
                    level_tab[suffix_length][i][0] = 8 + 100;
                    level_tab[suffix_length][i][1] = 8;
                }
            }
        }
        Cavlc {
            coeff_token,
            chroma_dc_coeff_token,
            total_zeros,
            chroma_dc_total_zeros,
            run,
            level_tab,
        }
    })
}

/// `pred_non_zero_count`: predicted number of non-zero coefficients from
/// the left/top neighbours (nC).
fn pred_non_zero_count(nnz_cache: &[u8; 15 * 8], n: usize) -> u32 {
    let index8 = SCAN8[n] as usize;
    let left = nnz_cache[index8 - 1] as u32;
    let top = nnz_cache[index8 - 8] as u32;
    let mut i = left + top;
    if i < 64 {
        i = (i + 1) >> 1;
    }
    i & 31
}

/// `get_level_prefix`.
fn get_level_prefix(gb: &mut BitReader) -> i32 {
    let buf = gb.show_bits(32);
    let log = 32 - av_log2(buf);
    gb.skip_bits(log);
    log as i32 - 1
}

fn get_run_before(gb: &mut BitReader, zeros_left: i32) -> i32 {
    let c = cavlc();
    let row = (zeros_left.min(7) - 1).max(0) as usize;
    c.run[row].get(gb)
}

/// `decode_residual`: decode one residual block into `block` using `scan`
/// (the C decoder's `scantable`) and updating the nC cache at `scan8[n]`.
fn decode_residual(
    gb: &mut BitReader,
    nnz_cache: &mut [u8; 15 * 8],
    block: &mut [i32],
    n: usize,
    scan: &[u8],
    qmul: Option<&[u32]>,
    max_coeff: usize,
    bd: u32,
) -> H264Result<()> {
    let c = cavlc();
    let mut level = [0i32; 16];
    let mut zeros_left: i32;
    let coeff_token: i32;

    if max_coeff <= 8 {
        coeff_token = c.chroma_dc_coeff_token.get(gb);
    } else {
        let total = pred_non_zero_count(
            nnz_cache,
            if n >= LUMA_DC_BLOCK_INDEX { (n - LUMA_DC_BLOCK_INDEX) * 16 } else { n },
        );
        const COEFF_TOKEN_TABLE_INDEX: [u8; 17] =
            [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3];
        coeff_token = c.coeff_token[COEFF_TOKEN_TABLE_INDEX[total as usize] as usize].get(gb);
    }
    let total_coeff = coeff_token >> 2;
    nnz_cache[SCAN8[n] as usize] = total_coeff as u8;
    if total_coeff == 0 {
        return Ok(());
    }
    if total_coeff < 0 || total_coeff as usize > max_coeff {
        return Err(AVERROR_INVALIDDATA);
    }
    let total_coeff = total_coeff as usize;
    let trailing_ones = (coeff_token & 3) as usize;

    let i3 = gb.show_bits(3);
    gb.skip_bits(trailing_ones as u32);
    level[0] = 1 - ((i3 & 4) >> 1) as i32;
    level[1] = 1 - (i3 & 2) as i32;
    level[2] = 1 - ((i3 & 1) << 1) as i32;

    if trailing_ones < total_coeff {
        let mut suffix_length = usize::from(total_coeff > 10 && trailing_ones < 3);
        let bitsi = gb.show_bits(8) as usize;
        let mut level_code = c.level_tab[suffix_length][bitsi][0];
        gb.skip_bits(c.level_tab[suffix_length][bitsi][1] as u32);
        if level_code >= 100 {
            let mut prefix = level_code - 100;
            if prefix == 8 {
                prefix += get_level_prefix(gb);
            }
            if prefix < 14 {
                if suffix_length != 0 {
                    level_code = (prefix << 1) + gb.get_bits1() as i32;
                } else {
                    level_code = prefix;
                }
            } else if prefix == 14 {
                if suffix_length != 0 {
                    level_code = (prefix << 1) + gb.get_bits1() as i32;
                } else {
                    level_code = prefix + gb.get_bits(4) as i32;
                }
            } else {
                level_code = 30;
                if prefix >= 16 {
                    if prefix > 28 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    level_code += (1 << (prefix - 3)) - 4096;
                }
                level_code += gb.get_bits((prefix - 3) as u32) as i32;
            }
            if trailing_ones < 3 {
                level_code += 2;
            }
            suffix_length = 2;
            let mask = -(level_code & 1);
            level[trailing_ones] = (((2 + level_code) >> 1) ^ mask) - mask;
        } else {
            level_code += ((level_code >> 31) | 1) & -i32::from(trailing_ones < 3);
            suffix_length = 1 + usize::from((level_code as u32).wrapping_add(3) > 6);
            level[trailing_ones] = level_code;
        }

        const SUFFIX_LIMIT: [u32; 7] = [0, 3, 6, 12, 24, 48, u32::MAX];
        for i in trailing_ones + 1..total_coeff {
            let bitsi = gb.show_bits(8) as usize;
            let sl = suffix_length.min(6);
            let mut level_code = c.level_tab[sl][bitsi][0];
            gb.skip_bits(c.level_tab[sl][bitsi][1] as u32);
            if level_code >= 100 {
                let mut prefix = level_code - 100;
                if prefix == 8 {
                    prefix += get_level_prefix(gb);
                }
                if prefix < 15 {
                    level_code = (prefix << suffix_length) + gb.get_bits(suffix_length as u32) as i32;
                } else {
                    level_code = 15 << suffix_length;
                    if prefix >= 16 {
                        if prefix > 28 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        level_code += (1 << (prefix - 3)) - 4096;
                    }
                    level_code += gb.get_bits((prefix - 3) as u32) as i32;
                }
                let mask = -(level_code & 1);
                level_code = (((2 + level_code) >> 1) ^ mask) - mask;
            }
            level[i] = level_code;
            let lim = SUFFIX_LIMIT[suffix_length.min(6)];
            if (level_code as u32).wrapping_add(lim) > 2u32.wrapping_mul(lim) {
                suffix_length += 1;
            }
        }
    }

    let mut zeros_left = if total_coeff == max_coeff {
        0
    } else if max_coeff <= 8 {
        c.chroma_dc_total_zeros[total_coeff - 1].get(gb)
    } else {
        c.total_zeros[(total_coeff - 1).min(14)].get(gb)
    };

    // STORE_BLOCK
    let mut s = zeros_left + total_coeff as i32 - 1;
    let dequant = n < LUMA_DC_BLOCK_INDEX;
    let store = |idx: i32, v: i32, block: &mut [i32]| -> H264Result<()> {
        if idx < 0 || idx as usize >= scan.len() || scan[idx as usize] as usize >= block.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let pos = scan[idx as usize] as usize;
        let val = if dequant {
            let q = qmul.map(|t| t[pos]).unwrap_or(1);
            (v.wrapping_mul(q as i32).wrapping_add(32)) >> 6
        } else {
            v
        };
        block[pos] = coef_store(val, bd);
        Ok(())
    };
    store(s, level[0], block)?;
    let mut i = 1usize;
    while i < total_coeff && zeros_left > 0 {
        let run_before = get_run_before(gb, zeros_left);
        zeros_left -= run_before;
        s -= 1 + run_before;
        store(s, level[i], block)?;
        i += 1;
    }
    while i < total_coeff {
        s -= 1;
        store(s, level[i], block)?;
        i += 1;
    }

    if zeros_left < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if n < 4 {
    }
    Ok(())
}

// ===========================================================================
// Macroblock decoding (h264_cavlc.c ff_h264_decode_mb_cavlc)
// ===========================================================================

impl H264Decoder {
    /// `ff_h264_check_intra4x4_pred_mode`.
    fn check_intra4x4_pred_mode(cache: &mut [i8; 5 * 8], top_avail: u32, left_avail: u32) -> H264Result<()> {
        const TOP: [i8; 12] = [-1, 0, LEFT_DC_PRED as i8, -1, -1, -1, -1, -1, 0, 0, 0, 0];
        const LEFT: [i8; 12] = [0, -1, TOP_DC_PRED as i8, 0, -1, -1, -1, 0, -1, DC_128_PRED as i8, 0, 0];
        if top_avail & 0x8000 == 0 {
            for i in 0..4 {
                let idx = SCAN8[0] as usize + i;
                let st = TOP[cache[idx].clamp(0, 11) as usize];
                if st < 0 {
                    return Err(AVERROR_INVALIDDATA);
                } else if st != 0 {
                    cache[idx] = st;
                }
            }
        }
        if left_avail & 0x8888 != 0x8888 {
            const MASK: [u32; 4] = [0x8000, 0x2000, 0x80, 0x20];
            for i in 0..4 {
                if left_avail & MASK[i] == 0 {
                    let idx = SCAN8[0] as usize + 8 * i;
                    let st = LEFT[cache[idx].clamp(0, 11) as usize];
                    if st < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    } else if st != 0 {
                        cache[idx] = st;
                    }
                }
            }
        }
        Ok(())
    }

    /// `ff_h264_check_intra_pred_mode` for the 16x16 / chroma prediction
    /// modes.
    fn check_intra_pred_mode(mode: i32, top_avail: u32, left_avail: u32, is_chroma: bool) -> H264Result<i32> {
        const TOP: [i8; 4] = [LEFT_DC_PRED8X8 as i8, 1, -1, -1];
        const LEFT: [i8; 5] = [TOP_DC_PRED8X8 as i8, -1, 2, -1, DC_128_PRED8X8 as i8];
        let mut mode = mode;
        if mode > 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        if top_avail & 0x8000 == 0 {
            mode = TOP[mode as usize] as i32;
            if mode < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if left_avail & 0x8080 != 0x8080 {
            mode = LEFT[mode as usize] as i32;
            if mode < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if is_chroma && left_avail & 0x8080 != 0 {
                mode = ALZHEIMER_DC_L0T_PRED8X8 as i32
                    + i32::from(left_avail & 0x8000 == 0)
                    + 2 * i32::from(mode == DC_128_PRED8X8 as i32);
            }
        }
        Ok(mode)
    }

    /// `ff_h264_decode_mb_cavlc` (frame pictures, 4:2:0, CAVLC).
    fn decode_mb_cavlc(&mut self, gb: &mut BitReader) -> H264Result<()> {
        let mb_xy = self.sl.mb_xy;
        let bd = self.bit_depth;
        let mut cbp: u32 = 0;
        if self.sl.sh.slice_type_nos != AV_PICTURE_TYPE_I {
            if self.sl.mb_skip_run == -1 {
                let mb_skip_run = gb.ue_long();
                if mb_skip_run > (self.mb_width * self.mb_height) as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.sl.mb_skip_run = mb_skip_run as i32;
            }
            if self.sl.mb_skip_run > 0 {
                self.sl.mb_skip_run -= 1;
                self.decode_mb_skip();
                return Ok(());
            }
            // C: `if (sl->mb_skip_run--)` - the value is decremented even
            // when it is 0, so the next MB re-reads mb_skip_run from the
            // bitstream when it reaches -1.
            self.sl.mb_skip_run -= 1;
        }
        self.sl.prev_mb_skipped = false;

        let mut mb_type = gb.ue31();
        let mut partition_count: u32 = 0;
        let mut intra = false;
        if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
            if mb_type < 23 {
                partition_count = B_MB_TYPE_INFO[mb_type as usize].partition_count as u32;
                mb_type = B_MB_TYPE_INFO[mb_type as usize].typ;
            } else {
                mb_type -= 23;
                intra = true;
            }
        } else if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_P {
            if mb_type < 5 {
                partition_count = P_MB_TYPE_INFO[mb_type as usize].partition_count as u32;
                mb_type = P_MB_TYPE_INFO[mb_type as usize].typ;
            } else {
                mb_type -= 5;
                intra = true;
            }
        } else {
            if self.sl.sh.slice_type == AV_PICTURE_TYPE_SI && mb_type != 0 {
                mb_type -= 1;
            }
            intra = true;
        }

        if intra {
            if mb_type > 25 {
                return Err(AVERROR_INVALIDDATA);
            }
            partition_count = 0;
            let info = I_MB_TYPE_INFO[mb_type as usize];
            cbp = info.cbp as u32;
            self.sl.intra16x16_pred_mode = info.pred_mode;
            mb_type = info.typ;
        }

        self.cur.as_mut().unwrap().slice_set(mb_xy, self.sl.slice_num);

        if mb_type & MB_TYPE_INTRA_PCM != 0 {
            let mb_size = MB_SIZES[self.cur_sps.as_ref().unwrap().chroma_format_idc as usize]
                * self.cur_sps.as_ref().unwrap().bit_depth_luma as usize;
            // align to byte boundary
            let n = (8 - (gb.bits_count() & 7)) & 7;
            gb.skip_bits(n as u32);
            if gb.bits_left() < mb_size as isize {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut raw = vec![0u8; mb_size / 8];
            gb.read_bytes(&mut raw);
            let (bd, hsub, vsub) = (self.bit_depth, self.hsub, self.vsub);
            let (mx, my) = (self.sl.mb_x * 16, self.sl.mb_y * 16);
            let pic = self.cur.as_mut().unwrap();
            pcm_samples_to_planes(pic, &raw, mb_size, bd, hsub, vsub, mx, my);
            pic.qscale_set(mb_xy, 0);
            pic.non_zero_count[mb_xy] = [16; 48];
            pic.mb_type_set(mb_xy, mb_type);
            return Ok(());
        }

        self.fill_decode_neighbors(mb_type);
        self.fill_decode_caches(mb_type);

        let mut dct8x8_allowed = self.cur_pps.as_ref().unwrap().transform_8x8_mode;

        // ---- mb_pred
        if is_intra(mb_type) {
            if is_intra4x4(mb_type) {
                let mut di = 1usize;
                if dct8x8_allowed && gb.get_bits1() != 0 {
                    mb_type |= MB_TYPE_8X8DCT;
                    di = 4;
                }
                let mut i = 0usize;
                while i < 16 {
                    let mut mode = self.pred_intra_mode(i);
                    if gb.get_bits1() == 0 {
                        let rem_mode = gb.get_bits(3) as usize;
                        mode = rem_mode + usize::from(rem_mode >= mode);
                    }
                    if di == 4 {
                        let b = SCAN8[i] as usize;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.sl.intra4x4_pred_mode_cache[b + dx + 8 * dy] = mode as i8;
                            }
                        }
                    } else {
                        self.sl.intra4x4_pred_mode_cache[SCAN8[i] as usize] = mode as i8;
                    }
                    i += di;
                }
                self.write_back_intra_pred_mode();
                let top = self.sl.top_samples_available;
                let left = self.sl.left_samples_available;
                Self::check_intra4x4_pred_mode(&mut self.sl.intra4x4_pred_mode_cache, top, left)?;
            } else {
                let top = self.sl.top_samples_available;
                let left = self.sl.left_samples_available;
                let m = self.sl.intra16x16_pred_mode;
                self.sl.intra16x16_pred_mode = Self::check_intra_pred_mode(m, top, left, false)?;
            }
            let top = self.sl.top_samples_available;
            let left = self.sl.left_samples_available;
            let mode = Self::check_intra_pred_mode(gb.ue31() as i32, top, left, true)?;
            self.sl.chroma_pred_mode = mode as usize;
        } else if partition_count == 4 {
            let mut sub_partition_count = [0u32; 4];
            if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
                for i in 0..4 {
                    let t = gb.ue31();
                    if t >= 13 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    sub_partition_count[i] = B_SUB_MB_TYPE_INFO[t as usize].partition_count as u32;
                    self.sl.sub_mb_type[i] = B_SUB_MB_TYPE_INFO[t as usize].typ;
                }
                if is_direct(
                    self.sl.sub_mb_type[0]
                        | self.sl.sub_mb_type[1]
                        | self.sl.sub_mb_type[2]
                        | self.sl.sub_mb_type[3],
                ) {
                    self.pred_direct_motion(&mut mb_type);
                    self.sl.ref_cache[0][SCAN8[4] as usize] = PART_NOT_AVAILABLE;
                    self.sl.ref_cache[1][SCAN8[4] as usize] = PART_NOT_AVAILABLE;
                    self.sl.ref_cache[0][SCAN8[12] as usize] = PART_NOT_AVAILABLE;
                    self.sl.ref_cache[1][SCAN8[12] as usize] = PART_NOT_AVAILABLE;
                }
            } else {
                for i in 0..4 {
                    let t = gb.ue31();
                    if t >= 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    sub_partition_count[i] = P_SUB_MB_TYPE_INFO[t as usize].partition_count as u32;
                    self.sl.sub_mb_type[i] = P_SUB_MB_TYPE_INFO[t as usize].typ;
                }
            }
            let mut reft = [[-1i32; 4]; 2];
            for list in 0..self.list_count as usize {
                let ref_count = if is_ref0(mb_type) { 1 } else { self.ref_count[list] };
                for i in 0..4 {
                    if is_direct(self.sl.sub_mb_type[i]) {
                        continue;
                    }
                    if is_dir(self.sl.sub_mb_type[i], 0, list) {
                        let tmp = if ref_count == 1 {
                            0
                        } else if ref_count == 2 {
                            (gb.get_bits1() ^ 1) as i32
                        } else {
                            let t = gb.ue31() as i32;
                            if t >= ref_count {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            t
                        };
                        reft[list][i] = tmp;
                    }
                }
            }
            if dct8x8_allowed {
                dct8x8_allowed = self.get_dct8x8_allowed();
            }
            for list in 0..self.list_count as usize {
                for i in 0..4 {
                    if is_direct(self.sl.sub_mb_type[i]) {
                        self.sl.ref_cache[list][SCAN8[4 * i] as usize] =
                            self.sl.ref_cache[list][SCAN8[4 * i] as usize + 1];
                        continue;
                    }
                    let r = reft[list][i];
                    for k in [SCAN8[4 * i] as usize, SCAN8[4 * i] as usize + 1, SCAN8[4 * i] as usize + 8, SCAN8[4 * i] as usize + 9] {
                        self.sl.ref_cache[list][k] = r as i8;
                    }
                    if is_dir(self.sl.sub_mb_type[i], 0, list) {
                        let sub_mb_type = self.sl.sub_mb_type[i];
                        let block_width = if sub_mb_type & (MB_TYPE_16X16 | MB_TYPE_16X8) != 0 { 2 } else { 1 };
                        for j in 0..sub_partition_count[i] as usize {
                            let index = 4 * i + block_width * j;
                            let rf = self.sl.ref_cache[list][SCAN8[index] as usize];
                            let (mut mx, mut my) = self.pred_motion(index, block_width, list, rf);
                            mx = (mx as u32).wrapping_add(gb.se() as u32) as i32;
                            my = (my as u32).wrapping_add(gb.se() as u32) as i32;
                            let base = SCAN8[index] as usize;
                            if sub_mb_type & MB_TYPE_16X16 != 0 {
                                self.sl.mv_cache[list][base + 1] = [mx as i16, my as i16];
                                self.sl.mv_cache[list][base + 8] = [mx as i16, my as i16];
                                self.sl.mv_cache[list][base + 9] = [mx as i16, my as i16];
                            } else if sub_mb_type & MB_TYPE_16X8 != 0 {
                                self.sl.mv_cache[list][base + 1] = [mx as i16, my as i16];
                            } else if sub_mb_type & MB_TYPE_8X16 != 0 {
                                self.sl.mv_cache[list][base + 8] = [mx as i16, my as i16];
                            }
                            self.sl.mv_cache[list][base] = [mx as i16, my as i16];
                        }
                    } else {
                        let base = SCAN8[4 * i] as usize;
                        for k in [base, base + 1, base + 8, base + 9] {
                            self.sl.mv_cache[list][k] = [0, 0];
                        }
                    }
                }
            }
        } else if is_direct(mb_type) {
            self.pred_direct_motion(&mut mb_type);
            let sps_d8 = self.cur_sps.as_ref().map(|s| s.direct_8x8_inference_flag).unwrap_or(true);
            if sps_d8 {
                dct8x8_allowed = dct8x8_allowed;
            } else {
                dct8x8_allowed = false;
            }
        } else {
            let mut i = 0usize;
            if is_16x16(mb_type) {
                for list in 0..self.list_count as usize {
                    if is_dir(mb_type, 0, list) {
                        let rc = self.ref_count[list];
                        let val = if rc == 1 {
                            0
                        } else if rc == 2 {
                            (gb.get_bits1() ^ 1) as i32
                        } else {
                            let v = gb.ue31() as i32;
                            if v >= rc {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            v
                        };
                        for y in 0..4 {
                            for x in 0..4 {
                                self.sl.ref_cache[list][SCAN8[0] as usize + x + 8 * y] = val as i8;
                            }
                        }
                    }
                }
                for list in 0..self.list_count as usize {
                    if is_dir(mb_type, 0, list) {
                        let rf = self.sl.ref_cache[list][SCAN8[0] as usize];
                        let (mut mx, mut my) = self.pred_motion(0, 4, list, rf);
                        mx = (mx as u32).wrapping_add(gb.se() as u32) as i32;
                        my = (my as u32).wrapping_add(gb.se() as u32) as i32;
                        for y in 0..4 {
                            for x in 0..4 {
                                self.sl.mv_cache[list][SCAN8[0] as usize + x + 8 * y] = [mx as i16, my as i16];
                            }
                        }
                    }
                }
            } else if is_16x8(mb_type) {
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        let val = if is_dir(mb_type, i, list) {
                            let rc = self.ref_count[list];
                            if rc == 1 {
                                0
                            } else if rc == 2 {
                                (gb.get_bits1() ^ 1) as i32
                            } else {
                                let v = gb.ue31() as i32;
                                if v >= rc {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                v
                            }
                        } else {
                            LIST_NOT_USED as i32
                        };
                        for y in 0..2 {
                            for x in 0..4 {
                                self.sl.ref_cache[list][SCAN8[0] as usize + x + 8 * y + 16 * i] = val as i8;
                            }
                        }
                    }
                }
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        let val = if is_dir(mb_type, i, list) {
                            let rf = self.sl.ref_cache[list][SCAN8[0] as usize + 16 * i];
                            let (mut mx, mut my) = self.pred_16x8_motion(8 * i, list, rf);
                            mx = (mx as u32).wrapping_add(gb.se() as u32) as i32;
                            my = (my as u32).wrapping_add(gb.se() as u32) as i32;
                            [mx as i16, my as i16]
                        } else {
                            [0, 0]
                        };
                        for y in 0..2 {
                            for x in 0..4 {
                                self.sl.mv_cache[list][SCAN8[0] as usize + x + 8 * y + 16 * i] = val;
                            }
                        }
                    }
                }
            } else {
                // 8x16
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        let val = if is_dir(mb_type, i, list) {
                            let rc = self.ref_count[list];
                            if rc == 1 {
                                0
                            } else if rc == 2 {
                                (gb.get_bits1() ^ 1) as i32
                            } else {
                                let v = gb.ue31() as i32;
                                if v >= rc {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                v
                            }
                        } else {
                            LIST_NOT_USED as i32
                        };
                        for y in 0..4 {
                            for x in 0..2 {
                                self.sl.ref_cache[list][SCAN8[0] as usize + 2 * i + x + 8 * y] = val as i8;
                            }
                        }
                    }
                }
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        let val = if is_dir(mb_type, i, list) {
                            let rf = self.sl.ref_cache[list][SCAN8[0] as usize + 2 * i];
                            let (mut mx, mut my) = self.pred_8x16_motion(i * 4, list, rf);
                            mx = (mx as u32).wrapping_add(gb.se() as u32) as i32;
                            my = (my as u32).wrapping_add(gb.se() as u32) as i32;
                            [mx as i16, my as i16]
                        } else {
                            [0, 0]
                        };
                        for y in 0..4 {
                            for x in 0..2 {
                                self.sl.mv_cache[list][SCAN8[0] as usize + 2 * i + x + 8 * y] = val;
                            }
                        }
                    }
                }
            }
            let _ = i;
            i = 0;
            let _ = i;
        }

        if is_inter(mb_type) {
            self.write_back_motion(mb_type);
        }

        if !is_intra16x16(mb_type) {
            let c = gb.ue().ok_or(AVERROR_INVALIDDATA)?;
            if c > 47 {
                return Err(AVERROR_INVALIDDATA);
            }
            cbp = if is_intra4x4(mb_type) {
                GOLOMB_TO_INTRA4X4_CBP[c as usize] as u32
            } else {
                GOLOMB_TO_INTER_CBP[c as usize] as u32
            };
        }

        {
            if dct8x8_allowed && (cbp & 15) != 0 && !is_intra(mb_type) {
                if gb.get_bits1() != 0 {
                    mb_type |= MB_TYPE_8X8DCT;
                }
            }
        }
        self.sl.cbp = cbp;
        {
            let pic = self.cur.as_mut().unwrap();
            pic.cbp_table[mb_xy] = cbp as u16;
            pic.mb_type_set(mb_xy, mb_type);
        }

        if cbp != 0 || is_intra16x16(mb_type) {
            let dquant = gb.se();
            self.sl.qscale = (self.sl.qscale as u32).wrapping_add(dquant as u32) as i32;
            let max_qp = 51 + 6 * (self.cur_sps.as_ref().unwrap().bit_depth_luma - 8);
            if (self.sl.qscale as u32) > max_qp as u32 {
                if self.sl.qscale < 0 {
                    self.sl.qscale += max_qp + 1;
                } else {
                    self.sl.qscale -= max_qp + 1;
                }
                if (self.sl.qscale as u32) > max_qp as u32 {
                    self.sl.qscale = max_qp;
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            let pps = self.cur_pps.clone().unwrap();
            self.sl.chroma_qp[0] = pps.chroma_qp(0, self.sl.qscale);
            self.sl.chroma_qp[1] = pps.chroma_qp(1, self.sl.qscale);

            let scan = self.scan_4x4();
            let scan8x8 = self.scan_8x8_cavlc();
            let ret = self.decode_luma_residual(gb, mb_type, cbp, 0, scan, scan8x8)?;
            self.cur.as_mut().unwrap().cbp_table[mb_xy] |= (ret as u16) << 12;
            if cbp & 0x30 != 0 {
                for chroma_idx in 0..2 {
                    let scan = CHROMA_DC_SCAN;
                    let base = (16 + 16 * chroma_idx) * 16;
                    let nnz = &mut self.sl.non_zero_count_cache;
                    let mb = &mut self.sl.mb;
                    decode_residual(
                        gb,
                        nnz,
                        &mut mb[base..base + 64],
                        CHROMA_DC_BLOCK_INDEX + chroma_idx,
                        &scan,
                        None,
                        4,
                        bd,
                    )?;
                }
            }
            if cbp & 0x20 != 0 {
                let pps = self.cur_pps.clone().unwrap();
                for chroma_idx in 0..2 {
                    let qmul = pps.dequant4_coeff[chroma_idx + 1
                        + if is_intra(mb_type) { 0 } else { 3 }]
                        [self.sl.chroma_qp[chroma_idx] as usize];
                    for i4x4 in 0..4 {
                        let index = 16 + 16 * chroma_idx + i4x4;
                        let base = (16 + 16 * chroma_idx) * 16 + i4x4 * 16;
                        let nnz = &mut self.sl.non_zero_count_cache;
                        let mb = &mut self.sl.mb;
                        decode_residual(gb, nnz, &mut mb[base..base + 16], index, &scan_1(), Some(&qmul), 15, bd)?;
                    }
                }
            } else {
                fill_nnz(&mut self.sl.non_zero_count_cache, 16, 0);
                fill_nnz(&mut self.sl.non_zero_count_cache, 32, 0);
            }
        } else {
            fill_nnz(&mut self.sl.non_zero_count_cache, 0, 0);
            fill_nnz(&mut self.sl.non_zero_count_cache, 16, 0);
            fill_nnz(&mut self.sl.non_zero_count_cache, 32, 0);
        }
        self.cur.as_mut().unwrap().qscale_set(mb_xy, self.sl.qscale);
        self.write_back_non_zero_count();
        Ok(())
    }

    /// `decode_luma_residual`: returns the reconstructed CBP bits used for
    /// deblocking nnz tracking.
    fn decode_luma_residual(
        &mut self,
        gb: &mut BitReader,
        mb_type: u32,
        cbp: u32,
        p: usize,
        scan: &[u8; 16],
        scan8x8: &[u8; 64],
    ) -> H264Result<u32> {
        let pps = self.cur_pps.clone().unwrap();
        let bd = self.bit_depth;
        let qscale = if p == 0 { self.sl.qscale } else { self.sl.chroma_qp[p - 1] };
        if is_intra16x16(mb_type) {
            self.sl.mb_luma_dc[p] = [0; 16];
            {
                let nnz = &mut self.sl.non_zero_count_cache;
                let dc = &mut self.sl.mb_luma_dc[p];
                decode_residual(gb, nnz, dc, LUMA_DC_BLOCK_INDEX + p, scan, None, 16, bd)?;
            }
            if cbp & 15 != 0 {
                for i8x8 in 0..4 {
                    for i4x4 in 0..4 {
                        let index = i4x4 + 4 * i8x8 + p * 16;
                        let base = index * 16;
                        let nnz = &mut self.sl.non_zero_count_cache;
                        let mb = &mut self.sl.mb;
                        decode_residual(
                            gb,
                            nnz,
                            &mut mb[base..base + 16],
                            index,
                            &scan[1..],
                            Some(&pps.dequant4_coeff[p][qscale as usize]),
                            15,
                            bd,
                        )?;
                    }
                }
                Ok(0xf)
            } else {
                for i8x8 in 0..4 {
                    for i4x4 in 0..4 {
                        let b = SCAN8[i4x4 + 4 * i8x8 + p * 16] as usize;
                        self.sl.non_zero_count_cache[b] = 0;
                    }
                }
                Ok(0)
            }
        } else {
            let cqm = if is_intra(mb_type) { 0 } else { 3 } + p;
            let mut new_cbp = 0u32;
            for i8x8 in 0..4 {
                if cbp & (1 << i8x8) != 0 {
                    if is_8x8dct(mb_type) {
                        for i4x4 in 0..4 {
                            let index = i4x4 + 4 * i8x8 + p * 16;
                            let base = 64 * i8x8 + 256 * p;
                            let nnz = &mut self.sl.non_zero_count_cache;
                            let mb = &mut self.sl.mb;
                            decode_residual(
                                gb,
                                nnz,
                                &mut mb[base..base + 64],
                                index,
                                &scan8x8[16 * i4x4..],
                                Some(&pps.dequant8_coeff[cqm][qscale as usize]),
                                16,
                                bd,
                            )?;
                        }
                        let b = SCAN8[4 * i8x8 + p * 16] as usize;
                        let v = self.sl.non_zero_count_cache[b] as u32
                            + self.sl.non_zero_count_cache[b + 1] as u32
                            + self.sl.non_zero_count_cache[b + 8] as u32
                            + self.sl.non_zero_count_cache[b + 9] as u32;
                        self.sl.non_zero_count_cache[b] = v as u8;
                        if v != 0 {
                            new_cbp |= 1 << i8x8;
                        }
                    } else {
                        for i4x4 in 0..4 {
                            let index = i4x4 + 4 * i8x8 + p * 16;
                            let base = index * 16;
                            let nnz = &mut self.sl.non_zero_count_cache;
                            let mb = &mut self.sl.mb;
                            decode_residual(
                                gb,
                                nnz,
                                &mut mb[base..base + 16],
                                index,
                                scan,
                                Some(&pps.dequant4_coeff[cqm][qscale as usize]),
                                16,
                                bd,
                            )?;
                            new_cbp |= (self.sl.non_zero_count_cache[SCAN8[index] as usize] as u32) << i8x8;
                        }
                    }
                } else {
                    let b = SCAN8[4 * i8x8 + p * 16] as usize;
                    self.sl.non_zero_count_cache[b] = 0;
                    self.sl.non_zero_count_cache[b + 1] = 0;
                    self.sl.non_zero_count_cache[b + 8] = 0;
                    self.sl.non_zero_count_cache[b + 9] = 0;
                }
            }
            Ok(new_cbp)
        }
    }

    /// `decode_mb_skip` for P and B slices.
    fn decode_mb_skip(&mut self) {
        let mb_xy = self.sl.mb_xy;
        self.cur.as_mut().unwrap().non_zero_count[mb_xy] = [0; 48];
        let mut mb_type = 0u32;
        if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
            // just for fill_caches; pred_direct_motion will set the real mb_type
            mb_type |= MB_TYPE_L0L1 | MB_TYPE_DIRECT2 | MB_TYPE_SKIP;
            if self.sl.sh.direct_spatial_mv_pred {
                self.fill_decode_neighbors(mb_type);
                self.fill_decode_caches(mb_type);
            }
            self.pred_direct_motion(&mut mb_type);
            mb_type |= MB_TYPE_SKIP;
        } else {
            mb_type |= MB_TYPE_16X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_SKIP;
            self.fill_decode_neighbors(mb_type);
            self.pred_pskip_motion();
        }
        self.write_back_motion(mb_type);
        let pic = self.cur.as_mut().unwrap();
        pic.mb_type_set(mb_xy, mb_type);
        pic.qscale_set(mb_xy, self.sl.qscale);
        pic.slice_set(mb_xy, self.sl.slice_num);
        self.sl.prev_mb_skipped = true;
    }

    /// 4x4 zigzag scan (transposed) or the q0 variant.
    fn scan_4x4(&self) -> &'static [u8; 16] {
        let tb = self.cur_sps.as_ref().map(|s| s.transform_bypass).unwrap_or(false);
        if self.sl.qscale != 0 || !tb {
            &SCAN_TABLES.get_or_init(init_scan_tables).zigzag
        } else {
            &ZIGZAG_SCAN
        }
    }

    /// 8x8 CAVLC scan or the q0 variant.
    fn scan_8x8_cavlc(&self) -> &'static [u8; 64] {
        let tb = self.cur_sps.as_ref().map(|s| s.transform_bypass).unwrap_or(false);
        if self.sl.qscale != 0 || !tb {
            &SCAN_TABLES.get_or_init(init_scan_tables).zigzag8x8_cavlc
        } else {
            &ZIGZAG_SCAN8X8_CAVLC
        }
    }
}

/// `scan` + 1 for chroma AC blocks.
fn scan_1() -> [u8; 15] {
    let s = SCAN_TABLES.get_or_init(init_scan_tables).zigzag;
    let mut out = [0u8; 15];
    out.copy_from_slice(&s[1..]);
    out
}

/// `fill_rectangle(&nnz_cache[scan8[base]], 4, 4, 8, v, 1)`.
fn fill_nnz(cache: &mut [u8; 15 * 8], base: usize, v: u8) {
    let b = SCAN8[base] as usize;
    for y in 0..4 {
        for x in 0..4 {
            cache[b + x + 8 * y] = v;
        }
    }
}

struct ScanTables {
    zigzag: [u8; 16],
    zigzag8x8: [u8; 64],
    zigzag8x8_cavlc: [u8; 64],
}

static SCAN_TABLES: std::sync::OnceLock<ScanTables> = std::sync::OnceLock::new();

#[inline]
fn transpose4(x: u8) -> u8 {
    (x >> 2) | ((x << 2) & 0xF)
}

#[inline]
fn transpose8(x: u8) -> u8 {
    (x >> 3) | ((x & 7) << 3)
}

fn init_scan_tables() -> ScanTables {
    let mut zigzag = [0u8; 16];
    for i in 0..16 {
        zigzag[i] = transpose4(ZIGZAG_SCAN[i]);
    }
    let mut zigzag8x8 = [0u8; 64];
    let mut zigzag8x8_cavlc = [0u8; 64];
    for i in 0..64 {
        zigzag8x8[i] = transpose8(ZIGZAG_DIRECT[i]);
        zigzag8x8_cavlc[i] = transpose8(ZIGZAG_SCAN8X8_CAVLC[i]);
    }
    ScanTables { zigzag, zigzag8x8, zigzag8x8_cavlc }
}

// ===========================================================================
// Macroblock reconstruction (h264_mb.c / h264_mb_template.c)
// ===========================================================================

impl H264Decoder {
    #[inline]
    fn luma_origin(&self) -> usize {
        let s = self.cur.as_ref().unwrap().planes[0].stride;
        BORDER * s + BORDER
    }

    #[inline]
    fn chroma_origin(&self) -> usize {
        let s = self.cur.as_ref().unwrap().planes[1].stride;
        BORDER * s + BORDER
    }

    #[inline]
    fn luma_block_off(&self, i: usize) -> usize {
        // block_offset[i] = 4*((scan8[i]-scan8[0])&7) + 4*linesize*((scan8[i]-scan8[0])>>3)
        let d = SCAN8[i] as usize - SCAN8[0] as usize;
        (d & 7) * 4 + (d >> 3) * 4 * self.sl.mb_linesize
    }

    #[inline]
    fn chroma_block_off(&self, k: usize) -> usize {
        (k & 1) * 4 + (k >> 1) * 4 * self.sl.mb_uvlinesize
    }

    /// `hl_decode_mb_predict_luma`.
    fn hl_decode_mb_predict_luma(&mut self, mb_type: u32) {
        if self.sl.mb_xy == 0 {
            if is_intra4x4(mb_type) {
                let mut v = String::new();
                for i in 0..16 {
                    v.push_str(&format!("{},{} ", self.sl.intra4x4_pred_mode_cache[SCAN8[i] as usize], self.sl.non_zero_count_cache[SCAN8[i] as usize]));
                }
            }
        }
        let pps = self.cur_pps.clone().unwrap();
        let qscale = self.sl.qscale;
        let bd = self.bit_depth;
        let ls = self.sl.mb_linesize;
        let mbx = self.sl.mb_x * 16;
        let mby = self.sl.mb_y * 16;
        if is_intra4x4(mb_type) {
            if is_8x8dct(mb_type) {
                for i in (0..16).step_by(4) {
                    let dir = self.sl.intra4x4_pred_mode_cache[SCAN8[i] as usize] as usize;
                    let topleft = (self.sl.topleft_samples_available << i) & 0x8000;
                    let topright = (self.sl.topright_samples_available << i) & 0x4000;
                    let off = self.luma_block_off(i) + mby * ls + mbx + self.luma_origin();
                    {
                        let plane = &mut self.cur.as_mut().unwrap().planes[0];
                        pred8x8l(&mut plane.data, off, ls, dir, topleft != 0, topright != 0, bd);
                    }
                    let nnz = self.sl.non_zero_count_cache[SCAN8[i] as usize] as usize;
                    if nnz != 0 {
                        let block_base = i * 16;
                        let mut b = [0i32; 64];
                        b.copy_from_slice(&self.sl.mb[block_base..block_base + 64]);
                        let plane = &mut self.cur.as_mut().unwrap().planes[0];
                        if nnz == 1 && b[0] != 0 {
                            idct8_dc_add(&mut plane.data, off, ls, &mut b, bd);
                        } else {
                            idct8_add(&mut plane.data, off, ls, &mut b, bd);
                        }
                        self.sl.mb[block_base..block_base + 64].copy_from_slice(&b);
                    }
                }
            } else {
                for i in 0..16 {
                    let dir = self.sl.intra4x4_pred_mode_cache[SCAN8[i] as usize] as usize;
                    let off = self.luma_block_off(i) + mby * ls + mbx + self.luma_origin();
                    let tr = if dir == DIAG_DOWN_LEFT_PRED || dir == VERT_LEFT_PRED {
                        let avail = (self.sl.topright_samples_available << i) & 0x8000;
                        let plane = &self.cur.as_ref().unwrap().planes[0];
                        if avail == 0 {
                            let v = plane.data[off + 3 - ls];
                            [v; 4]
                        } else {
                            let o = off + 4 - ls;
                            [plane.data[o], plane.data[o + 1], plane.data[o + 2], plane.data[o + 3]]
                        }
                    } else {
                        [0; 4]
                    };
                    {
                        let plane = &mut self.cur.as_mut().unwrap().planes[0];
                        pred4x4(&mut plane.data, off, ls, dir, tr, bd);
                    }
                    let nnz = self.sl.non_zero_count_cache[SCAN8[i] as usize] as usize;
                    if nnz != 0 {
                        let base = i * 16;
                        let mut b = [0i32; 16];
                        b.copy_from_slice(&self.sl.mb[base..base + 16]);
                        let plane = &mut self.cur.as_mut().unwrap().planes[0];
                        if nnz == 1 && b[0] != 0 {
                            idct_dc_add(&mut plane.data, off, ls, &mut b, bd);
                        } else {
                            idct_add(&mut plane.data, off, ls, &mut b, bd);
                        }
                        self.sl.mb[base..base + 16].copy_from_slice(&b);
                    }
                }
            }
        } else {
            // I16x16
            let off = mby * ls + mbx + self.luma_origin();
            let mode = self.sl.intra16x16_pred_mode as usize;
            {
                let plane = &mut self.cur.as_mut().unwrap().planes[0];
                pred16x16(&mut plane.data, off, ls, mode, bd);
            }
            if self.sl.non_zero_count_cache[SCAN8[LUMA_DC_BLOCK_INDEX] as usize] != 0 {
                let mut out = self.sl.mb;
                luma_dc_dequant_idct(&mut out, &self.sl.mb_luma_dc[0], pps.dequant4_coeff[0][qscale as usize][0] as i32, bd);
                self.sl.mb = out;
            }
        }
    }

    /// `hl_decode_mb_idct_luma`.
    fn hl_decode_mb_idct_luma(&mut self, mb_type: u32) {
        if is_intra4x4(mb_type) {
            return;
        }
        let ls = self.sl.mb_linesize;
        let mbx = self.sl.mb_x * 16;
        let mby = self.sl.mb_y * 16;
        let bd = self.bit_depth;
        let mut luma = |i: usize, mut b: [i32; 16], dc_first: bool, h: &mut Self| {
            let off = h.luma_block_off(i) + mby * ls + mbx + h.luma_origin();
            let plane = &mut h.cur.as_mut().unwrap().planes[0];
            if dc_first {
                idct_dc_add(&mut plane.data, off, ls, &mut b, bd);
            } else {
                idct_add(&mut plane.data, off, ls, &mut b, bd);
            }
            h.sl.mb[i * 16..i * 16 + 16].copy_from_slice(&b);
        };
        if is_intra16x16(mb_type) {
            for i in 0..16 {
                let nnz = self.sl.non_zero_count_cache[SCAN8[i] as usize] as usize;
                let mut b = [0i32; 16];
                b.copy_from_slice(&self.sl.mb[i * 16..i * 16 + 16]);
                if nnz != 0 {
                    luma(i, b, false, self);
                } else if b[0] != 0 {
                    luma(i, b, true, self);
                }
            }
        } else if self.sl.cbp & 15 != 0 {
            if is_8x8dct(mb_type) {
                for i in (0..16).step_by(4) {
                    let nnz = self.sl.non_zero_count_cache[SCAN8[i] as usize] as usize;
                    if nnz != 0 {
                        let base = i * 16;
                        let mut b = [0i32; 64];
                        b.copy_from_slice(&self.sl.mb[base..base + 64]);
                        let off = self.luma_block_off(i) + mby * ls + mbx + self.luma_origin();
                        let plane = &mut self.cur.as_mut().unwrap().planes[0];
                        if nnz == 1 && b[0] != 0 {
                            idct8_dc_add(&mut plane.data, off, ls, &mut b, bd);
                        } else {
                            idct8_add(&mut plane.data, off, ls, &mut b, bd);
                        }
                        self.sl.mb[base..base + 64].copy_from_slice(&b);
                    }
                }
            } else {
                for i in 0..16 {
                    let nnz = self.sl.non_zero_count_cache[SCAN8[i] as usize] as usize;
                    let mut b = [0i32; 16];
                    b.copy_from_slice(&self.sl.mb[i * 16..i * 16 + 16]);
                    if nnz != 0 {
                        if nnz == 1 && b[0] != 0 {
                            luma(i, b, true, self);
                        } else {
                            luma(i, b, false, self);
                        }
                    }
                }
            }
        }
    }

    /// `ff_h264_hl_decode_mb` for 4:2:0 8-bit (unified simple/complex path).
    fn hl_decode_mb(&mut self) {
        let mb_xy = self.sl.mb_xy;
        let mb_type = self.cur.as_ref().unwrap().mb_type_at(mb_xy as isize);
        if is_intra_pcm(mb_type) {
            // PCM samples were copied straight to the planes by the MB
            // decoder (h264_mb_template.c does this in hl_decode_mb).
            return;
        }
        self.sl.mb_linesize = self.cur.as_ref().unwrap().planes[0].stride;
        self.sl.mb_uvlinesize = self.cur.as_ref().unwrap().planes[1].stride;
        let (mbx, mby) = (self.sl.mb_x * 16, self.sl.mb_y * 16);

        if is_intra(mb_type) {
            let mode = self.sl.chroma_pred_mode;
            let bd = self.bit_depth;
            for p in 1..3 {
                let off = (mby / 2) * self.sl.mb_uvlinesize + mbx / 2 + self.chroma_origin();
                let plane = &mut self.cur.as_mut().unwrap().planes[p];
                pred8x8(&mut plane.data, off, self.sl.mb_uvlinesize, mode, bd);
            }
            self.hl_decode_mb_predict_luma(mb_type);
        } else {
            self.hl_motion_420();
        }

        self.hl_decode_mb_idct_luma(mb_type);

        if self.sl.cbp & 0x30 != 0 {
            let pps = self.cur_pps.clone().unwrap();
            let intra = is_intra(mb_type);
            let qp = [self.sl.chroma_qp[0], self.sl.chroma_qp[1]];
            if self.sl.non_zero_count_cache[SCAN8[CHROMA_DC_BLOCK_INDEX] as usize] != 0 {
                let qmul = pps.dequant4_coeff[if intra { 1 } else { 4 }][qp[0] as usize][0] as i32;
                chroma_dc_dequant_idct(&mut self.sl.mb, 256, qmul, self.bit_depth);
            }
            if self.sl.non_zero_count_cache[SCAN8[CHROMA_DC_BLOCK_INDEX + 1] as usize] != 0 {
                let qmul = pps.dequant4_coeff[if intra { 2 } else { 5 }][qp[1] as usize][0] as i32;
                chroma_dc_dequant_idct(&mut self.sl.mb, 512, qmul, self.bit_depth);
            }
            let uvls = self.sl.mb_uvlinesize;
            let (cbx, cby) = (mbx / 2, mby / 2);
            for j in 0..2 {
                for k in 0..4 {
                    let i = (j + 1) * 16 + k;
                    let nnz = self.sl.non_zero_count_cache[SCAN8[i] as usize] as usize;
                    let mut b = [0i32; 16];
                    b.copy_from_slice(&self.sl.mb[i * 16..i * 16 + 16]);
                    if nnz != 0 {
                        let off = (cby + (k >> 1) * 4) * uvls + cbx + (k & 1) * 4 + self.chroma_origin();
                        let plane = &mut self.cur.as_mut().unwrap().planes[j + 1];
                        idct_add(&mut plane.data, off, uvls, &mut b, self.bit_depth);
                        self.sl.mb[i * 16..i * 16 + 16].copy_from_slice(&b);
                    } else if b[0] != 0 {
                        let off = (cby + (k >> 1) * 4) * uvls + cbx + (k & 1) * 4 + self.chroma_origin();
                        let plane = &mut self.cur.as_mut().unwrap().planes[j + 1];
                        idct_dc_add(&mut plane.data, off, uvls, &mut b, self.bit_depth);
                        self.sl.mb[i * 16..i * 16 + 16].copy_from_slice(&b);
                    }
                }
            }
        }
    }
}

// ===========================================================================
// Motion compensation (h264_mb.c mc_part / h264_mc_template.c)
// ===========================================================================

impl H264Decoder {
    /// `mc_dir_part`: predict one partition from one reference into either the
    /// frame planes or the bi-prediction scratchpad.
    #[allow(clippy::too_many_arguments)]
    fn mc_dir_part(
        &mut self,
        pic_idx: usize,
        n: usize,
        square: bool,
        height: usize,
        delta: usize,
        list: usize,
        dest_y: usize,
        dest_cb: usize,
        dest_cr: usize,
        src_x_offset: usize,
        src_y_offset: usize,
        size: usize,
        chroma_w: usize,
        scratch: bool,
    ) {
        let bd = self.bit_depth;
        let mx = self.sl.mv_cache[list][SCAN8[n] as usize][0] as i32 + src_x_offset as i32 * 8;
        let my = self.sl.mv_cache[list][SCAN8[n] as usize][1] as i32 + src_y_offset as i32 * 8;
        let luma_xy = ((mx & 3) + ((my & 3) << 2)) as usize;
        let full_mx = mx >> 2;
        let full_my = my >> 2;
        let pic_width = 16 * self.mb_width;
        let pic_height = 16 * self.mb_height;
        let extra_width = if mx & 7 != 0 { -3 } else { 0 };
        let extra_height = if my & 7 != 0 { -3 } else { 0 };
        let emu = full_mx < -extra_width
            || full_my < -extra_height
            || full_mx + 16 > pic_width as i32 + extra_width
            || full_my + 16 > pic_height as i32 + extra_height;
        let mb_ls = self.sl.mb_linesize;
        let mb_uvls = self.sl.mb_uvlinesize;

        // Destination geometry: the bi-pred scratchpad mirrors the C layout
        // (chroma at the start, luma at 16*uvlinesize) and uses the frame
        // linesizes, so partition deltas apply unchanged.
        let (d_y, ls) = if scratch { (16 * mb_uvls, mb_ls) } else { (dest_y, mb_ls) };
        let (d_cb, d_cr, uvls) = if scratch {
            (0usize, 8usize, mb_uvls)
        } else {
            (dest_cb, dest_cr, mb_uvls)
        };

        let ref_plane0 = &self.pool[pic_idx].planes[0];
        let ref_stride0 = ref_plane0.stride;
        if emu {
            let origin = BORDER * ref_stride0 + BORDER;
            let sl = &mut self.sl;
            emulated_edge_mc(
                &mut sl.edge_emu_buffer,
                mb_ls,
                &ref_plane0.data[origin..],
                ref_stride0,
                0,
                16 + 5,
                16 + 5,
                full_mx - 2,
                full_my - 2,
                pic_width as i32,
                pic_height as i32,
            );
            let src = std::mem::take(&mut self.sl.edge_emu_buffer);
            if scratch {
                put_qpel(&mut self.sl.bipred_scratchpad, d_y, ls, &src, 2 + 2 * mb_ls, mb_ls, size16(size), luma_xy, bd);
                if !square {
                    put_qpel(&mut self.sl.bipred_scratchpad, d_y + delta, ls, &src, 2 + 2 * mb_ls + delta, mb_ls, size16(size), luma_xy, bd);
                }
            } else {
                put_qpel(&mut self.cur.as_mut().unwrap().planes[0].data, d_y, ls, &src, 2 + 2 * mb_ls, mb_ls, size16(size), luma_xy, bd);
                if !square {
                    put_qpel(&mut self.cur.as_mut().unwrap().planes[0].data, d_y + delta, ls, &src, 2 + 2 * mb_ls + delta, mb_ls, size16(size), luma_xy, bd);
                }
            }
            self.sl.edge_emu_buffer = src;
        } else {
            let soff = ref_plane0.idx(full_mx as isize, full_my as isize);
            let src = &ref_plane0.data;
            if scratch {
                put_qpel(&mut self.sl.bipred_scratchpad, d_y, ls, src, soff, ref_stride0, size16(size), luma_xy, bd);
                if !square {
                    put_qpel(&mut self.sl.bipred_scratchpad, d_y + delta, ls, src, soff + delta, ref_stride0, size16(size), luma_xy, bd);
                }
            } else {
                put_qpel(&mut self.cur.as_mut().unwrap().planes[0].data, d_y, ls, src, soff, ref_stride0, size16(size), luma_xy, bd);
                if !square {
                    put_qpel(&mut self.cur.as_mut().unwrap().planes[0].data, d_y + delta, ls, src, soff + delta, ref_stride0, size16(size), luma_xy, bd);
                }
            }
        }

        // Chroma (4:2:0).
        let ysh = 3usize;
        let my_c = my;
        let emu_c = emu;
        let chroma_h = height >> 1;
        for p in 1..3usize {
            let ref_plane = &self.pool[pic_idx].planes[p];
            let rstride = ref_plane.stride;
            let soff = ref_plane.idx((mx >> 3) as isize, (my_c >> ysh) as isize);
            let x = mx & 7;
            let y = my_c & 7;
            let dest = if scratch {
                if p == 1 { d_cb } else { d_cr }
            } else if p == 1 {
                dest_cb
            } else {
                dest_cr
            };
            if emu_c {
                let origin = BORDER * rstride + BORDER;
                let sl = &mut self.sl;
                emulated_edge_mc(
                    &mut sl.edge_emu_buffer,
                    mb_uvls,
                    &ref_plane.data[origin..],
                    rstride,
                    0,
                    9,
                    9,
                    mx >> 3,
                    my_c >> ysh,
                    (pic_width >> 1) as i32,
                    (pic_height >> 1) as i32,
                );
                let src = std::mem::take(&mut self.sl.edge_emu_buffer);
                if scratch {
                    put_chroma(&mut self.sl.bipred_scratchpad, dest, uvls, &src, 0, mb_uvls, chroma_w, chroma_h, x, y, bd);
                } else {
                    put_chroma(&mut self.cur.as_mut().unwrap().planes[p].data, dest, uvls, &src, 0, mb_uvls, chroma_w, chroma_h, x, y, bd);
                }
                self.sl.edge_emu_buffer = src;
            } else if scratch {
                put_chroma(&mut self.sl.bipred_scratchpad, dest, uvls, &ref_plane.data, soff, rstride, chroma_w, chroma_h, x, y, bd);
            } else {
                put_chroma(&mut self.cur.as_mut().unwrap().planes[p].data, dest, uvls, &ref_plane.data, soff, rstride, chroma_w, chroma_h, x, y, bd);
            }
        }
    }

    /// Reference picture index for `list` of partition `n` (or None).
    fn ref_pic_index(&self, list: usize, n: usize) -> Option<usize> {
        let refn = self.sl.ref_cache[list][SCAN8[n] as usize];
        if refn < 0 {
            return None;
        }
        self.ref_list[list]
            .get(refn as usize)
            .and_then(|e| e.parent)
    }

    /// `mc_part`: predict one partition (list0 and/or list1, weighted).
    #[allow(clippy::too_many_arguments)]
    fn mc_part(
        &mut self,
        n: usize,
        square: bool,
        height: usize,
        delta: usize,
        x_offset: usize,
        y_offset: usize,
        size: usize,
        chroma_w: usize,
        list0: bool,
        list1: bool,
    ) {
        if !list0 && !list1 {
            return;
        }
        let ls = self.sl.mb_linesize;
        let uvls = self.sl.mb_uvlinesize;
        let mbx = self.sl.mb_x;
        let mby = self.sl.mb_y;
        let dest_y = mbx * 16 + mby * 16 * ls + 2 * x_offset + 2 * y_offset * ls + self.luma_origin();
        let dest_cb = mbx * 8 + mby * 8 * uvls + x_offset + y_offset * uvls + self.chroma_origin();
        let dest_cr = dest_cb;
        let src_x = x_offset + 8 * mbx;
        let src_y = y_offset + 8 * mby;

        let use_weight = self.sl.sh.use_weight;
        let weighted = if use_weight == 1 {
            true
        } else if use_weight == 2 && list0 && list1 {
            let refn0 = self.sl.ref_cache[0][SCAN8[n] as usize].max(0) as usize;
            let refn1 = self.sl.ref_cache[1][SCAN8[n] as usize].max(0) as usize;
            let iw = self.sl.implicit_weight[((refn0.min(47) * 48 + refn1.min(47)) * 2)
                + (self.sl.mb_y & 1)];
            iw != 32
        } else {
            false
        };

        let pic0 = if list0 { self.ref_pic_index(0, n) } else { None };
        let pic1 = if list1 { self.ref_pic_index(1, n) } else { None };
        if !weighted {
            if let Some(p) = pic0 {
                self.mc_dir_part(p, n, square, height, delta, 0, dest_y, dest_cb, dest_cr, src_x, src_y, size, chroma_w, false);
            }
            if let Some(p) = pic1 {
                if list0 && pic0.is_some() {
                    // Average list1 with list0 already in the destination.
                    self.mc_dir_part(p, n, square, height, delta, 1, dest_y, dest_cb, dest_cr, src_x, src_y, size, chroma_w, true);
                    self.avg_scratch_into_dest(dest_y, dest_cb, dest_cr, size, square, delta, height, chroma_w);
                } else {
                    self.mc_dir_part(p, n, square, height, delta, 1, dest_y, dest_cb, dest_cr, src_x, src_y, size, chroma_w, false);
                }
            }
            return;
        }

        // Weighted prediction.
        // The C weight functions are selected per partition: luma always
        // covers the full partition width (16 for 16x16/16x8, 8 for
        // 8x16/8x8/8x4, 4 for 4x8/4x4).
        let lw = if !square && delta < ls { size16(size) * 2 } else { size16(size) };
        if let (true, Some(p0), Some(p1)) = (list0, pic0, pic1) {
            self.mc_dir_part(p0, n, square, height, delta, 0, dest_y, dest_cb, dest_cr, src_x, src_y, size, chroma_w, false);
            self.mc_dir_part(p1, n, square, height, delta, 1, dest_y, dest_cb, dest_cr, src_x, src_y, size, chroma_w, true);
            let refn0 = self.sl.ref_cache[0][SCAN8[n] as usize].max(0) as usize;
            let refn1 = self.sl.ref_cache[1][SCAN8[n] as usize].max(0) as usize;
            let (log2, wd, ws, off) = if use_weight == 2 {
                let w0 = self.sl.implicit_weight[((refn0.min(47) * 48 + refn1.min(47)) * 2)
                    + (self.sl.mb_y & 1)];
                (5, w0, 64 - w0, 0)
            } else {
                let sh = &self.sl.sh;
                (
                    sh.luma_log2_weight_denom,
                    sh.luma_weight[refn0.min(47)][0][0],
                    sh.luma_weight[refn1.min(47)][1][0],
                    sh.luma_weight[refn0.min(47)][0][1] + sh.luma_weight[refn1.min(47)][1][1],
                )
            };
            let (w0) = if use_weight == 2 {
                self.sl.implicit_weight[((refn0.min(47) * 48 + refn1.min(47)) * 2)
                    + (self.sl.mb_y & 1)]
            } else {
                0
            };
            let scratch = std::mem::take(&mut self.sl.bipred_scratchpad);
            {
                let uvls = self.sl.mb_uvlinesize;
                let plane = &mut self.cur.as_mut().unwrap().planes[0];
                biweight_pixels(&mut plane.data, dest_y, ls, &scratch, 16 * uvls, ls, lw, height, log2, wd, ws, off, self.bit_depth);
            }
            for p in 0..2usize {
                let (wd, ws, off, clog2) = if use_weight == 2 {
                    (w0, 64 - w0, 0, 5)
                } else {
                    let sh = &self.sl.sh;
                    (
                        sh.chroma_weight[refn0.min(47)][0][p][0],
                        sh.chroma_weight[refn1.min(47)][1][p][0],
                        sh.chroma_weight[refn0.min(47)][0][p][1] + sh.chroma_weight[refn1.min(47)][1][p][1],
                        sh.chroma_log2_weight_denom,
                    )
                };
                let so = if p == 0 { 0 } else { 8 };
                let uvls = self.sl.mb_uvlinesize;
                let plane = &mut self.cur.as_mut().unwrap().planes[p + 1];
                biweight_pixels(&mut plane.data, dest_cb, uvls, &scratch, so, uvls, chroma_w, height >> 1, clog2, wd, ws, off, self.bit_depth);
            }
            self.sl.bipred_scratchpad = scratch;
        } else {
            // Only one list used (explicit weighting).
            let (list, p) = if let Some(p) = pic0 { (0usize, p) } else if let Some(p) = pic1 { (1usize, p) } else { return };
            self.mc_dir_part(p, n, square, height, delta, list, dest_y, dest_cb, dest_cr, src_x, src_y, size, chroma_w, false);
            let refn = self.sl.ref_cache[list][SCAN8[n] as usize].max(0) as usize;
            let sh = &self.sl.sh;
            let log2 = sh.luma_log2_weight_denom;
            let w = sh.luma_weight[refn.min(47)][list][0];
            let o = sh.luma_weight[refn.min(47)][list][1];
            let plane = &mut self.cur.as_mut().unwrap().planes[0];
            weight_pixels(&mut plane.data, dest_y, ls, lw, height, log2, w, o, self.bit_depth);
            {
                let clog2 = sh.chroma_log2_weight_denom;
                for p in 0..2 {
                    let cw = sh.chroma_weight[refn.min(47)][list][p][0];
                    let co = sh.chroma_weight[refn.min(47)][list][p][1];
                    let plane = &mut self.cur.as_mut().unwrap().planes[p + 1];
                    weight_pixels(&mut plane.data, dest_cb, uvls, chroma_w, height >> 1, clog2, cw, co, self.bit_depth);
                }
            }
        }
    }

    /// Average the bi-pred scratchpad into the destination, for the exact
    /// luma block(s) of the partition (the second block at `delta` when the
    /// partition is not square) and the chroma block.
    fn avg_scratch_into_dest(&mut self, dest_y: usize, dest_cb: usize, dest_cr: usize, size: usize, square: bool, delta: usize, height: usize, chroma_w: usize) {
        let ls = self.sl.mb_linesize;
        let uvls = self.sl.mb_uvlinesize;
        let w = size16(size);
        // Each qpel call covers size x size; square partitions cover the
        // whole partition in one call, otherwise two calls at `delta`.
        let bh = if square { height } else { w };
        let scratch = std::mem::take(&mut self.sl.bipred_scratchpad);
        {
            let plane = &mut self.cur.as_mut().unwrap().planes[0];
            for half in 0..if square { 1 } else { 2 } {
                for y in 0..bh {
                    for x in 0..w {
                        let d = dest_y + half * delta + y * ls + x;
                        let s = 16 * uvls + half * delta + y * ls + x;
                        plane.data[d] = rnd_avg(plane.data[d], scratch[s]);
                    }
                }
            }
            for p in 0..2usize {
                let off = if p == 0 { dest_cb } else { dest_cr };
                let so = if p == 0 { 0 } else { 8 };
                let plane = &mut self.cur.as_mut().unwrap().planes[p + 1];
                for y in 0..(height >> 1) {
                    for x in 0..chroma_w {
                        let d = off + y * uvls + x;
                        plane.data[d] = rnd_avg(plane.data[d], scratch[so + y * uvls + x]);
                    }
                }
            }
        }
        self.sl.bipred_scratchpad = scratch;
    }

    /// `hl_motion_420`: motion compensation for the whole macroblock.
    fn hl_motion_420(&mut self) {
        let mb_type = self.cur.as_ref().unwrap().mb_type_at(self.sl.mb_xy as isize);
        if is_16x16(mb_type) {
            let l0 = is_dir(mb_type, 0, 0);
            let l1 = is_dir(mb_type, 0, 1);
            self.mc_part(0, true, 16, 0, 0, 0, 0, 8, l0, l1);
        } else if is_16x8(mb_type) {
            let l00 = is_dir(mb_type, 0, 0);
            let l10 = is_dir(mb_type, 0, 1);
            let l01 = is_dir(mb_type, 1, 0);
            let l11 = is_dir(mb_type, 1, 1);
            self.mc_part(0, false, 8, 8, 0, 0, 1, 8, l00, l10);
            self.mc_part(8, false, 8, 8, 0, 4, 1, 8, l01, l11);
        } else if is_8x16(mb_type) {
            let l00 = is_dir(mb_type, 0, 0);
            let l10 = is_dir(mb_type, 0, 1);
            let l01 = is_dir(mb_type, 1, 0);
            let l11 = is_dir(mb_type, 1, 1);
            let delta = 8 * self.sl.mb_linesize;
            self.mc_part(0, false, 16, delta, 0, 0, 1, 4, l00, l10);
            self.mc_part(4, false, 16, delta, 4, 0, 1, 4, l01, l11);
        } else {
            for i in 0..4 {
                let sub_mb_type = self.sl.sub_mb_type[i];
                let n = 4 * i;
                let x_offset = (i & 1) << 2;
                let y_offset = (i & 2) << 1;
                let l0 = is_dir(sub_mb_type, 0, 0);
                let l1 = is_dir(sub_mb_type, 0, 1);
                if sub_mb_type & MB_TYPE_16X16 != 0 {
                    self.mc_part(n, true, 8, 0, x_offset, y_offset, 1, 4, l0, l1);
                } else if sub_mb_type & MB_TYPE_16X8 != 0 {
                    self.mc_part(n, false, 4, 4, x_offset, y_offset, 2, 4, l0, l1);
                    self.mc_part(n + 2, false, 4, 4, x_offset, y_offset + 2, 2, 4, l0, l1);
                } else if sub_mb_type & MB_TYPE_8X16 != 0 {
                    let delta = 4 * self.sl.mb_linesize;
                    self.mc_part(n, false, 8, delta, x_offset, y_offset, 2, 2, l0, l1);
                    self.mc_part(n + 1, false, 8, delta, x_offset + 2, y_offset, 2, 2, l0, l1);
                } else {
                    for j in 0..4 {
                        let sub_x = x_offset + 2 * (j & 1);
                        let sub_y = y_offset + (j & 2);
                        self.mc_part(n + j, true, 4, 0, sub_x, sub_y, 2, 2, l0, l1);
                    }
                }
            }
        }
    }
}

/// Map the qpel "size class" (0 = 16x16, 1 = 8x8, 2 = 4x4) to the block side.
#[inline]
fn size16(size: usize) -> usize {
    match size {
        0 => 16,
        1 => 8,
        _ => 4,
    }
}

// ===========================================================================
// Deblocking (h264dsp_template.c filters + h264_loopfilter.c driver)
// ===========================================================================

/// `h264_loop_filter_luma` (8-bit).
#[allow(clippy::too_many_arguments)]
fn lf_luma(dst: &mut [Sample], mut off: usize, xstride: usize, ystride: usize, inner_iters: usize, alpha: i32, beta: i32, tc0: &[i8; 4], bd: u32) {
    let alpha = alpha << (bd - 8);
    let beta = beta << (bd - 8);
    for i in 0..4 {
        let tc_orig = (tc0[i] as i32) << (bd - 8);
        if tc_orig < 0 {
            off += inner_iters * ystride;
            continue;
        }
        for _ in 0..inner_iters {
            let p0 = dst[off - xstride] as i32;
            let p1 = dst[off - 2 * xstride] as i32;
            let p2 = dst[off - 3 * xstride] as i32;
            let q0 = dst[off] as i32;
            let q1 = dst[off + xstride] as i32;
            let q2 = dst[off + 2 * xstride] as i32;
            if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                let mut tc = tc_orig;
                if (p2 - p0).abs() < beta {
                    if tc_orig != 0 {
                        dst[off - 2 * xstride] = clip_pixel(p1 + (((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1).clamp(-tc_orig, tc_orig), bd);
                    }
                    tc += 1;
                }
                if (q2 - q0).abs() < beta {
                    if tc_orig != 0 {
                        dst[off + xstride] = clip_pixel(q1 + (((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1).clamp(-tc_orig, tc_orig), bd);
                    }
                    tc += 1;
                }
                let i_delta = ((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                dst[off - xstride] = clip_pixel(p0 + i_delta, bd);
                dst[off] = clip_pixel(q0 - i_delta, bd);
            }
            off += ystride;
        }
    }
}

/// `h264_loop_filter_luma_intra` (8-bit).
#[allow(clippy::too_many_arguments)]
fn lf_luma_intra(dst: &mut [Sample], mut off: usize, xstride: usize, ystride: usize, inner_iters: usize, alpha: i32, beta: i32, bd: u32) {
    let alpha = alpha << (bd - 8);
    let beta = beta << (bd - 8);
    for _ in 0..4 * inner_iters {
        let p2 = dst[off - 3 * xstride] as i32;
        let p1 = dst[off - 2 * xstride] as i32;
        let p0 = dst[off - xstride] as i32;
        let q0 = dst[off] as i32;
        let q1 = dst[off + xstride] as i32;
        let q2 = dst[off + 2 * xstride] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            if (p0 - q0).abs() < ((alpha >> 2) + 2) {
                if (p2 - p0).abs() < beta {
                    let p3 = dst[off - 4 * xstride] as i32;
                    dst[off - xstride] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as Sample;
                    dst[off - 2 * xstride] = ((p2 + p1 + p0 + q0 + 2) >> 2) as Sample;
                    dst[off - 3 * xstride] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as Sample;
                } else {
                    dst[off - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as Sample;
                }
                if (q2 - q0).abs() < beta {
                    let q3 = dst[off + 3 * xstride] as i32;
                    dst[off] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as Sample;
                    dst[off + xstride] = ((p0 + q0 + q1 + q2 + 2) >> 2) as Sample;
                    dst[off + 2 * xstride] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as Sample;
                } else {
                    dst[off] = ((2 * q1 + q0 + p1 + 2) >> 2) as Sample;
                }
            } else {
                dst[off - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as Sample;
                dst[off] = ((2 * q1 + q0 + p1 + 2) >> 2) as Sample;
            }
        }
        off += ystride;
    }
}

/// `h264_loop_filter_chroma` (8-bit).
#[allow(clippy::too_many_arguments)]
fn lf_chroma(dst: &mut [Sample], mut off: usize, xstride: usize, ystride: usize, inner_iters: usize, alpha: i32, beta: i32, tc0: &[i8; 4], bd: u32) {
    let alpha = alpha << (bd - 8);
    let beta = beta << (bd - 8);
    for i in 0..4 {
        let tc = (((tc0[i] as i32 as u32).wrapping_sub(1)) << (bd - 8)) as i32 + 1;
        if tc <= 0 {
            off += inner_iters * ystride;
            continue;
        }
        for _ in 0..inner_iters {
            let p0 = dst[off - xstride] as i32;
            let p1 = dst[off - 2 * xstride] as i32;
            let q0 = dst[off] as i32;
            let q1 = dst[off + xstride] as i32;
            if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
                let delta = (((q0 - p0) * 4 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                dst[off - xstride] = clip_pixel(p0 + delta, bd);
                dst[off] = clip_pixel(q0 - delta, bd);
            }
            off += ystride;
        }
    }
}

/// `h264_loop_filter_chroma_intra` (8-bit).
#[allow(clippy::too_many_arguments)]
fn lf_chroma_intra(dst: &mut [Sample], mut off: usize, xstride: usize, ystride: usize, inner_iters: usize, alpha: i32, beta: i32, bd: u32) {
    let alpha = alpha << (bd - 8);
    let beta = beta << (bd - 8);
    for _ in 0..4 * inner_iters {
        let p0 = dst[off - xstride] as i32;
        let p1 = dst[off - 2 * xstride] as i32;
        let q0 = dst[off] as i32;
        let q1 = dst[off + xstride] as i32;
        if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
            dst[off - xstride] = ((2 * p1 + p0 + q1 + 2) >> 2) as Sample;
            dst[off] = ((2 * q1 + q0 + p1 + 2) >> 2) as Sample;
        }
        off += ystride;
    }
}

/// `check_mv` (h264_loopfilter.c) for the current MB caches.
fn check_mv(sl: &SliceCtx, b_idx: usize, bn_idx: usize, mvy_limit: i32) -> i32 {
    let mut v = i32::from(sl.ref_cache[0][b_idx] != sl.ref_cache[0][bn_idx]);
    if v == 0 && sl.ref_cache[0][b_idx] != -1 {
        v = i32::from(
            (sl.mv_cache[0][b_idx][0] as i32 - sl.mv_cache[0][bn_idx][0] as i32 + 3) as u32 >= 7
                || (sl.mv_cache[0][b_idx][1] as i32 - sl.mv_cache[0][bn_idx][1] as i32).abs() >= mvy_limit,
        );
    }
    if sl.list_count == 2 {
        if v == 0 {
            v = i32::from(
                sl.ref_cache[1][b_idx] != sl.ref_cache[1][bn_idx]
                    || (sl.mv_cache[1][b_idx][0] as i32 - sl.mv_cache[1][bn_idx][0] as i32 + 3) as u32 >= 7
                    || (sl.mv_cache[1][b_idx][1] as i32 - sl.mv_cache[1][bn_idx][1] as i32).abs() >= mvy_limit,
            );
        }
        if v != 0 {
            if sl.ref_cache[0][b_idx] != sl.ref_cache[1][bn_idx]
                || sl.ref_cache[1][b_idx] != sl.ref_cache[0][bn_idx]
            {
                return 1;
            }
            return i32::from(
                (sl.mv_cache[0][b_idx][0] as i32 - sl.mv_cache[1][bn_idx][0] as i32 + 3) as u32 >= 7
                    || (sl.mv_cache[0][b_idx][1] as i32 - sl.mv_cache[1][bn_idx][1] as i32).abs() >= mvy_limit
                    || (sl.mv_cache[1][b_idx][0] as i32 - sl.mv_cache[0][bn_idx][0] as i32 + 3) as u32 >= 7
                    || (sl.mv_cache[1][b_idx][1] as i32 - sl.mv_cache[0][bn_idx][1] as i32).abs() >= mvy_limit,
            );
        }
    }
    v
}

impl H264Decoder {
    /// `fill_filter_caches_inter`.
    fn fill_filter_caches_inter(&mut self, mb_type: u32, top_xy: isize, left_xy: [isize; 2], top_type: u32, left_type: [u32; 2], mb_xy: usize, list: usize) {
        let b_stride = self.b_stride;
        let base = SCAN8[0] as usize;
        let pic = self.cur.as_ref().unwrap();
        if is_inter(mb_type) {
            if uses_list(top_type, list) {
                let b_xy = self.mb2b_xy(top_xy as usize) + 3 * b_stride;
                let b8_xy = 4 * top_xy as usize + 2;
                let slice = pic.slice_at(top_xy) as usize;
                let ref2frm = &pic.ref2frm[slice - 1][list];
                for x in 0..4 {
                    self.sl.mv_cache[list][base - 8 + x] = pic.motion_val[list][b_xy + x];
                }
                self.sl.ref_cache[list][base - 8] = ref2frm[(pic.ref_index[list][b8_xy] as i32 + 2) as usize] as i8;
                self.sl.ref_cache[list][base - 7] = ref2frm[(pic.ref_index[list][b8_xy] as i32 + 2) as usize] as i8;
                self.sl.ref_cache[list][base - 6] = ref2frm[(pic.ref_index[list][b8_xy + 1] as i32 + 2) as usize] as i8;
                self.sl.ref_cache[list][base - 5] = ref2frm[(pic.ref_index[list][b8_xy + 1] as i32 + 2) as usize] as i8;
            } else {
                for x in 0..4 {
                    self.sl.mv_cache[list][base - 8 + x] = [0, 0];
                    self.sl.ref_cache[list][base - 8 + x] = LIST_NOT_USED;
                }
            }
            if uses_list(left_type[LTOP], list) {
                let b_xy = self.mb2b_xy(left_xy[LTOP] as usize) + 3;
                let b8_xy = 4 * left_xy[LTOP] as usize + 1;
                let slice = pic.slice_at(left_xy[LTOP]) as usize;
                let ref2frm = &pic.ref2frm[slice - 1][list];
                for y in 0..4 {
                    self.sl.mv_cache[list][base - 1 + 8 * y] = pic.motion_val[list][b_xy + b_stride * y];
                }
                self.sl.ref_cache[list][base - 1 + 0] = ref2frm[(pic.ref_index[list][b8_xy + 0] as i32 + 2) as usize] as i8;
                self.sl.ref_cache[list][base - 1 + 8] = ref2frm[(pic.ref_index[list][b8_xy + 0] as i32 + 2) as usize] as i8;
                self.sl.ref_cache[list][base - 1 + 16] = ref2frm[(pic.ref_index[list][b8_xy + 2] as i32 + 2) as usize] as i8;
                self.sl.ref_cache[list][base - 1 + 24] = ref2frm[(pic.ref_index[list][b8_xy + 2] as i32 + 2) as usize] as i8;
            } else {
                for y in 0..4 {
                    self.sl.mv_cache[list][base - 1 + 8 * y] = [0, 0];
                    self.sl.ref_cache[list][base - 1 + 8 * y] = LIST_NOT_USED;
                }
            }
        }
        if !uses_list(mb_type, list) {
            for y in 0..4 {
                for x in 0..4 {
                    self.sl.mv_cache[list][base + x + 8 * y] = [0, 0];
                    self.sl.ref_cache[list][base + x + 8 * y] = LIST_NOT_USED;
                }
            }
            return;
        }
        let pic = self.cur.as_ref().unwrap();
        let refs = &pic.ref_index[list][4 * mb_xy..4 * mb_xy + 4];
        let slice = self.sl.slice_num as usize;
        let ref2frm = &self.sl.ref2frm[list];
        let r01 = [ref2frm[(refs[0] as i32 + 2) as usize], ref2frm[(refs[1] as i32 + 2) as usize]];
        let r23 = [ref2frm[(refs[2] as i32 + 2) as usize], ref2frm[(refs[3] as i32 + 2) as usize]];
        for k in 0..2 {
            for x in 0..2 {
                self.sl.ref_cache[list][base + 2 * k + x] = r01[k] as i8;
                self.sl.ref_cache[list][base + 8 + 2 * k + x] = r01[k] as i8;
                self.sl.ref_cache[list][base + 16 + 2 * k + x] = r23[k] as i8;
                self.sl.ref_cache[list][base + 24 + 2 * k + x] = r23[k] as i8;
            }
        }
        let _ = slice;
        let mv_src = 4 * self.sl.mb_x + 4 * self.sl.mb_y * b_stride;
        for y in 0..4 {
            for x in 0..4 {
                self.sl.mv_cache[list][base + x + 8 * y] = pic.motion_val[list][mv_src + x + y * b_stride];
            }
        }
    }

    /// `fill_filter_caches`: returns true when the MB can be skipped.
    fn fill_filter_caches(&mut self, mb_type: u32) -> bool {
        let mb_xy = self.sl.mb_xy;
        let top_xy = mb_xy as isize - self.mb_stride as isize;
        let left_xy = [mb_xy as isize - 1, mb_xy as isize - 1];
        self.sl.top_mb_xy = top_xy;
        self.sl.left_mb_xy = left_xy;
        {
            let qp_thresh = self.sl.qp_thresh;
            let pic = self.cur.as_ref().unwrap();
            let qp = pic.qscale_at(mb_xy as isize);
            if qp <= qp_thresh
                && (left_xy[LTOP] < 0 || ((qp + pic.qscale_at(left_xy[LTOP]) + 1) >> 1) <= qp_thresh)
                && (top_xy < 0 || ((qp + pic.qscale_at(top_xy) + 1) >> 1) <= qp_thresh)
            {
                return true;
            }
        }
        let pic = self.cur.as_ref().unwrap();
        let mut top_type = pic.mb_type_at(top_xy);
        let mut left_type = [pic.mb_type_at(left_xy[LTOP]), pic.mb_type_at(left_xy[LBOT])];
        if self.sl.deblocking_filter == 2 {
            if pic.slice_at(top_xy) != self.sl.slice_num {
                top_type = 0;
            }
            if pic.slice_at(left_xy[LBOT]) != self.sl.slice_num {
                left_type = [0, 0];
            }
        } else {
            if pic.slice_at(top_xy) == 0xFFFF {
                top_type = 0;
            }
            if pic.slice_at(left_xy[LBOT]) == 0xFFFF {
                left_type = [0, 0];
            }
        }
        self.sl.top_type = top_type;
        self.sl.left_type = left_type;

        if is_intra(mb_type) {
            return false;
        }

        self.fill_filter_caches_inter(mb_type, top_xy, left_xy, top_type, left_type, mb_xy, 0);
        if self.list_count == 2 {
            self.fill_filter_caches_inter(mb_type, top_xy, left_xy, top_type, left_type, mb_xy, 1);
        }

        let pic = self.cur.as_ref().unwrap();
        let nnz = &pic.non_zero_count[mb_xy];
        let nc = &mut self.sl.non_zero_count_cache;
        nc[4 + 8 * 1..4 + 8 * 1 + 4].copy_from_slice(&nnz[0..4]);
        nc[4 + 8 * 2..4 + 8 * 2 + 4].copy_from_slice(&nnz[4..8]);
        nc[4 + 8 * 3..4 + 8 * 3 + 4].copy_from_slice(&nnz[8..12]);
        nc[4 + 8 * 4..4 + 8 * 4 + 4].copy_from_slice(&nnz[12..16]);
        self.sl.cbp = pic.cbp_table[mb_xy] as u32;

        if top_type != 0 {
            let nnz = &pic.non_zero_count[top_xy as usize];
            nc[4 + 8 * 0..4 + 8 * 0 + 4].copy_from_slice(&nnz[3 * 4..3 * 4 + 4]);
        }
        if left_type[LTOP] != 0 {
            let nnz = &pic.non_zero_count[left_xy[LTOP] as usize];
            for i in 0..4 {
                nc[3 + 8 * (1 + i)] = nnz[3 + i * 4];
            }
        }
        if !self.cur_pps.as_ref().map(|p| p.cabac).unwrap_or(false)
            && self.cur_pps.as_ref().map(|p| p.transform_8x8_mode).unwrap_or(false)
        {
            let pic = self.cur.as_ref().unwrap();
            if is_8x8dct(top_type) {
                nc[4 + 8 * 0] = ((pic.cbp_table[top_xy as usize] & 0x4000) >> 12) as u8;
                nc[5 + 8 * 0] = nc[4 + 8 * 0];
                nc[6 + 8 * 0] = ((pic.cbp_table[top_xy as usize] & 0x8000) >> 12) as u8;
                nc[7 + 8 * 0] = nc[6 + 8 * 0];
            }
            if is_8x8dct(left_type[LTOP]) {
                nc[3 + 8 * 1] = ((pic.cbp_table[left_xy[LTOP] as usize] & 0x2000) >> 12) as u8;
                nc[3 + 8 * 2] = nc[3 + 8 * 1];
            }
            if is_8x8dct(left_type[LBOT]) {
                nc[3 + 8 * 3] = ((pic.cbp_table[left_xy[LBOT] as usize] & 0x8000) >> 12) as u8;
                nc[3 + 8 * 4] = nc[3 + 8 * 3];
            }
            if is_8x8dct(mb_type) {
                let cbp = self.sl.cbp;
                for (k, mask) in [(0usize, 0x1000u32), (4, 0x2000), (8, 0x4000), (12, 0x8000)] {
                    let v = ((cbp & mask) >> 12) as u8;
                    for x in 0..4 {
                        nc[SCAN8[k + x] as usize] = v;
                    }
                }
            }
        }
        false
    }

    /// `filter_mb_dir` (frame pictures, non-MBAFF).
    #[allow(clippy::too_many_arguments)]
    fn filter_mb_dir(&mut self, mb_xy: usize, mb_type: u32, mvy_limit: i32, a: i32, b: i32, chroma: bool, dir: usize) {
        const MASK_EDGE_TAB: [[u8; 8]; 2] = [[0, 3, 3, 3, 1, 1, 1, 1], [0, 3, 1, 1, 3, 3, 3, 3]];
        let mbm_xy = if dir == 0 { mb_xy as isize - 1 } else { self.sl.top_mb_xy };
        let mbm_type = if dir == 0 { self.sl.left_type[LTOP] } else { self.sl.top_type };
        let mask_edge = MASK_EDGE_TAB[dir][((mb_type >> 3) & 7) as usize];
        let edges = if mask_edge == 3 && (self.sl.cbp & 15) == 0 { 1 } else { 4 };
        let mask_par0 = mb_type & (MB_TYPE_16X16 | (MB_TYPE_8X16 >> dir));
        let mut chroma_qp_avg = [0i32; 2];
        let pps = self.cur_pps.clone().unwrap();
        let (mbw, mbh) = (self.mb_width, self.mb_height);
        let ls = self.sl.mb_linesize;
        let uvls = self.sl.mb_uvlinesize;

        // Destination offsets of this MB.
        let mbx = (mb_xy % self.mb_stride) * 16;
        let mby = (mb_xy / self.mb_stride) * 16;

        if mbm_type != 0 {
            let mut bs = [0i16; 4];
            let qp;
            if is_intra(mb_type | mbm_type) {
                // Frame pictures: bS = 4 on macroblock boundaries.
                bs = [4, 4, 4, 4];
            } else {
                let mut mv_done = false;
                if mask_par0 != 0 && mbm_type & (MB_TYPE_16X16 | (MB_TYPE_8X16 >> dir)) != 0 {
                    let b_idx = 12;
                    let bn_idx = b_idx - if dir != 0 { 8 } else { 1 };
                    let v = check_mv(&self.sl, b_idx, bn_idx, mvy_limit);
                    bs = [v as i16; 4];
                    mv_done = true;
                }
                for i in 0..4 {
                    let x = if dir == 0 { 0 } else { i };
                    let y = if dir == 0 { i } else { 0 };
                    let b_idx = 8 + 4 + x + 8 * y;
                    let bn_idx = b_idx - if dir != 0 { 8 } else { 1 };
                    if self.sl.non_zero_count_cache[b_idx] | self.sl.non_zero_count_cache[bn_idx] != 0 {
                        bs[i] = 2;
                    } else if !mv_done {
                        bs[i] = check_mv(&self.sl, b_idx, bn_idx, mvy_limit) as i16;
                    }
                }
            }
            if bs.iter().any(|&x| x != 0) {
                let pic = self.cur.as_ref().unwrap();
                qp = (pic.qscale_at(mb_xy as isize) + pic.qscale_at(mbm_xy) + 1) >> 1;
                chroma_qp_avg[0] = (self.sl.chroma_qp[0] + pps.chroma_qp(0, pic.qscale_at(mbm_xy)) + 1) >> 1;
                chroma_qp_avg[1] = (self.sl.chroma_qp[1] + pps.chroma_qp(1, pic.qscale_at(mbm_xy)) + 1) >> 1;
                let off = mby * ls + mbx + self.luma_origin();
                let coff = (mby / 2) * uvls + mbx / 2 + self.chroma_origin();
                let plane = &mut self.cur.as_mut().unwrap().planes[0];
                if dir == 0 {
                    filter_mb_edgev(plane, off, ls, &bs, qp, a, b, true, self.bit_depth);
                } else {
                    filter_mb_edgeh(plane, off, ls, &bs, qp, a, b, true, self.bit_depth);
                }
                if chroma {
                    for p in 1..3 {
                        let qpc = chroma_qp_avg[p - 1];
                        let plane = &mut self.cur.as_mut().unwrap().planes[p];
                        if dir == 0 {
                            filter_mb_edgecv(plane, coff, uvls, &bs, qpc, a, b, true, self.bit_depth);
                        } else {
                            filter_mb_edgech(plane, coff, uvls, &bs, qpc, a, b, true, self.bit_depth);
                        }
                    }
                }
            }
        }

        for edge in 1..edges {
            let mut bs = [0i16; 4];
            let deblock_edge = !is_8x8dct(mb_type & ((edge as u32) << 24));
            if !deblock_edge {
                continue;
            }
            if is_intra(mb_type) {
                bs = [3, 3, 3, 3];
            } else {
                let mut mv_done = false;
                if edge & mask_edge as usize != 0 {
                    mv_done = true;
                } else if mask_par0 != 0 {
                    let b_idx = 12 + edge * if dir != 0 { 8 } else { 1 };
                    let bn_idx = b_idx - if dir != 0 { 8 } else { 1 };
                    let v = check_mv(&self.sl, b_idx, bn_idx, mvy_limit);
                    bs = [v as i16; 4];
                    mv_done = true;
                }
                for i in 0..4 {
                    let x = if dir == 0 { edge } else { i };
                    let y = if dir == 0 { i } else { edge };
                    let b_idx = 12 + x + 8 * y;
                    let bn_idx = b_idx - if dir != 0 { 8 } else { 1 };
                    if self.sl.non_zero_count_cache[b_idx] | self.sl.non_zero_count_cache[bn_idx] != 0 {
                        bs[i] = 2;
                    } else if !mv_done {
                        bs[i] = check_mv(&self.sl, b_idx, bn_idx, mvy_limit) as i16;
                    }
                }
                if bs.iter().all(|&x| x == 0) {
                    continue;
                }
            }
            let qp = self.cur.as_ref().unwrap().qscale_at(mb_xy as isize);
            let off = mby * ls + mbx + if dir == 0 { 4 * edge } else { 4 * edge * ls } + self.luma_origin();
            let coff = (mby / 2) * uvls + mbx / 2
                + if dir == 0 { 2 * edge } else { 2 * edge * uvls }
                + self.chroma_origin();
            {
                let plane = &mut self.cur.as_mut().unwrap().planes[0];
                if dir == 0 {
                    filter_mb_edgev(plane, off, ls, &bs, qp, a, b, false, self.bit_depth);
                } else {
                    filter_mb_edgeh(plane, off, ls, &bs, qp, a, b, false, self.bit_depth);
                }
            }
            if chroma && (edge & 1) == 0 {
                for p in 1..3 {
                    let qpc = self.sl.chroma_qp[p - 1];
                    let plane = &mut self.cur.as_mut().unwrap().planes[p];
                    if dir == 0 {
                        filter_mb_edgecv(plane, coff, uvls, &bs, qpc, a, b, false, self.bit_depth);
                    } else {
                        filter_mb_edgech(plane, coff, uvls, &bs, qpc, a, b, false, self.bit_depth);
                    }
                }
            }
        }
    }

    /// `ff_h264_filter_mb` (frame pictures).
    fn filter_mb(&mut self, mb_xy: usize, mb_type: u32, a: i32, b: i32, chroma: bool) {
        let mvy_limit = 4;
        self.filter_mb_dir(mb_xy, mb_type, mvy_limit, a, b, chroma, 0);
        self.filter_mb_dir(mb_xy, mb_type, mvy_limit, a, b, chroma, 1);
    }

    /// Deblock the whole current picture in macroblock raster order, which
    /// is the edge order the C decoder produces row by row.
    fn deblock_picture(&mut self) {
        if self.cur.is_none() {
            return;
        }
        let (mbw, mbh, mb_stride) = (self.mb_width, self.mb_height, self.mb_stride);
        let pps = self.cur_pps.clone();
        let chroma = true;
        for mb_y in 0..mbh {
            for mb_x in 0..mbw {
                let mb_xy = mb_x + mb_y * mb_stride;
                let slice = self.cur.as_ref().unwrap().slice_at(mb_xy as isize);
                if slice == 0xFFFF {
                    continue;
                }
                let info = self.cur.as_ref().unwrap().slice_deblock.get(slice as usize - 1).copied();
                let (enabled, alpha_off, beta_off, _qp_thresh) = match info {
                    Some(v) => (v[0], v[1], v[2], v[3]),
                    None => continue,
                };
                if enabled == 0 {
                    continue;
                }
                self.sl.mb_x = mb_x;
                self.sl.mb_y = mb_y;
                self.sl.mb_xy = mb_xy;
                self.sl.slice_num = slice;
                self.sl.list_count = self.list_count;
                self.sl.deblocking_filter = enabled;
                self.sl.slice_alpha_c0_offset = alpha_off;
                self.sl.slice_beta_offset = beta_off;
                if let Some(pp) = pps.as_ref() {
                    let q = self.cur.as_ref().unwrap().qscale_at(mb_xy as isize);
                    self.sl.chroma_qp[0] = pp.chroma_qp(0, q);
                    self.sl.chroma_qp[1] = pp.chroma_qp(1, q);
                }
                let mb_type = self.cur.as_ref().unwrap().mb_type_at(mb_xy as isize);
                let skipped = self.fill_filter_caches(mb_type);
                if skipped {
                    continue;
                }
                let qp_bd_offset = 6 * (self.cur_sps.as_ref().map(|s| s.bit_depth_luma).unwrap_or(8) - 8);
                let a = 52 + alpha_off - qp_bd_offset;
                let b = 52 + beta_off - qp_bd_offset;
                self.filter_mb(mb_xy, mb_type, a, b, chroma);
            }
        }
    }
}

/// `filter_mb_edgev`.
fn filter_mb_edgev(plane: &mut Plane, off: usize, stride: usize, bs: &[i16; 4], qp: i32, a: i32, b: i32, intra: bool, bd: u32) {
    let index_a = (qp + a).clamp(0, ALPHA_TABLE.len() as i32 - 1) as usize;
    let alpha = ALPHA_TABLE[index_a] as i32;
    let beta = BETA_TABLE[(qp + b).clamp(0, BETA_TABLE.len() as i32 - 1) as usize] as i32;
    if alpha == 0 || beta == 0 {
        return;
    }
    if bs[0] < 4 || !intra {
        let mut tc = [0i8; 4];
        for i in 0..4 {
            tc[i] = TC0_TABLE[index_a][bs[i].clamp(0, 3) as usize];
        }
        lf_luma(&mut plane.data, off, 1, stride, 4, alpha, beta, &tc, bd);
    } else {
        lf_luma_intra(&mut plane.data, off, 1, stride, 4, alpha, beta, bd);
    }
}

fn filter_mb_edgeh(plane: &mut Plane, off: usize, stride: usize, bs: &[i16; 4], qp: i32, a: i32, b: i32, intra: bool, bd: u32) {
    let index_a = (qp + a).clamp(0, ALPHA_TABLE.len() as i32 - 1) as usize;
    let alpha = ALPHA_TABLE[index_a] as i32;
    let beta = BETA_TABLE[(qp + b).clamp(0, BETA_TABLE.len() as i32 - 1) as usize] as i32;
    if alpha == 0 || beta == 0 {
        return;
    }
    if bs[0] < 4 || !intra {
        let mut tc = [0i8; 4];
        for i in 0..4 {
            tc[i] = TC0_TABLE[index_a][bs[i].clamp(0, 3) as usize];
        }
        lf_luma(&mut plane.data, off, stride, 1, 4, alpha, beta, &tc, bd);
    } else {
        lf_luma_intra(&mut plane.data, off, stride, 1, 4, alpha, beta, bd);
    }
}

fn filter_mb_edgecv(plane: &mut Plane, off: usize, stride: usize, bs: &[i16; 4], qp: i32, a: i32, b: i32, intra: bool, bd: u32) {
    let index_a = (qp + a).clamp(0, ALPHA_TABLE.len() as i32 - 1) as usize;
    let alpha = ALPHA_TABLE[index_a] as i32;
    let beta = BETA_TABLE[(qp + b).clamp(0, BETA_TABLE.len() as i32 - 1) as usize] as i32;
    if alpha == 0 || beta == 0 {
        return;
    }
    if bs[0] < 4 || !intra {
        let mut tc = [0i8; 4];
        for i in 0..4 {
            tc[i] = TC0_TABLE[index_a][bs[i].clamp(0, 3) as usize].wrapping_add(1);
        }
        lf_chroma(&mut plane.data, off, 1, stride, 2, alpha, beta, &tc, bd);
    } else {
        lf_chroma_intra(&mut plane.data, off, 1, stride, 2, alpha, beta, bd);
    }
}

fn filter_mb_edgech(plane: &mut Plane, off: usize, stride: usize, bs: &[i16; 4], qp: i32, a: i32, b: i32, intra: bool, bd: u32) {
    let index_a = (qp + a).clamp(0, ALPHA_TABLE.len() as i32 - 1) as usize;
    let alpha = ALPHA_TABLE[index_a] as i32;
    let beta = BETA_TABLE[(qp + b).clamp(0, BETA_TABLE.len() as i32 - 1) as usize] as i32;
    if alpha == 0 || beta == 0 {
        return;
    }
    if bs[0] < 4 || !intra {
        let mut tc = [0i8; 4];
        for i in 0..4 {
            tc[i] = TC0_TABLE[index_a][bs[i].clamp(0, 3) as usize].wrapping_add(1);
        }
        lf_chroma(&mut plane.data, off, stride, 1, 2, alpha, beta, &tc, bd);
    } else {
        lf_chroma_intra(&mut plane.data, off, stride, 1, 2, alpha, beta, bd);
    }
}

// ===========================================================================
// Slice decoding loop and decoder entry points
// ===========================================================================

impl H264Decoder {
    /// `decode_slice` CAVLC branch (single slice context).
    fn decode_slice(&mut self, gb: &mut BitReader) -> H264Result<()> {
        self.sl.mb_skip_run = -1;
        let cabac = self.cur_pps.as_ref().map(|p| p.cabac).unwrap_or(false);
        if cabac {
            gb.align();
            let start = gb.bits_count() / 8;
            let data: Vec<u8> = gb.buf.get(start..).unwrap_or(&[]).to_vec();
            let end = data.len();
            self.sl.cabac.init(&data)?;
            let qscale = self.sl.qscale;
            let bit_depth = self.cur_sps.as_ref().map(|s| s.bit_depth_luma).unwrap_or(8);
            let nos = self.sl.sh.slice_type_nos;
            let idc = self.sl.sh.cabac_init_idc;
            self.sl.cabac.init_states(qscale, bit_depth, nos, idc);
            loop {
                self.sl.mb_xy = self.sl.mb_x + self.sl.mb_y * self.mb_stride;
                self.decode_mb_cabac()?;
                self.hl_decode_mb();
                if self.sl.cabac.overread(end) > 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let eos = self.sl.cabac.terminate();
                self.sl.mb_x += 1;
                if self.sl.mb_x >= self.mb_width {
                    self.sl.mb_x = 0;
                    self.sl.mb_y += 1;
                }
                if eos != 0 || self.sl.mb_y >= self.mb_height {
                    return Ok(());
                }
            }
        }
        loop {
            self.sl.mb_xy = self.sl.mb_x + self.sl.mb_y * self.mb_stride;
            match self.decode_mb_cavlc(gb) {
                Ok(()) => {
                    self.hl_decode_mb();
                    if self.sl.mb_xy == 0 {
                        let pl = &self.cur.as_ref().unwrap().planes[0];
                        let mut hex = String::new();
                        for y in 0..16 {
                            for x in 0..16 {
                                hex.push_str(&format!("{:02x}", pl.get(x, y)));
                            }
                        }
                    }
                }
                Err(e) => {
                    return Err(e);
                }
            }
            self.sl.mb_x += 1;
            if self.sl.mb_x >= self.mb_width {
                self.sl.mb_x = 0;
                self.sl.mb_y += 1;
                if self.sl.mb_y >= self.mb_height {
                    if gb.bits_left() >= 0 {
                        return Ok(());
                    }
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if gb.bits_left() <= 0 && self.sl.mb_skip_run <= 0 {
                if gb.bits_left() == 0 {
                    return Ok(());
                }
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    /// Decode one VCL NAL unit (slice header + slice data).
    fn decode_slice_nal(&mut self, nal: &Nal) -> H264Result<()> {
        let mut gb = BitReader::new(&nal.data, nal.size_bits);
        gb.skip_bits(8); // NAL header

        let peek_first = gb.clone().ue_long() as usize;
        if peek_first == 0 && self.current_slice != 0 {
            self.finish_picture();
        }

        let first_slice = self.current_slice == 0;
        let sh = self.parse_slice_header(&mut gb, nal, first_slice)?;

        if sh.first_mb_addr == 0 {
            if nal.typ == H264_NAL_IDR_SLICE {
                self.idr();
            }
            self.sl.sh = sh.clone();
            self.field_start(&sh)?;
        } else {
            if !first_slice {
                let pps = self.cur_pps.clone().unwrap();
                let new_pps = self.pps_list[sh.pps_id as usize].clone().unwrap();
                if pps.sps_id != new_pps.sps_id
                    || pps.transform_8x8_mode != new_pps.transform_8x8_mode
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if self.picture_structure != sh.picture_structure
                || self.droppable != (nal.ref_idc == 0)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            self.sl.sh = sh.clone();
        }

        self.sl.deblocking_filter = sh.deblocking_filter;
        self.sl.slice_alpha_c0_offset = sh.slice_alpha_c0_offset;
        self.sl.slice_beta_offset = sh.slice_beta_offset;
        self.sl.qscale = sh.qscale;
        self.sl.chroma_qp = sh.chroma_qp;

        self.slice_init()?;

        // Scratch buffers sized for the frame linesize.
        {
            let ls = self.cur.as_ref().map(|p| p.planes[0].stride).unwrap_or(0);
            let uvls = self.cur.as_ref().map(|p| p.planes[1].stride).unwrap_or(0);
            let need = 22 * ls.max(uvls) + 64;
            if self.sl.edge_emu_buffer.len() < need {
                self.sl.edge_emu_buffer = vec![0; need];
            }
            let need_bi = 16 * uvls + 32 * ls + 64;
            if self.sl.bipred_scratchpad.len() < need_bi {
                self.sl.bipred_scratchpad = vec![0; need_bi];
            }
        }

        // Store the deblocking parameters for this slice for the
        // end-of-picture filter.
        let sn = (self.sl.slice_num as usize) - 1;
        if let Some(c) = self.cur.as_mut() {
            if c.slice_deblock.len() <= sn {
                c.slice_deblock.resize(sn + 1, [0; 4]);
            }
            c.slice_deblock[sn] = [
                sh.deblocking_filter,
                sh.slice_alpha_c0_offset,
                sh.slice_beta_offset,
                self.sl.qp_thresh,
            ];
        }

        self.decode_slice(&mut gb)
    }

    /// Handle one NAL unit (`decode_nal_units` switch).
    fn decode_nal(&mut self, nal: &Nal) -> H264Result<()> {
        self.nal_ref_idc = nal.ref_idc;
        self.nal_unit_type = nal.typ;
        match nal.typ {
            H264_NAL_IDR_SLICE | H264_NAL_SLICE | H264_NAL_DPA => self.decode_slice_nal(nal),
            H264_NAL_SPS => {
                let mut gb = BitReader::new(&nal.data, nal.size_bits);
                gb.skip_bits(8);
                let sps = Sps::parse(&mut gb)?;
                let id = sps.sps_id as usize;
                self.sps_list[id] = Some(std::rc::Rc::new(sps));
                Ok(())
            }
            H264_NAL_PPS => {
                let mut gb = BitReader::new(&nal.data, nal.size_bits);
                gb.skip_bits(8);
                let pps = Pps::parse(&mut gb, nal.size_bits, &self.sps_list)?;
                let id = pps.pps_id as usize;
                self.pps_list[id] = Some(std::rc::Rc::new(pps));
                Ok(())
            }
            H264_NAL_SEI => Ok(()),
            H264_NAL_AUD
            | H264_NAL_END_SEQUENCE
            | H264_NAL_END_STREAM
            | H264_NAL_FILLER_DATA
            | H264_NAL_SPS_EXT => Ok(()),
            _ => Ok(()),
        }
    }

    /// Split and decode all complete NAL units buffered in `pending`.
    fn process_pending(&mut self, flush: bool) -> H264Result<()> {
        loop {
            let (ranges, consumed) = find_nal_ranges(&self.pending, self.nal_length_size, self.is_avc, flush);
            if ranges.is_empty() {
                if consumed > 0 {
                    self.pending.drain(..consumed);
                }
                break;
            }
            for (start, end) in &ranges {
                let (rbsp, _) = extract_rbsp(&self.pending[*start..*end], end - start);
                let mut nals = Vec::new();
                if push_nal(&mut nals, rbsp, self.is_avc).is_ok() {
                    for nal in &nals {
                        // Errors in a NAL are tolerated like FFmpeg's default
                        // err_recognition (continue decoding), except an
                        // explicitly unsupported feature.
                        if let Err(e) = self.decode_nal(nal) {
                            if e == AVERROR_PATCHWELCOME {
                                return Err(e);
                            }
                        }
                    }
                }
            }
            self.pending.drain(..consumed);
            if !flush && consumed == 0 {
                break;
            }
        }
        Ok(())
    }

    /// `ff_h264_decode_extradata`: AVCC or Annex B parameter sets.
    fn decode_extradata(&mut self, data: &[u8]) -> H264Result<()> {
        if data.is_empty() {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        if data[0] == 1 {
            self.is_avc = true;
            if data.len() < 7 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut p = 6usize;
            let cnt = (data[5] & 0x1f) as usize;
            for _ in 0..cnt {
                if p + 2 > data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let nalsize = ((data[p] as usize) << 8 | data[p + 1] as usize) + 2;
                if nalsize > data.len() - p {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decode_ps_from_avcc(&data[p..p + nalsize])?;
                p += nalsize;
            }
            if p >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let cnt = data[p];
            p += 1;
            for _ in 0..cnt {
                if p + 2 > data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let nalsize = ((data[p] as usize) << 8 | data[p + 1] as usize) + 2;
                if nalsize > data.len() - p {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decode_ps_from_avcc(&data[p..p + nalsize])?;
                p += nalsize;
            }
            self.nal_length_size = (data[4] & 0x03) as usize + 1;
            Ok(())
        } else {
            self.is_avc = false;
            let nals = split_nals(data, 0, false)?;
            for nal in &nals {
                match nal.typ {
                    H264_NAL_SPS => {
                        let mut gb = BitReader::new(&nal.data, nal.size_bits);
                        gb.skip_bits(8);
                        if let Ok(sps) = Sps::parse(&mut gb) {
                            let id = sps.sps_id as usize;
                            self.sps_list[id] = Some(std::rc::Rc::new(sps));
                        }
                    }
                    H264_NAL_PPS => {
                        let mut gb = BitReader::new(&nal.data, nal.size_bits);
                        gb.skip_bits(8);
                        if let Ok(pps) = Pps::parse(&mut gb, nal.size_bits, &self.sps_list) {
                            let id = pps.pps_id as usize;
                            self.pps_list[id] = Some(std::rc::Rc::new(pps));
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }

    fn decode_ps_from_avcc(&mut self, data: &[u8]) -> H264Result<()> {
        let nals = split_nals(data, 2, true)?;
        for nal in &nals {
            match nal.typ {
                H264_NAL_SPS => {
                    let mut gb = BitReader::new(&nal.data, nal.size_bits);
                    gb.skip_bits(8);
                    let sps = Sps::parse(&mut gb)?;
                    let id = sps.sps_id as usize;
                    self.sps_list[id] = Some(std::rc::Rc::new(sps));
                }
                H264_NAL_PPS => {
                    let mut gb = BitReader::new(&nal.data, nal.size_bits);
                    gb.skip_bits(8);
                    let pps = Pps::parse(&mut gb, nal.size_bits, &self.sps_list)?;
                    let id = pps.pps_id as usize;
                    self.pps_list[id] = Some(std::rc::Rc::new(pps));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Drain the delayed picture queue (`send_next_delayed_frame`).
    fn drain_delayed(&mut self) {
        while self.delayed[0].is_some() {
            let mut out = self.delayed[0].unwrap();
            let mut out_idx = 0usize;
            let mut i = 1usize;
            while let Some(d) = self.delayed[i] {
                if self.pool[d].key_frame || self.pool[d].mmco_reset {
                    break;
                }
                if self.pool[d].poc < self.pool[out].poc {
                    out = d;
                    out_idx = i;
                }
                i += 1;
            }
            let mut j = out_idx;
            while self.delayed[j].is_some() {
                self.delayed[j] = self.delayed[j + 1];
                j += 1;
            }
            self.frame_recovered |= self.pool[out].recovered;
            self.pool[out].reference &= !DELAYED_PIC_REF;
            self.output_picture(out);
            self.free_if_unused(out);
        }
    }
}

impl Default for H264Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for H264Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if !par.extradata.is_empty() {
            self.decode_extradata(&par.extradata)?;
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.process_pending(true)?;
                self.finish_picture();
                self.drain_delayed();
                Ok(())
            }
            Some(pkt) => {
                self.pending.extend_from_slice(pkt.data());
                self.process_pending(false)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            Ok(f)
        } else if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.pending.clear();
        self.flush_change();
        for p in self.pool.iter_mut() {
            *p = Picture::new();
        }
        self.cur = None;
        self.delayed = [None; H264_MAX_DPB_FRAMES + 2];
        self.short_ref.clear();
        self.long_ref = [None; 32];
        self.poc = PocCtx::default();
        self.flushed = false;
        self.eof = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H264
    }

    fn name(&self) -> &'static str {
        "h264"
    }
}

/// Locate complete NAL unit payload ranges in `buf`.
fn find_nal_ranges(buf: &[u8], nal_length_size: usize, is_avc: bool, flush: bool) -> (Vec<(usize, usize)>, usize) {
    let mut out = Vec::new();
    if buf.is_empty() {
        return (out, 0);
    }
    if is_avc {
        let nls = nal_length_size.max(1);
        let mut pos = 0usize;
        while pos + nls <= buf.len() {
            let mut len = 0usize;
            for i in 0..nls {
                len = (len << 8) | buf[pos + i] as usize;
            }
            if pos + nls + len > buf.len() {
                break;
            }
            out.push((pos + nls, pos + nls + len));
            pos += nls + len;
        }
        (out, pos)
    } else {
        let mut pos = 0usize;
        // Find the first start code.
        while pos + 3 <= buf.len() {
            if buf[pos] == 0 && buf[pos + 1] == 0 && buf[pos + 2] == 1 {
                break;
            }
            pos += 1;
        }
        if pos + 3 > buf.len() {
            return (out, if flush { buf.len() } else { 0 });
        }
        let mut consumed = pos;
        loop {
            let start = pos + 3;
            let mut next = start;
            while next + 3 <= buf.len() {
                if buf[next] == 0 && buf[next + 1] == 0 && buf[next + 2] == 1 {
                    break;
                }
                next += 1;
            }
            if next + 3 <= buf.len() {
                out.push((start, next));
                pos = next;
                consumed = pos;
            } else if flush {
                if start < buf.len() {
                    out.push((start, buf.len()));
                }
                consumed = buf.len();
                break;
            } else {
                consumed = pos;
                break;
            }
        }
        (out, consumed)
    }
}

// ===========================================================================
// Macroblock neighbours and caches (h264_mvpred.h)
// ===========================================================================

impl H264Decoder {
    #[inline]
    fn mb2b_xy(&self, mb_xy: usize) -> usize {
        let x = mb_xy % self.mb_stride;
        let y = mb_xy / self.mb_stride;
        4 * x + 4 * y * self.b_stride
    }

    #[inline]
    fn br_xy(&self, mb_xy: usize) -> usize {
        8 * (mb_xy % (2 * self.mb_stride))
    }

    /// `fill_decode_neighbors` (frame pictures).
    fn fill_decode_neighbors(&mut self, _mb_type: u32) {
        let mb_xy = self.sl.mb_xy;
        let top_xy = mb_xy as isize - self.mb_stride as isize;
        let topleft_xy = top_xy - 1;
        let topright_xy = top_xy + 1;
        let left_xy = [mb_xy as isize - 1, mb_xy as isize - 1];
        self.sl.topleft_partition = -1;
        self.sl.left_block = &LEFT_BLOCK;
        self.sl.topleft_mb_xy = topleft_xy;
        self.sl.top_mb_xy = top_xy;
        self.sl.topright_mb_xy = topright_xy;
        self.sl.left_mb_xy = left_xy;
        let pic = self.cur.as_ref().unwrap();
        self.sl.topleft_type = pic.mb_type_at(topleft_xy);
        self.sl.top_type = pic.mb_type_at(top_xy);
        self.sl.topright_type = pic.mb_type_at(topright_xy);
        self.sl.left_type[LTOP] = pic.mb_type_at(left_xy[LTOP]);
        self.sl.left_type[LBOT] = pic.mb_type_at(left_xy[LBOT]);
        let slice_num = self.sl.slice_num;
        let sl_topleft = pic.slice_at(topleft_xy);
        let sl_top = pic.slice_at(top_xy);
        let sl_left = pic.slice_at(left_xy[LTOP]);
        let sl_topright = pic.slice_at(topright_xy);
        if sl_topleft != slice_num {
            self.sl.topleft_type = 0;
            if sl_top != slice_num {
                self.sl.top_type = 0;
            }
            if sl_left != slice_num {
                self.sl.left_type = [0, 0];
            }
        }
        if sl_topright != slice_num {
            self.sl.topright_type = 0;
        }
    }

    /// `fill_decode_caches` (frame pictures, CAVLC, 4:2:0).
    fn fill_decode_caches(&mut self, mb_type: u32) {
        let pps = self.cur_pps.clone().unwrap();
        let cabac = pps.cabac;
        if !is_skip(mb_type) {
            if is_intra(mb_type) {
                let type_mask: i32 = if pps.constrained_intra_pred { 7 } else { -1 };
                self.sl.topleft_samples_available = 0xFFFF;
                self.sl.top_samples_available = 0xFFFF;
                self.sl.left_samples_available = 0xFFFF;
                self.sl.topright_samples_available = 0xEEEA;
                if self.sl.top_type as i32 & type_mask == 0 {
                    self.sl.topleft_samples_available = 0xB3FF;
                    self.sl.top_samples_available = 0x33FF;
                    self.sl.topright_samples_available = 0x26EA;
                }
                if self.sl.left_type[LTOP] as i32 & type_mask == 0 {
                    self.sl.topleft_samples_available &= 0xDF5F;
                    self.sl.left_samples_available &= 0x5F5F;
                }
                if self.sl.topleft_type as i32 & type_mask == 0 {
                    self.sl.topleft_samples_available &= 0x7FFF;
                }
                if self.sl.topright_type as i32 & type_mask == 0 {
                    self.sl.topright_samples_available &= 0xFBFF;
                }
                if is_intra4x4(mb_type) {
                    if is_intra4x4(self.sl.top_type) {
                        let br = self.br_xy(self.sl.top_mb_xy as usize);
                        let m = &self.sl.intra4x4_pred_mode;
                        for i in 0..4 {
                            self.sl.intra4x4_pred_mode_cache[4 + 8 * 0 + i] = m[br + i];
                        }
                    } else {
                        let v = 2 - 3 * i32::from(self.sl.top_type as i32 & type_mask == 0);
                        for i in 0..4 {
                            self.sl.intra4x4_pred_mode_cache[4 + 8 * 0 + i] = v as i8;
                        }
                    }
                    for i in 0..2 {
                        let lx = self.sl.left_mb_xy[i];
                        if is_intra4x4(self.sl.left_type[i]) {
                            let br = self.br_xy(lx as usize);
                            let m = &self.sl.intra4x4_pred_mode;
                            let lb = self.sl.left_block;
                            let a = m[br + (6 - lb[0 + 2 * i]) as usize];
                            let b = m[br + (6 - lb[1 + 2 * i]) as usize];
                            self.sl.intra4x4_pred_mode_cache[3 + 8 * 1 + 2 * 8 * i] = a;
                            self.sl.intra4x4_pred_mode_cache[3 + 8 * 2 + 2 * 8 * i] = b;
                        } else {
                            let v = 2 - 3 * i32::from(self.sl.left_type[i] as i32 & type_mask == 0);
                            self.sl.intra4x4_pred_mode_cache[3 + 8 * 1 + 2 * 8 * i] = v as i8;
                            self.sl.intra4x4_pred_mode_cache[3 + 8 * 2 + 2 * 8 * i] = v as i8;
                        }
                    }
                }
            }

            // non-zero count cache
            let top_type = self.sl.top_type;
            let left_type = self.sl.left_type;
            let left_xy = self.sl.left_mb_xy;
            let left_block = *self.sl.left_block;
            let cabac = pps.cabac;
            let nnz_excluded = 64u8; // no data partitioning
            if top_type != 0 {
                let nnz = self.cur.as_ref().unwrap().non_zero_count[top_xy_of(self.sl.mb_xy, self.mb_stride)];
                for i in 0..4 {
                    self.sl.non_zero_count_cache[4 + 8 * 0 + i] = nnz[4 * 3 + i];
                    self.sl.non_zero_count_cache[4 + 8 * 5 + i] = nnz[4 * 5 + i];
                    self.sl.non_zero_count_cache[4 + 8 * 10 + i] = nnz[4 * 9 + i];
                }
            } else {
                let top_empty = if cabac && !is_intra(mb_type) {
                    0u8
                } else if top_type != 0 {
                    nnz_excluded
                } else {
                    0x40
                };
                for &pos in &[4 + 8 * 0, 4 + 8 * 5, 4 + 8 * 10] {
                    for i in 0..4 {
                        self.sl.non_zero_count_cache[pos + i] = top_empty;
                    }
                }
            }
            for i in 0..2 {
                if left_type[i] != 0 {
                    let nnz = self.cur.as_ref().unwrap().non_zero_count[left_xy[i] as usize];
                    self.sl.non_zero_count_cache[3 + 8 * 1 + 2 * 8 * i] = nnz[left_block[8 + 0 + 2 * i] as usize];
                    self.sl.non_zero_count_cache[3 + 8 * 2 + 2 * 8 * i] = nnz[left_block[8 + 1 + 2 * i] as usize];
                    self.sl.non_zero_count_cache[3 + 8 * 6 + 8 * i] = nnz[left_block[8 + 4 + 2 * i] as usize];
                    self.sl.non_zero_count_cache[3 + 8 * 11 + 8 * i] = nnz[left_block[8 + 5 + 2 * i] as usize];
                } else {
                    let empty = if cabac && !is_intra(mb_type) {
                        0u8
                    } else if left_type[i] != 0 {
                        nnz_excluded
                    } else {
                        0x40
                    };
                    for &pos in &[3 + 8 * 1, 3 + 8 * 2, 3 + 8 * 6, 3 + 8 * 7, 3 + 8 * 11, 3 + 8 * 12] {
                        self.sl.non_zero_count_cache[pos + 2 * 8 * i] = empty;
                    }
                }
            }

            if cabac {
                // top_cbp / left_cbp (CABAC residual context neighbours).
                let top_xy = self.sl.top_mb_xy;
                let left_xy = self.sl.left_mb_xy;
                let top_type = self.sl.top_type;
                let left_type = self.sl.left_type;
                let left_block = *self.sl.left_block;
                let pic = self.cur.as_ref().unwrap();
                self.sl.top_cbp = if top_type != 0 {
                    pic.cbp_table.get(top_xy.max(0) as usize).copied().unwrap_or(0) as i32
                } else if is_intra(mb_type) {
                    0x7CF
                } else {
                    0x00F
                };
                self.sl.left_cbp = if left_type[LTOP] != 0 {
                    let a = *pic.cbp_table.get(left_xy[LTOP].max(0) as usize).unwrap_or(&0) as i32;
                    let b = *pic.cbp_table.get(left_xy[LBOT].max(0) as usize).unwrap_or(&0) as i32;
                    (a & 0x7F0)
                        | ((a >> (left_block[0] & !1)) & 2)
                        | (((b >> (left_block[2] & !1)) & 2) << 2)
                } else if is_intra(mb_type) {
                    0x7CF
                } else {
                    0x00F
                };
            }
        }

        if is_inter(mb_type) || (is_direct(mb_type) && self.sl.sh.direct_spatial_mv_pred) {
            let base = SCAN8[0] as usize;
            for list in 0..self.list_count as usize {
                if !uses_list(mb_type, list) {
                    continue;
                }
                let top_xy = self.sl.top_mb_xy;
                let top_type = self.sl.top_type;
                let left_xy = self.sl.left_mb_xy;
                let left_type = self.sl.left_type;
                let left_block = *self.sl.left_block;
                let topright_xy = self.sl.topright_mb_xy;
                let topright_type = self.sl.topright_type;
                let topleft_xy = self.sl.topleft_mb_xy;
                let topleft_type = self.sl.topleft_type;
                let topleft_partition = self.sl.topleft_partition;
                let b_stride = self.b_stride;
                let pic = self.cur.as_ref().unwrap();
                if uses_list(top_type, list) {
                    let b_xy = self.mb2b_xy(top_xy as usize) + 3 * b_stride;
                    for x in 0..4 {
                        self.sl.mv_cache[list][base - 8 + x] = pic.motion_val[list][b_xy + x];
                    }
                    let r = &pic.ref_index[list];
                    let b8 = 4 * top_xy as usize;
                    self.sl.ref_cache[list][base - 8] = r[b8 + 2];
                    self.sl.ref_cache[list][base - 7] = r[b8 + 2];
                    self.sl.ref_cache[list][base - 6] = r[b8 + 3];
                    self.sl.ref_cache[list][base - 5] = r[b8 + 3];
                } else {
                    for x in 0..4 {
                        self.sl.mv_cache[list][base - 8 + x] = [0, 0];
                    }
                    let v = if top_type != 0 { LIST_NOT_USED } else { PART_NOT_AVAILABLE };
                    for x in 0..4 {
                        self.sl.ref_cache[list][base - 8 + x] = v;
                    }
                }

                let pic = self.cur.as_ref().unwrap();
                if mb_type & (MB_TYPE_16X8 | MB_TYPE_8X8) != 0 {
                    for i in 0..2 {
                        let ci = base - 1 + i * 2 * 8;
                        if uses_list(left_type[i], list) {
                            let b_xy = self.mb2b_xy(left_xy[i] as usize) + 3;
                            let b8_xy = 4 * left_xy[i] as usize + 1;
                            self.sl.mv_cache[list][ci] = pic.motion_val[list]
                                [b_xy + b_stride * left_block[0 + i * 2] as usize];
                            self.sl.mv_cache[list][ci + 8] = pic.motion_val[list]
                                [b_xy + b_stride * left_block[1 + i * 2] as usize];
                            self.sl.ref_cache[list][ci] =
                                pic.ref_index[list][b8_xy + (left_block[0 + i * 2] & !1) as usize];
                            self.sl.ref_cache[list][ci + 8] =
                                pic.ref_index[list][b8_xy + (left_block[1 + i * 2] & !1) as usize];
                        } else {
                            self.sl.mv_cache[list][ci] = [0, 0];
                            self.sl.mv_cache[list][ci + 8] = [0, 0];
                            let v = if left_type[i] != 0 { LIST_NOT_USED } else { PART_NOT_AVAILABLE };
                            self.sl.ref_cache[list][ci] = v;
                            self.sl.ref_cache[list][ci + 8] = v;
                        }
                    }
                } else if uses_list(left_type[LTOP], list) {
                    let b_xy = self.mb2b_xy(left_xy[LTOP] as usize) + 3;
                    let b8_xy = 4 * left_xy[LTOP] as usize + 1;
                    self.sl.mv_cache[list][base - 1] =
                        pic.motion_val[list][b_xy + b_stride * left_block[0] as usize];
                    self.sl.ref_cache[list][base - 1] =
                        pic.ref_index[list][b8_xy + (left_block[0] & !1) as usize];
                } else {
                    self.sl.mv_cache[list][base - 1] = [0, 0];
                    self.sl.ref_cache[list][base - 1] =
                        if left_type[LTOP] != 0 { LIST_NOT_USED } else { PART_NOT_AVAILABLE };
                }

                let pic = self.cur.as_ref().unwrap();
                if uses_list(topright_type, list) {
                    let b_xy = self.mb2b_xy(topright_xy as usize) + 3 * b_stride;
                    self.sl.mv_cache[list][base + 4 - 8] = pic.motion_val[list][b_xy];
                    self.sl.ref_cache[list][base + 4 - 8] =
                        pic.ref_index[list][4 * topright_xy as usize + 2];
                } else {
                    self.sl.mv_cache[list][base + 4 - 8] = [0, 0];
                    self.sl.ref_cache[list][base + 4 - 8] =
                        if topright_type != 0 { LIST_NOT_USED } else { PART_NOT_AVAILABLE };
                }
                if self.sl.ref_cache[list][base + 2 - 8] < 0 || self.sl.ref_cache[list][base + 4 - 8] < 0 {
                    if uses_list(topleft_type, list) {
                        let b_xy = self.mb2b_xy(topleft_xy as usize)
                            + 3
                            + b_stride
                            + (topleft_partition & 2 * b_stride as i32) as usize;
                        let b8_xy = 4 * topleft_xy as usize + 1 + (topleft_partition & 2) as usize;
                        self.sl.mv_cache[list][base - 1 - 8] = pic.motion_val[list][b_xy];
                        self.sl.ref_cache[list][base - 1 - 8] = pic.ref_index[list][b8_xy];
                    } else {
                        self.sl.mv_cache[list][base - 1 - 8] = [0, 0];
                        self.sl.ref_cache[list][base - 1 - 8] =
                            if topleft_type != 0 { LIST_NOT_USED } else { PART_NOT_AVAILABLE };
                    }
                }

                if mb_type & (MB_TYPE_SKIP | MB_TYPE_DIRECT2) != 0 {
                    continue;
                }
                if cabac {
                    // mvd cache (neighbour MVDs for CABAC mvd contexts).
                    if uses_list(top_type, list) {
                        let b_xy = self.br_xy(top_xy as usize);
                        for k in 0..4 {
                            self.sl.mvd_cache[list][base - 8 + k] =
                                self.sl.mvd_table[list].get(b_xy + k).copied().unwrap_or([0, 0]);
                        }
                    } else {
                        for k in 0..4 {
                            self.sl.mvd_cache[list][base - 8 + k] = [0, 0];
                        }
                    }
                    if uses_list(left_type[LTOP], list) {
                        let b_xy = self.br_xy(left_xy[LTOP] as usize) + 6;
                        for y in 0..2usize {
                            self.sl.mvd_cache[list][base - 1 + 8 * y] = self.sl.mvd_table[list]
                                .get(b_xy.wrapping_sub(left_block[y] as usize))
                                .copied()
                                .unwrap_or([0, 0]);
                        }
                    } else {
                        self.sl.mvd_cache[list][base - 1] = [0, 0];
                        self.sl.mvd_cache[list][base - 1 + 8] = [0, 0];
                    }
                    if uses_list(left_type[LBOT], list) {
                        let b_xy = self.br_xy(left_xy[LBOT] as usize) + 6;
                        for y in 0..2usize {
                            self.sl.mvd_cache[list][base - 1 + 8 * (y + 2)] = self.sl.mvd_table[list]
                                .get(b_xy.wrapping_sub(left_block[2 + y] as usize))
                                .copied()
                                .unwrap_or([0, 0]);
                        }
                    } else {
                        self.sl.mvd_cache[list][base - 1 + 16] = [0, 0];
                        self.sl.mvd_cache[list][base - 1 + 24] = [0, 0];
                    }
                    self.sl.mvd_cache[list][base + 2 + 8 * 0] = [0, 0];
                    self.sl.mvd_cache[list][base + 2 + 8 * 2] = [0, 0];

                    if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
                        let base = SCAN8[0] as usize;
                        fill_rect(&mut self.sl.direct_cache, base, 4, 4, 8, (MB_TYPE_16X16 >> 1) as u8);
                        if is_direct(top_type) {
                            for k in 0..4 {
                                self.sl.direct_cache[base - 8 + k] = (MB_TYPE_DIRECT2 >> 1) as u8;
                            }
                        } else if is_8x8(top_type) {
                            let b8_xy = 4 * top_xy as usize;
                            let (v2, v3) = {
                                let pic = self.cur.as_ref().unwrap();
                                (pic.direct_at(b8_xy + 2), pic.direct_at(b8_xy + 3))
                            };
                            self.sl.direct_cache[base - 8] = v2;
                            self.sl.direct_cache[base - 8 + 2] = v3;
                        } else {
                            for k in 0..4 {
                                self.sl.direct_cache[base - 8 + k] = (MB_TYPE_16X16 >> 1) as u8;
                            }
                        }
                        for i in 0..2usize {
                            let lt = left_type[i];
                            let v = if is_direct(lt) {
                                (MB_TYPE_DIRECT2 >> 1) as u8
                            } else if is_8x8(lt) {
                                let idx = 4 * left_xy[i] as usize + 1 + (left_block[2 * i] & !1) as usize;
                                self.cur.as_ref().unwrap().direct_at(idx)
                            } else {
                                (MB_TYPE_16X16 >> 1) as u8
                            };
                            self.sl.direct_cache[base - 1 + 16 * i] = v;
                        }
                    }
                }
                self.sl.ref_cache[list][base + 2 + 8 * 0] = PART_NOT_AVAILABLE;
                self.sl.ref_cache[list][base + 2 + 8 * 2] = PART_NOT_AVAILABLE;
                self.sl.mv_cache[list][base + 2 + 8 * 0] = [0, 0];
                self.sl.mv_cache[list][base + 2 + 8 * 2] = [0, 0];
            }
        }
        self.sl.neighbor_transform_size =
            i32::from(is_8x8dct(self.sl.top_type)) + i32::from(is_8x8dct(self.sl.left_type[LTOP]));
    }

    /// `pred_intra_mode`.
    fn pred_intra_mode(&self, n: usize) -> usize {
        let index8 = SCAN8[n] as usize;
        let left = self.sl.intra4x4_pred_mode_cache[index8 - 1] as i32;
        let top = self.sl.intra4x4_pred_mode_cache[index8 - 8] as i32;
        let min = left.min(top);
        if min < 0 {
            DC_PRED
        } else {
            min as usize
        }
    }

    /// `write_back_intra_pred_mode`.
    fn write_back_intra_pred_mode(&mut self) {
        let i4x4 = self.br_xy(self.sl.mb_xy);
        let cache = self.sl.intra4x4_pred_mode_cache;
        self.sl.intra4x4_pred_mode[i4x4..i4x4 + 4].copy_from_slice(&cache[4 + 8 * 4..4 + 8 * 4 + 4]);
        self.sl.intra4x4_pred_mode[i4x4 + 4] = cache[7 + 8 * 3];
        self.sl.intra4x4_pred_mode[i4x4 + 5] = cache[7 + 8 * 2];
        self.sl.intra4x4_pred_mode[i4x4 + 6] = cache[7 + 8 * 1];
    }

    /// `write_back_non_zero_count`.
    fn write_back_non_zero_count(&mut self) {
        let mb_xy = self.sl.mb_xy;
        let cache = self.sl.non_zero_count_cache;
        let nnz = &mut self.cur.as_mut().unwrap().non_zero_count[mb_xy];
        nnz[0..4].copy_from_slice(&cache[4 + 8 * 1..4 + 8 * 1 + 4]);
        nnz[4..8].copy_from_slice(&cache[4 + 8 * 2..4 + 8 * 2 + 4]);
        nnz[8..12].copy_from_slice(&cache[4 + 8 * 3..4 + 8 * 3 + 4]);
        nnz[12..16].copy_from_slice(&cache[4 + 8 * 4..4 + 8 * 4 + 4]);
        nnz[16..20].copy_from_slice(&cache[4 + 8 * 6..4 + 8 * 6 + 4]);
        nnz[20..24].copy_from_slice(&cache[4 + 8 * 7..4 + 8 * 7 + 4]);
        nnz[32..36].copy_from_slice(&cache[4 + 8 * 11..4 + 8 * 11 + 4]);
        nnz[36..40].copy_from_slice(&cache[4 + 8 * 12..4 + 8 * 12 + 4]);
        if mb_xy < 3 {
        }
    }

    /// `write_back_motion_list`.
    fn write_back_motion_list(&mut self, b_xy: usize, b8_xy: usize, list: usize, mb_type: u32) {
        let cabac = self.cur_pps.as_ref().map(|p| p.cabac).unwrap_or(false);
        let br_xy = self.br_xy(self.sl.mb_xy);
        let pic = self.cur.as_mut().unwrap();
        let mv_src = self.sl.mv_cache[list];
        let b_stride = pic.b_stride;
        let mv_dst = &mut pic.motion_val[list];
        for row in 0..4 {
            for x in 0..4 {
                mv_dst[b_xy + row * b_stride + x] = mv_src[SCAN8[0] as usize + row * 8 + x];
            }
        }
        if cabac {
            let src = self.sl.mvd_cache[list];
            let s0 = SCAN8[0] as usize;
            let dst = &mut self.sl.mvd_table[list][br_xy..br_xy + 8];
            if is_skip(mb_type) {
                dst.fill([0, 0]);
            } else {
                dst[0..4].copy_from_slice(&src[s0 + 8 * 3..s0 + 8 * 3 + 4]);
                dst[3 + 3] = src[s0 + 3 + 8 * 0];
                dst[3 + 2] = src[s0 + 3 + 8 * 1];
                dst[3 + 1] = src[s0 + 3 + 8 * 2];
            }
        }
        let ref_cache = self.sl.ref_cache[list];
        let ref_index = &mut pic.ref_index[list];
        ref_index[b8_xy + 0] = ref_cache[SCAN8[0] as usize];
        ref_index[b8_xy + 1] = ref_cache[SCAN8[4] as usize];
        ref_index[b8_xy + 2] = ref_cache[SCAN8[8] as usize];
        ref_index[b8_xy + 3] = ref_cache[SCAN8[12] as usize];
    }

    /// `write_back_motion`.
    fn write_back_motion(&mut self, mb_type: u32) {
        let b_xy = 4 * self.sl.mb_x + 4 * self.sl.mb_y * self.b_stride;
        let b8_xy = 4 * self.sl.mb_xy;
        if uses_list(mb_type, 0) {
            self.write_back_motion_list(b_xy, b8_xy, 0, mb_type);
        } else {
            let pic = self.cur.as_mut().unwrap();
            for i in 0..4 {
                pic.ref_index[0][b8_xy + i] = LIST_NOT_USED;
            }
        }
        if uses_list(mb_type, 1) {
            self.write_back_motion_list(b_xy, b8_xy, 1, mb_type);
        }
        if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B
            && self.cur_pps.as_ref().map(|p| p.cabac).unwrap_or(false)
            && is_8x8(mb_type)
        {
            let d = &mut self.cur.as_mut().unwrap().direct_table;
            let o = 4 * self.sl.mb_xy;
            d[o + 1] = (self.sl.sub_mb_type[1] >> 1) as u8;
            d[o + 2] = (self.sl.sub_mb_type[2] >> 1) as u8;
            d[o + 3] = (self.sl.sub_mb_type[3] >> 1) as u8;
        }
    }

    /// `get_dct8x8_allowed`.
    fn get_dct8x8_allowed(&self) -> bool {
        let sps = self.cur_sps.as_ref().unwrap();
        let v = self.sl.sub_mb_type;
        if sps.direct_8x8_inference_flag {
            !v.iter().any(|&t| t & (MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_8X8) != 0)
        } else {
            !v.iter()
                .any(|&t| t & (MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_8X8 | MB_TYPE_DIRECT2) != 0)
        }
    }

    /// `fetch_diagonal_mv` (frame pictures).
    fn fetch_diagonal_mv(&mut self, i: usize, list: usize, part_width: usize) -> (i16, i16, i8) {
        let topright_ref = self.sl.ref_cache[list][i - 8 + part_width];
        if topright_ref != PART_NOT_AVAILABLE {
            let mv = self.sl.mv_cache[list][i - 8 + part_width];
            (mv[0], mv[1], topright_ref)
        } else {
            let mv = self.sl.mv_cache[list][i - 8 - 1];
            (mv[0], mv[1], self.sl.ref_cache[list][i - 8 - 1])
        }
    }

    /// `pred_motion`.
    fn pred_motion(&mut self, n: usize, part_width: usize, list: usize, rf: i8) -> (i32, i32) {
        let index8 = SCAN8[n] as usize;
        let top_ref = self.sl.ref_cache[list][index8 - 8];
        let left_ref = self.sl.ref_cache[list][index8 - 1];
        let a = self.sl.mv_cache[list][index8 - 1];
        let b = self.sl.mv_cache[list][index8 - 8];
        let (cx, cy, diagonal_ref) = self.fetch_diagonal_mv(index8, list, part_width);
        let c = [cx, cy];
        let match_count = i32::from(diagonal_ref == rf) + i32::from(top_ref == rf) + i32::from(left_ref == rf);
        if match_count > 1 {
            (mid_pred(a[0] as i32, b[0] as i32, c[0] as i32), mid_pred(a[1] as i32, b[1] as i32, c[1] as i32))
        } else if match_count == 1 {
            if left_ref == rf {
                (a[0] as i32, a[1] as i32)
            } else if top_ref == rf {
                (b[0] as i32, b[1] as i32)
            } else {
                (c[0] as i32, c[1] as i32)
            }
        } else if top_ref == PART_NOT_AVAILABLE && diagonal_ref == PART_NOT_AVAILABLE && left_ref != PART_NOT_AVAILABLE {
            (a[0] as i32, a[1] as i32)
        } else {
            (mid_pred(a[0] as i32, b[0] as i32, c[0] as i32), mid_pred(a[1] as i32, b[1] as i32, c[1] as i32))
        }
    }

    /// `pred_16x8_motion`.
    fn pred_16x8_motion(&mut self, n: usize, list: usize, rf: i8) -> (i32, i32) {
        if n == 0 {
            let top_ref = self.sl.ref_cache[list][SCAN8[0] as usize - 8];
            let b = self.sl.mv_cache[list][SCAN8[0] as usize - 8];
            if top_ref == rf {
                return (b[0] as i32, b[1] as i32);
            }
        } else {
            let left_ref = self.sl.ref_cache[list][SCAN8[8] as usize - 1];
            let a = self.sl.mv_cache[list][SCAN8[8] as usize - 1];
            if left_ref == rf {
                return (a[0] as i32, a[1] as i32);
            }
        }
        self.pred_motion(n, 4, list, rf)
    }

    /// `pred_8x16_motion`.
    fn pred_8x16_motion(&mut self, n: usize, list: usize, rf: i8) -> (i32, i32) {
        if n == 0 {
            let left_ref = self.sl.ref_cache[list][SCAN8[0] as usize - 1];
            let a = self.sl.mv_cache[list][SCAN8[0] as usize - 1];
            if left_ref == rf {
                return (a[0] as i32, a[1] as i32);
            }
        } else {
            let (cx, cy, diagonal_ref) = self.fetch_diagonal_mv(SCAN8[4] as usize, list, 2);
            let c = [cx, cy];
            if diagonal_ref == rf {
                return (c[0] as i32, c[1] as i32);
            }
        }
        self.pred_motion(n, 2, list, rf)
    }

    /// `pred_pskip_motion`.
    fn pred_pskip_motion(&mut self) {
        let top_ref: i32;
        let left_ref: i32;
        let diagonal_ref: i32;
        let mut a = [0i16; 2];
        let mut b = [0i16; 2];
        let mut c = [0i16; 2];
        let b_stride = self.b_stride;
        let left_type = self.sl.left_type[LTOP];
        let top_type = self.sl.top_type;
        let topright_type = self.sl.topright_type;
        let topleft_type = self.sl.topleft_type;
        let left_xy = self.sl.left_mb_xy[LTOP];
        let top_xy = self.sl.top_mb_xy;
        let topright_xy = self.sl.topright_mb_xy;
        let topleft_xy = self.sl.topleft_mb_xy;
        let left_block = *self.sl.left_block;
        let topleft_partition = self.sl.topleft_partition;

        for y in 0..4 {
            for x in 0..4 {
                self.sl.ref_cache[0][SCAN8[0] as usize + x + 8 * y] = 0;
            }
        }

        let pic = self.cur.as_ref().unwrap();
        if uses_list(left_type, 0) {
            left_ref = pic.ref_index[0][4 * left_xy as usize + 1 + (left_block[0] & !1) as usize] as i32;
            a = pic.motion_val[0][self.mb2b_xy(left_xy as usize) + 3 + b_stride * left_block[0] as usize];
            if left_ref == 0 && a == [0, 0] {
                return self.pskip_zeromv();
            }
        } else if left_type != 0 {
            left_ref = LIST_NOT_USED as i32;
        } else {
            return self.pskip_zeromv();
        }

        let pic = self.cur.as_ref().unwrap();
        if uses_list(top_type, 0) {
            top_ref = pic.ref_index[0][4 * top_xy as usize + 2] as i32;
            b = pic.motion_val[0][self.mb2b_xy(top_xy as usize) + 3 * b_stride];
            if top_ref == 0 && b == [0, 0] {
                return self.pskip_zeromv();
            }
        } else if top_type != 0 {
            top_ref = LIST_NOT_USED as i32;
        } else {
            return self.pskip_zeromv();
        }

        let pic = self.cur.as_ref().unwrap();
        if uses_list(topright_type, 0) {
            diagonal_ref = pic.ref_index[0][4 * topright_xy as usize + 2] as i32;
            c = pic.motion_val[0][self.mb2b_xy(topright_xy as usize) + 3 * b_stride];
        } else if topright_type != 0 {
            diagonal_ref = LIST_NOT_USED as i32;
        } else if uses_list(topleft_type, 0) {
            diagonal_ref = pic.ref_index[0]
                [4 * topleft_xy as usize + 1 + (topleft_partition & 2) as usize] as i32;
            c = pic.motion_val[0][self.mb2b_xy(topleft_xy as usize)
                + 3
                + b_stride
                + (topleft_partition & 2 * b_stride as i32) as usize];
        } else if topleft_type != 0 {
            diagonal_ref = LIST_NOT_USED as i32;
        } else {
            diagonal_ref = PART_NOT_AVAILABLE as i32;
        }

        let a = [a[0] as i32, a[1] as i32];
        let b = [b[0] as i32, b[1] as i32];
        let c = [c[0] as i32, c[1] as i32];
        let match_count = i32::from(diagonal_ref == 0) + i32::from(top_ref == 0) + i32::from(left_ref == 0);
        let (mx, my) = if match_count > 1 {
            (mid_pred(a[0], b[0], c[0]), mid_pred(a[1], b[1], c[1]))
        } else if match_count == 1 {
            if left_ref == 0 {
                (a[0], a[1])
            } else if top_ref == 0 {
                (b[0], b[1])
            } else {
                (c[0], c[1])
            }
        } else {
            (mid_pred(a[0], b[0], c[0]), mid_pred(a[1], b[1], c[1]))
        };
        for row in 0..4 {
            for x in 0..4 {
                self.sl.mv_cache[0][SCAN8[0] as usize + row * 8 + x] = [mx as i16, my as i16];
            }
        }
    }

    fn pskip_zeromv(&mut self) {
        for row in 0..4 {
            for x in 0..4 {
                self.sl.mv_cache[0][SCAN8[0] as usize + row * 8 + x] = [0, 0];
            }
        }
    }
}

// ===========================================================================
// B-slice direct motion prediction (h264_direct.c), frame pictures
// ===========================================================================

const MB_TYPE_16X16_OR_INTRA: u32 =
    MB_TYPE_16X16 | MB_TYPE_INTRA4X4 | MB_TYPE_INTRA16X16 | MB_TYPE_INTRA_PCM;

impl H264Decoder {
    /// `ff_h264_pred_direct_motion`.
    fn pred_direct_motion(&mut self, mb_type: &mut u32) {
        if self.sl.sh.direct_spatial_mv_pred {
            self.pred_spatial_direct_motion(mb_type);
        } else {
            self.pred_temp_direct_motion(mb_type);
        }
    }

    /// `pred_spatial_direct_motion` (frame pictures).
    fn pred_spatial_direct_motion(&mut self, mb_type: &mut u32) {
        let is_b8x8 = is_8x8(*mb_type);
        let mut sub_mb_type = MB_TYPE_L0L1;
        let mut ref_ = [0i32; 2];
        let mut mv = [[0i32; 2]; 2];

        for list in 0..2usize {
            let left_ref = self.sl.ref_cache[list][SCAN8[0] as usize - 1] as i32;
            let top_ref = self.sl.ref_cache[list][SCAN8[0] as usize - 8] as i32;
            let mut refc = self.sl.ref_cache[list][SCAN8[0] as usize - 8 + 4] as i32;
            let mut c_mv = self.sl.mv_cache[list][SCAN8[0] as usize - 8 + 4];
            if refc == PART_NOT_AVAILABLE as i32 {
                refc = self.sl.ref_cache[list][SCAN8[0] as usize - 8 - 1] as i32;
                c_mv = self.sl.mv_cache[list][SCAN8[0] as usize - 8 - 1];
            }
            ref_[list] = (left_ref as u32).min(top_ref as u32).min(refc as u32) as i32;
            if ref_[list] >= 0 {
                let a = self.sl.mv_cache[list][SCAN8[0] as usize - 1];
                let b = self.sl.mv_cache[list][SCAN8[0] as usize - 8];
                let match_count = i32::from(left_ref == ref_[list])
                    + i32::from(top_ref == ref_[list])
                    + i32::from(refc == ref_[list]);
                if match_count > 1 {
                    mv[list] = [
                        mid_pred(a[0] as i32, b[0] as i32, c_mv[0] as i32),
                        mid_pred(a[1] as i32, b[1] as i32, c_mv[1] as i32),
                    ];
                } else if left_ref == ref_[list] {
                    mv[list] = [a[0] as i32, a[1] as i32];
                } else if top_ref == ref_[list] {
                    mv[list] = [b[0] as i32, b[1] as i32];
                } else {
                    mv[list] = [c_mv[0] as i32, c_mv[1] as i32];
                }
            } else {
                let mask = !(MB_TYPE_L0 << (2 * list));
                mv[list] = [0, 0];
                ref_[list] = -1;
                if !is_b8x8 {
                    *mb_type &= mask;
                }
                sub_mb_type &= mask;
            }
        }
        if ref_[0] < 0 && ref_[1] < 0 {
            ref_ = [0, 0];
            if !is_b8x8 {
                *mb_type |= MB_TYPE_L0L1;
            }
            sub_mb_type |= MB_TYPE_L0L1;
        }

        if !is_b8x8 && mv[0] == [0, 0] && mv[1] == [0, 0] {
            fill_rect(&mut self.sl.ref_cache[0], SCAN8[0] as usize, 4, 4, 8, ref_[0] as i8);
            fill_rect(&mut self.sl.ref_cache[1], SCAN8[0] as usize, 4, 4, 8, ref_[1] as i8);
            fill_rect(&mut self.sl.mv_cache[0], SCAN8[0] as usize, 4, 4, 8, [0, 0]);
            fill_rect(&mut self.sl.mv_cache[1], SCAN8[0] as usize, 4, 4, 8, [0, 0]);
            *mb_type = (*mb_type
                & !(MB_TYPE_8X8 | MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_P1L0 | MB_TYPE_P1L1))
                | MB_TYPE_16X16
                | MB_TYPE_DIRECT2;
            return;
        }

        // Colocated picture is a frame (no PAFF/MBAFF support).
        let col = match self.ref_list[1].first().and_then(|e| e.parent) {
            Some(p) => p,
            None => return,
        };
        let mb_xy = self.sl.mb_xy;
        let mb_type_col = self.pool[col].mb_type_at(mb_xy as isize) | 0;
        let b4_stride = self.b_stride;
        let col_b_xy = self.mb2b_xy(mb_xy);
        let l1mv0: Vec<[i16; 2]> =
            self.pool[col].motion_val[0][col_b_xy..(col_b_xy + 4 * b4_stride).min(self.pool[col].motion_val[0].len())].to_vec();
        let l1mv1: Vec<[i16; 2]> =
            self.pool[col].motion_val[1][col_b_xy..(col_b_xy + 4 * b4_stride).min(self.pool[col].motion_val[1].len())].to_vec();
        let l1ref0: [i8; 4] = {
            let s = 4 * mb_xy;
            let v = &self.pool[col].ref_index[0];
            [v[s], v[s + 1], v[s + 2], v[s + 3]]
        };
        let l1ref1: [i8; 4] = {
            let s = 4 * mb_xy;
            let v = &self.pool[col].ref_index[1];
            [v[s], v[s + 1], v[s + 2], v[s + 3]]
        };
        let col_long_ref = self.pool[col].long_ref;
        let col_intra = is_intra(mb_type_col);
        let direct_8x8_inference = self.cur_sps.as_ref().map(|s| s.direct_8x8_inference_flag).unwrap_or(true);

        // single_col: colocated picture is a frame.
        sub_mb_type |= MB_TYPE_16X16 | MB_TYPE_DIRECT2;
        if !is_b8x8 && mb_type_col & MB_TYPE_16X16_OR_INTRA != 0 {
            *mb_type |= MB_TYPE_16X16 | MB_TYPE_DIRECT2;
        } else if !is_b8x8 && mb_type_col & (MB_TYPE_16X8 | MB_TYPE_8X16) != 0 {
            *mb_type |= MB_TYPE_DIRECT2 | (mb_type_col & (MB_TYPE_16X8 | MB_TYPE_8X16));
        } else {
            if !direct_8x8_inference {
                sub_mb_type = sub_mb_type.wrapping_add(MB_TYPE_8X8.wrapping_sub(MB_TYPE_16X16));
            }
            *mb_type |= MB_TYPE_8X8;
        }

        if is_16x16(*mb_type) {
            fill_rect(&mut self.sl.ref_cache[0], SCAN8[0] as usize, 4, 4, 8, ref_[0] as i8);
            fill_rect(&mut self.sl.ref_cache[1], SCAN8[0] as usize, 4, 4, 8, ref_[1] as i8);
            let (a, b);
            if !col_intra
                && !col_long_ref
                && ((l1ref0[0] == 0 && l1mv0.get(0).map(|m| m[0].abs() <= 1 && m[1].abs() <= 1).unwrap_or(false))
                    || (l1ref0[0] < 0
                        && l1ref1[0] == 0
                        && l1mv1.get(0).map(|m| m[0].abs() <= 1 && m[1].abs() <= 1).unwrap_or(false)))
            {
                a = if ref_[0] > 0 { mv[0] } else { [0, 0] };
                b = if ref_[1] > 0 { mv[1] } else { [0, 0] };
            } else {
                a = mv[0];
                b = mv[1];
            }
            fill_rect(&mut self.sl.mv_cache[0], SCAN8[0] as usize, 4, 4, 8, [a[0] as i16, a[1] as i16]);
            fill_rect(&mut self.sl.mv_cache[1], SCAN8[0] as usize, 4, 4, 8, [b[0] as i16, b[1] as i16]);
        } else {
            let mut n = 0;
            for i8 in 0..4usize {
                let x8 = i8 & 1;
                let y8 = i8 >> 1;
                if is_b8x8 && !is_direct(self.sl.sub_mb_type[i8]) {
                    continue;
                }
                self.sl.sub_mb_type[i8] = sub_mb_type;
                fill_rect(&mut self.sl.mv_cache[0], SCAN8[i8 * 4] as usize, 2, 2, 8, [mv[0][0] as i16, mv[0][1] as i16]);
                fill_rect(&mut self.sl.mv_cache[1], SCAN8[i8 * 4] as usize, 2, 2, 8, [mv[1][0] as i16, mv[1][1] as i16]);
                fill_rect(&mut self.sl.ref_cache[0], SCAN8[i8 * 4] as usize, 2, 2, 8, ref_[0] as i8);
                fill_rect(&mut self.sl.ref_cache[1], SCAN8[i8 * 4] as usize, 2, 2, 8, ref_[1] as i8);

                if !col_intra
                    && !col_long_ref
                    && (l1ref0[i8] == 0 || (l1ref0[i8] < 0 && l1ref1[i8] == 0))
                {
                    let l1mv = if l1ref0[i8] == 0 { &l1mv0 } else { &l1mv1 };
                    if is_sub_8x8(sub_mb_type) {
                        let mv_col = l1mv.get(x8 * 3 + y8 * 3 * b4_stride).copied().unwrap_or([0, 0]);
                        if mv_col[0].abs() <= 1 && mv_col[1].abs() <= 1 {
                            if ref_[0] == 0 {
                                fill_rect(&mut self.sl.mv_cache[0], SCAN8[i8 * 4] as usize, 2, 2, 8, [0, 0]);
                            }
                            if ref_[1] == 0 {
                                fill_rect(&mut self.sl.mv_cache[1], SCAN8[i8 * 4] as usize, 2, 2, 8, [0, 0]);
                            }
                            n += 4;
                        }
                    } else {
                        let mut m = 0;
                        for i4 in 0..4usize {
                            let mv_col = l1mv
                                .get(x8 * 2 + (i4 & 1) + (y8 * 2 + (i4 >> 1)) * b4_stride)
                                .copied()
                                .unwrap_or([0, 0]);
                            if mv_col[0].abs() <= 1 && mv_col[1].abs() <= 1 {
                                if ref_[0] == 0 {
                                    self.sl.mv_cache[0][SCAN8[i8 * 4 + i4] as usize] = [0, 0];
                                }
                                if ref_[1] == 0 {
                                    self.sl.mv_cache[1][SCAN8[i8 * 4 + i4] as usize] = [0, 0];
                                }
                                m += 1;
                            }
                        }
                        if m & 3 == 0 {
                            self.sl.sub_mb_type[i8] = self.sl.sub_mb_type[i8].wrapping_add(MB_TYPE_16X16.wrapping_sub(MB_TYPE_8X8));
                        }
                        n += m;
                    }
                }
            }
            if !is_b8x8 && n & 15 == 0 {
                *mb_type = (*mb_type
                    & !(MB_TYPE_8X8 | MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_P1L0 | MB_TYPE_P1L1))
                    | MB_TYPE_16X16
                    | MB_TYPE_DIRECT2;
            }
        }
    }

    /// `pred_temp_direct_motion` (frame pictures).
    fn pred_temp_direct_motion(&mut self, mb_type: &mut u32) {
        let is_b8x8 = is_8x8(*mb_type);
        let col = match self.ref_list[1].first().and_then(|e| e.parent) {
            Some(p) => p,
            None => return,
        };
        let mb_xy = self.sl.mb_xy;
        let mb_type_col = self.pool[col].mb_type_at(mb_xy as isize) | 0;
        let mut sub_mb_type = MB_TYPE_16X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT2;
        let direct_8x8_inference = self.cur_sps.as_ref().map(|s| s.direct_8x8_inference_flag).unwrap_or(true);
        if !is_b8x8 && (mb_type_col & MB_TYPE_16X16_OR_INTRA) != 0 {
            *mb_type |= MB_TYPE_16X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT2;
        } else if !is_b8x8 && (mb_type_col & (MB_TYPE_16X8 | MB_TYPE_8X16)) != 0 {
            *mb_type |= MB_TYPE_L0L1 | MB_TYPE_DIRECT2 | (mb_type_col & (MB_TYPE_16X8 | MB_TYPE_8X16));
        } else {
            if !direct_8x8_inference {
                sub_mb_type = MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT2;
            }
            *mb_type |= MB_TYPE_8X8 | MB_TYPE_L0L1;
        }

        let b4_stride = self.b_stride;
        let col_b_xy = self.mb2b_xy(mb_xy);
        let l1mv0: Vec<[i16; 2]> =
            self.pool[col].motion_val[0][col_b_xy..(col_b_xy + 4 * b4_stride).min(self.pool[col].motion_val[0].len())].to_vec();
        let l1mv1: Vec<[i16; 2]> =
            self.pool[col].motion_val[1][col_b_xy..(col_b_xy + 4 * b4_stride).min(self.pool[col].motion_val[1].len())].to_vec();
        let l1ref0: [i8; 4] = {
            let s = 4 * mb_xy;
            let v = &self.pool[col].ref_index[0];
            [v[s], v[s + 1], v[s + 2], v[s + 3]]
        };
        let l1ref1: [i8; 4] = {
            let s = 4 * mb_xy;
            let v = &self.pool[col].ref_index[1];
            [v[s], v[s + 1], v[s + 2], v[s + 3]]
        };
        let col_intra = is_intra(mb_type_col);
        let map0 = self.sl.map_col_to_list0[0];
        let map1 = self.sl.map_col_to_list0[1];
        let dsf = self.sl.dist_scale_factor;

        if is_16x16(*mb_type) {
            fill_rect(&mut self.sl.ref_cache[1], SCAN8[0] as usize, 4, 4, 8, 0);
            let (ref_, mv0, mv1);
            if col_intra {
                ref_ = 0;
                mv0 = [0, 0];
                mv1 = [0, 0];
            } else {
                let ref0 = if l1ref0[0] >= 0 {
                    map0[(l1ref0[0] as usize).min(47)]
                } else {
                    map1[(l1ref1[0] as usize).min(47)]
                };
                let scale = dsf[(ref0 as usize).min(31)];
                let mv_col = if l1ref0[0] >= 0 {
                    l1mv0.get(0).copied().unwrap_or([0, 0])
                } else {
                    l1mv1.get(0).copied().unwrap_or([0, 0])
                };
                let mv_l0 = [scale * mv_col[0] as i32 + 128 >> 8, scale * mv_col[1] as i32 + 128 >> 8];
                ref_ = ref0;
                mv0 = mv_l0;
                mv1 = [mv_l0[0] - mv_col[0] as i32, mv_l0[1] - mv_col[1] as i32];
            }
            fill_rect(&mut self.sl.ref_cache[0], SCAN8[0] as usize, 4, 4, 8, ref_ as i8);
            fill_rect(&mut self.sl.mv_cache[0], SCAN8[0] as usize, 4, 4, 8, [mv0[0] as i16, mv0[1] as i16]);
            fill_rect(&mut self.sl.mv_cache[1], SCAN8[0] as usize, 4, 4, 8, [mv1[0] as i16, mv1[1] as i16]);
        } else {
            for i8 in 0..4usize {
                let x8 = i8 & 1;
                let y8 = i8 >> 1;
                if is_b8x8 && !is_direct(self.sl.sub_mb_type[i8]) {
                    continue;
                }
                self.sl.sub_mb_type[i8] = sub_mb_type;
                fill_rect(&mut self.sl.ref_cache[1], SCAN8[i8 * 4] as usize, 2, 2, 8, 0);
                if col_intra {
                    fill_rect(&mut self.sl.ref_cache[0], SCAN8[i8 * 4] as usize, 2, 2, 8, 0);
                    fill_rect(&mut self.sl.mv_cache[0], SCAN8[i8 * 4] as usize, 2, 2, 8, [0, 0]);
                    fill_rect(&mut self.sl.mv_cache[1], SCAN8[i8 * 4] as usize, 2, 2, 8, [0, 0]);
                    continue;
                }
                let (ref0, l1mv) = if l1ref0[i8] >= 0 {
                    (map0[(l1ref0[i8] as usize).min(47)], &l1mv0)
                } else {
                    (map1[(l1ref1[i8] as usize).min(47)], &l1mv1)
                };
                let scale = dsf[(ref0 as usize).min(31)];
                fill_rect(&mut self.sl.ref_cache[0], SCAN8[i8 * 4] as usize, 2, 2, 8, ref0 as i8);
                if is_sub_8x8(sub_mb_type) {
                    let mv_col = l1mv.get(x8 * 3 + y8 * 3 * b4_stride).copied().unwrap_or([0, 0]);
                    let mx = scale * mv_col[0] as i32 + 128 >> 8;
                    let my = scale * mv_col[1] as i32 + 128 >> 8;
                    fill_rect(&mut self.sl.mv_cache[0], SCAN8[i8 * 4] as usize, 2, 2, 8, [mx as i16, my as i16]);
                    fill_rect(&mut self.sl.mv_cache[1], SCAN8[i8 * 4] as usize, 2, 2, 8,
                        [(mx - mv_col[0] as i32) as i16, (my - mv_col[1] as i32) as i16]);
                } else {
                    for i4 in 0..4usize {
                        let mv_col = l1mv
                            .get(x8 * 2 + (i4 & 1) + (y8 * 2 + (i4 >> 1)) * b4_stride)
                            .copied()
                            .unwrap_or([0, 0]);
                        let mx = scale * mv_col[0] as i32 + 128 >> 8;
                        let my = scale * mv_col[1] as i32 + 128 >> 8;
                        let idx = SCAN8[i8 * 4 + i4] as usize;
                        self.sl.mv_cache[0][idx] = [mx as i16, my as i16];
                        self.sl.mv_cache[1][idx] = [(mx - mv_col[0] as i32) as i16, (my - mv_col[1] as i32) as i16];
                    }
                }
            }
        }
    }
}

/// `mid_pred` (libavutil/common.h).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {    let (mut a, mut b, c) = (a, b, c);
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        b = c;
    }
    if a > b {
        b = a;
    }
    b
}

#[inline]
fn top_xy_of(mb_xy: usize, mb_stride: usize) -> usize {
    mb_xy - mb_stride
}

/// Fill a `w`x`h` rectangle of a cache with stride 8 starting at `base`.
fn fill_rect<T: Copy>(cache: &mut [T], base: usize, w: usize, h: usize, stride: usize, v: T) {
    for y in 0..h {
        for x in 0..w {
            let i = base.wrapping_add(y * stride).wrapping_add(x);
            if i < cache.len() {
                cache[i] = v;
            }
        }
    }
}


/// Read a pixel relative to a block origin.
#[inline]
fn px(d: &[Sample], off: usize, stride: usize, x: isize, y: isize) -> i32 {
    d[(off as isize + y * stride as isize + x) as usize] as i32
}

/// `pred8x8l_*`: 8x8 luma intra prediction (High profile I8x8), 8-bit.
fn pred8x8l(dst: &mut [Sample], off: usize, stride: usize, mode: usize, has_topleft: bool, has_topright: bool, bd: u32) {
    let g = |x: isize, y: isize| px(dst, off, stride, x, y);
    let mut l = [0i32; 8];
    let mut t = [0i32; 16];
    let lt;
    {
        l[0] = ((if has_topleft { g(-1, -1) } else { g(-1, 0) }) + 2 * g(-1, 0) + g(-1, 1) + 2) >> 2;
        for y in 1..=6 {
            l[y] = (g(-1, y as isize - 1) + 2 * g(-1, y as isize) + g(-1, y as isize + 1) + 2) >> 2;
        }
        l[7] = (g(-1, 6) + 3 * g(-1, 7) + 2) >> 2;
        t[0] = ((if has_topleft { g(-1, -1) } else { g(0, -1) }) + 2 * g(0, -1) + g(1, -1) + 2) >> 2;
        for x in 1..=6 {
            t[x] = (g(x as isize - 1, -1) + 2 * g(x as isize, -1) + g(x as isize + 1, -1) + 2) >> 2;
        }
        t[7] = ((if has_topright { g(8, -1) } else { g(7, -1) }) + 2 * g(7, -1) + g(6, -1) + 2) >> 2;
        if has_topright {
            for x in 8..=14 {
                t[x] = (g(x as isize - 1, -1) + 2 * g(x as isize, -1) + g(x as isize + 1, -1) + 2) >> 2;
            }
            t[15] = (g(14, -1) + 3 * g(15, -1) + 2) >> 2;
        } else {
            let v = g(7, -1);
            for x in 8..16 {
                t[x] = v;
            }
        }
        lt = (g(-1, 0) + 2 * g(-1, -1) + g(0, -1) + 2) >> 2;
    }
    let mut put = |x: usize, y: usize, v: i32| {
        dst[off + y * stride + x] = store_pixel(v, bd);
    };
    match mode {
        0 => {
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, t[x]);
                }
            }
        }
        1 => {
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, l[y]);
                }
            }
        }
        2 => {
            let dc = (l.iter().sum::<i32>() + t[..8].iter().sum::<i32>() + 8) >> 4;
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, dc);
                }
            }
        }
        3 => {
            // down-left
            put(0, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(0, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(1, 0, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(0, 2, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(1, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(2, 0, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(0, 3, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(1, 2, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(2, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(3, 0, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(0, 4, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(1, 3, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(2, 2, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(3, 1, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(4, 0, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(0, 5, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(1, 4, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(2, 3, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(3, 2, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(4, 1, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(5, 0, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(0, 6, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(1, 5, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(2, 4, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(3, 3, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(4, 2, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(5, 1, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(6, 0, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(0, 7, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(1, 6, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(2, 5, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(3, 4, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(4, 3, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(5, 2, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(6, 1, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(7, 0, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(1, 7, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(2, 6, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(3, 5, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(4, 4, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(5, 3, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(6, 2, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(7, 1, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(2, 7, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(3, 6, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(4, 5, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(5, 4, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(6, 3, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(7, 2, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(3, 7, (t[10] + 2 * t[11] + t[12] + 2) >> 2);
            put(4, 6, (t[10] + 2 * t[11] + t[12] + 2) >> 2);
            put(5, 5, (t[10] + 2 * t[11] + t[12] + 2) >> 2);
            put(6, 4, (t[10] + 2 * t[11] + t[12] + 2) >> 2);
            put(7, 3, (t[10] + 2 * t[11] + t[12] + 2) >> 2);
            put(4, 7, (t[11] + 2 * t[12] + t[13] + 2) >> 2);
            put(5, 6, (t[11] + 2 * t[12] + t[13] + 2) >> 2);
            put(6, 5, (t[11] + 2 * t[12] + t[13] + 2) >> 2);
            put(7, 4, (t[11] + 2 * t[12] + t[13] + 2) >> 2);
            put(5, 7, (t[12] + 2 * t[13] + t[14] + 2) >> 2);
            put(6, 6, (t[12] + 2 * t[13] + t[14] + 2) >> 2);
            put(7, 5, (t[12] + 2 * t[13] + t[14] + 2) >> 2);
            put(6, 7, (t[13] + 2 * t[14] + t[15] + 2) >> 2);
            put(7, 6, (t[13] + 2 * t[14] + t[15] + 2) >> 2);
            put(7, 7, (t[14] + 3 * t[15] + 2) >> 2);
        }
        4 => {
            // down-right
            put(0, 7, (l[7] + 2 * l[6] + l[5] + 2) >> 2);
            put(0, 6, (l[6] + 2 * l[5] + l[4] + 2) >> 2);
            put(1, 7, (l[6] + 2 * l[5] + l[4] + 2) >> 2);
            put(0, 5, (l[5] + 2 * l[4] + l[3] + 2) >> 2);
            put(1, 6, (l[5] + 2 * l[4] + l[3] + 2) >> 2);
            put(2, 7, (l[5] + 2 * l[4] + l[3] + 2) >> 2);
            put(0, 4, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
            put(1, 5, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
            put(2, 6, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
            put(3, 7, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
            put(0, 3, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(1, 4, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(2, 5, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(3, 6, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(4, 7, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(0, 2, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(1, 3, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(2, 4, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(3, 5, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(4, 6, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(5, 7, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(0, 1, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(1, 2, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(2, 3, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(3, 4, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(4, 5, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(5, 6, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(6, 7, (l[1] + 2 * l[0] + lt + 2) >> 2);
            for i in 0..8 {
                put(i, i, (l[0] + 2 * lt + t[0] + 2) >> 2);
            }
            put(1, 0, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(2, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(3, 2, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(4, 3, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(5, 4, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(6, 5, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(7, 6, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(2, 0, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(3, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(4, 2, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(5, 3, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(6, 4, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(7, 5, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(3, 0, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(4, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(5, 2, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(6, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(7, 4, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(4, 0, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(5, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(6, 2, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(7, 3, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(5, 0, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(6, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(7, 2, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(6, 0, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(7, 1, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(7, 0, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
        }
        5 => {
            // vertical-right
            put(0, 6, (l[5] + 2 * l[4] + l[3] + 2) >> 2);
            put(0, 7, (l[6] + 2 * l[5] + l[4] + 2) >> 2);
            put(0, 4, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(1, 6, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(0, 5, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
            put(1, 7, (l[4] + 2 * l[3] + l[2] + 2) >> 2);
            put(0, 2, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(1, 4, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(2, 6, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(0, 3, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(1, 5, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(2, 7, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(0, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(1, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(2, 5, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(3, 7, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(0, 0, (lt + t[0] + 1) >> 1);
            put(1, 2, (lt + t[0] + 1) >> 1);
            put(2, 4, (lt + t[0] + 1) >> 1);
            put(3, 6, (lt + t[0] + 1) >> 1);
            put(1, 1, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(2, 3, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(3, 5, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(4, 7, (lt + 2 * t[0] + t[1] + 2) >> 2);
            put(1, 0, (t[0] + t[1] + 1) >> 1);
            put(2, 2, (t[0] + t[1] + 1) >> 1);
            put(3, 4, (t[0] + t[1] + 1) >> 1);
            put(4, 6, (t[0] + t[1] + 1) >> 1);
            put(2, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(3, 3, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(4, 5, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(5, 7, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(2, 0, (t[1] + t[2] + 1) >> 1);
            put(3, 2, (t[1] + t[2] + 1) >> 1);
            put(4, 4, (t[1] + t[2] + 1) >> 1);
            put(5, 6, (t[1] + t[2] + 1) >> 1);
            put(3, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(4, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(5, 5, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(6, 7, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(3, 0, (t[2] + t[3] + 1) >> 1);
            put(4, 2, (t[2] + t[3] + 1) >> 1);
            put(5, 4, (t[2] + t[3] + 1) >> 1);
            put(6, 6, (t[2] + t[3] + 1) >> 1);
            put(4, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(5, 3, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(6, 5, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(7, 7, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(4, 0, (t[3] + t[4] + 1) >> 1);
            put(5, 2, (t[3] + t[4] + 1) >> 1);
            put(6, 4, (t[3] + t[4] + 1) >> 1);
            put(7, 6, (t[3] + t[4] + 1) >> 1);
            put(5, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(6, 3, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(7, 5, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(5, 0, (t[4] + t[5] + 1) >> 1);
            put(6, 2, (t[4] + t[5] + 1) >> 1);
            put(7, 4, (t[4] + t[5] + 1) >> 1);
            put(6, 1, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(7, 3, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(6, 0, (t[5] + t[6] + 1) >> 1);
            put(7, 2, (t[5] + t[6] + 1) >> 1);
            put(7, 1, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(7, 0, (t[6] + t[7] + 1) >> 1);
        }
        6 => {
            // horizontal-down
            put(0, 7, (l[6] + l[7] + 1) >> 1);
            put(1, 7, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
            put(0, 6, (l[5] + l[6] + 1) >> 1);
            put(2, 7, (l[5] + l[6] + 1) >> 1);
            put(1, 6, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
            put(3, 7, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
            put(0, 5, (l[4] + l[5] + 1) >> 1);
            put(2, 6, (l[4] + l[5] + 1) >> 1);
            put(4, 7, (l[4] + l[5] + 1) >> 1);
            put(1, 5, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
            put(3, 6, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
            put(5, 7, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
            put(0, 4, (l[3] + l[4] + 1) >> 1);
            put(2, 5, (l[3] + l[4] + 1) >> 1);
            put(4, 6, (l[3] + l[4] + 1) >> 1);
            put(6, 7, (l[3] + l[4] + 1) >> 1);
            put(1, 4, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
            put(3, 5, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
            put(5, 6, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
            put(7, 7, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
            put(0, 3, (l[2] + l[3] + 1) >> 1);
            put(2, 4, (l[2] + l[3] + 1) >> 1);
            put(4, 5, (l[2] + l[3] + 1) >> 1);
            put(6, 6, (l[2] + l[3] + 1) >> 1);
            put(1, 3, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(3, 4, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(5, 5, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(7, 6, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(0, 2, (l[1] + l[2] + 1) >> 1);
            put(2, 3, (l[1] + l[2] + 1) >> 1);
            put(4, 4, (l[1] + l[2] + 1) >> 1);
            put(6, 5, (l[1] + l[2] + 1) >> 1);
            put(1, 2, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(3, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(5, 4, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(7, 5, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(0, 1, (l[0] + l[1] + 1) >> 1);
            put(2, 2, (l[0] + l[1] + 1) >> 1);
            put(4, 3, (l[0] + l[1] + 1) >> 1);
            put(6, 4, (l[0] + l[1] + 1) >> 1);
            put(1, 1, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(3, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(5, 3, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(7, 4, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(0, 0, (lt + l[0] + 1) >> 1);
            put(2, 1, (lt + l[0] + 1) >> 1);
            put(4, 2, (lt + l[0] + 1) >> 1);
            put(6, 3, (lt + l[0] + 1) >> 1);
            put(1, 0, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(3, 1, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(5, 2, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(7, 3, (l[0] + 2 * lt + t[0] + 2) >> 2);
            put(2, 0, (t[1] + 2 * t[0] + lt + 2) >> 2);
            put(4, 1, (t[1] + 2 * t[0] + lt + 2) >> 2);
            put(6, 2, (t[1] + 2 * t[0] + lt + 2) >> 2);
            put(3, 0, (t[2] + 2 * t[1] + t[0] + 2) >> 2);
            put(5, 1, (t[2] + 2 * t[1] + t[0] + 2) >> 2);
            put(7, 2, (t[2] + 2 * t[1] + t[0] + 2) >> 2);
            put(4, 0, (t[3] + 2 * t[2] + t[1] + 2) >> 2);
            put(6, 1, (t[3] + 2 * t[2] + t[1] + 2) >> 2);
            put(5, 0, (t[4] + 2 * t[3] + t[2] + 2) >> 2);
            put(7, 1, (t[4] + 2 * t[3] + t[2] + 2) >> 2);
            put(6, 0, (t[5] + 2 * t[4] + t[3] + 2) >> 2);
            put(7, 0, (t[6] + 2 * t[5] + t[4] + 2) >> 2);
        }
        7 => {
            // vertical-left
            put(0, 0, (t[0] + t[1] + 1) >> 1);
            put(0, 1, (t[0] + 2 * t[1] + t[2] + 2) >> 2);
            put(0, 2, (t[1] + t[2] + 1) >> 1);
            put(1, 0, (t[1] + t[2] + 1) >> 1);
            put(0, 3, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(1, 1, (t[1] + 2 * t[2] + t[3] + 2) >> 2);
            put(0, 4, (t[2] + t[3] + 1) >> 1);
            put(1, 2, (t[2] + t[3] + 1) >> 1);
            put(2, 0, (t[2] + t[3] + 1) >> 1);
            put(0, 5, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(1, 3, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(2, 1, (t[2] + 2 * t[3] + t[4] + 2) >> 2);
            put(0, 6, (t[3] + t[4] + 1) >> 1);
            put(1, 4, (t[3] + t[4] + 1) >> 1);
            put(2, 2, (t[3] + t[4] + 1) >> 1);
            put(3, 0, (t[3] + t[4] + 1) >> 1);
            put(0, 7, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(1, 5, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(2, 3, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(3, 1, (t[3] + 2 * t[4] + t[5] + 2) >> 2);
            put(1, 6, (t[4] + t[5] + 1) >> 1);
            put(2, 4, (t[4] + t[5] + 1) >> 1);
            put(3, 2, (t[4] + t[5] + 1) >> 1);
            put(4, 0, (t[4] + t[5] + 1) >> 1);
            put(1, 7, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(2, 5, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(3, 3, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(4, 1, (t[4] + 2 * t[5] + t[6] + 2) >> 2);
            put(2, 6, (t[5] + t[6] + 1) >> 1);
            put(3, 4, (t[5] + t[6] + 1) >> 1);
            put(4, 2, (t[5] + t[6] + 1) >> 1);
            put(5, 0, (t[5] + t[6] + 1) >> 1);
            put(2, 7, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(3, 5, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(4, 3, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(5, 1, (t[5] + 2 * t[6] + t[7] + 2) >> 2);
            put(3, 6, (t[6] + t[7] + 1) >> 1);
            put(4, 4, (t[6] + t[7] + 1) >> 1);
            put(5, 2, (t[6] + t[7] + 1) >> 1);
            put(6, 0, (t[6] + t[7] + 1) >> 1);
            put(3, 7, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(4, 5, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(5, 3, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(6, 1, (t[6] + 2 * t[7] + t[8] + 2) >> 2);
            put(4, 6, (t[7] + t[8] + 1) >> 1);
            put(5, 4, (t[7] + t[8] + 1) >> 1);
            put(6, 2, (t[7] + t[8] + 1) >> 1);
            put(7, 0, (t[7] + t[8] + 1) >> 1);
            put(4, 7, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(5, 5, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(6, 3, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(7, 1, (t[7] + 2 * t[8] + t[9] + 2) >> 2);
            put(5, 6, (t[8] + t[9] + 1) >> 1);
            put(6, 4, (t[8] + t[9] + 1) >> 1);
            put(7, 2, (t[8] + t[9] + 1) >> 1);
            put(5, 7, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(6, 5, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(7, 3, (t[8] + 2 * t[9] + t[10] + 2) >> 2);
            put(6, 6, (t[9] + t[10] + 1) >> 1);
            put(7, 4, (t[9] + t[10] + 1) >> 1);
            put(6, 7, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(7, 5, (t[9] + 2 * t[10] + t[11] + 2) >> 2);
            put(7, 6, (t[10] + t[11] + 1) >> 1);
            put(7, 7, (t[10] + 2 * t[11] + t[12] + 2) >> 2);
        }
        8 => {
            // horizontal-up
            put(0, 0, (l[0] + l[1] + 1) >> 1);
            put(1, 0, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(0, 1, (l[1] + l[2] + 1) >> 1);
            put(2, 0, (l[1] + l[2] + 1) >> 1);
            put(1, 1, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(3, 0, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(0, 2, (l[2] + l[3] + 1) >> 1);
            put(2, 1, (l[2] + l[3] + 1) >> 1);
            put(4, 0, (l[2] + l[3] + 1) >> 1);
            put(1, 2, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
            put(3, 1, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
            put(5, 0, (l[2] + 2 * l[3] + l[4] + 2) >> 2);
            put(0, 3, (l[3] + l[4] + 1) >> 1);
            put(2, 2, (l[3] + l[4] + 1) >> 1);
            put(4, 1, (l[3] + l[4] + 1) >> 1);
            put(6, 0, (l[3] + l[4] + 1) >> 1);
            put(1, 3, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
            put(3, 2, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
            put(5, 1, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
            put(7, 0, (l[3] + 2 * l[4] + l[5] + 2) >> 2);
            put(0, 4, (l[4] + l[5] + 1) >> 1);
            put(2, 3, (l[4] + l[5] + 1) >> 1);
            put(4, 2, (l[4] + l[5] + 1) >> 1);
            put(6, 1, (l[4] + l[5] + 1) >> 1);
            put(1, 4, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
            put(3, 3, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
            put(5, 2, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
            put(7, 1, (l[4] + 2 * l[5] + l[6] + 2) >> 2);
            put(0, 5, (l[5] + l[6] + 1) >> 1);
            put(2, 4, (l[5] + l[6] + 1) >> 1);
            put(4, 3, (l[5] + l[6] + 1) >> 1);
            put(6, 2, (l[5] + l[6] + 1) >> 1);
            put(1, 5, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
            put(3, 4, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
            put(5, 3, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
            put(7, 2, (l[5] + 2 * l[6] + l[7] + 2) >> 2);
            put(0, 6, (l[6] + l[7] + 1) >> 1);
            put(2, 5, (l[6] + l[7] + 1) >> 1);
            put(4, 4, (l[6] + l[7] + 1) >> 1);
            put(6, 3, (l[6] + l[7] + 1) >> 1);
            put(1, 6, (l[6] + 3 * l[7] + 2) >> 2);
            put(3, 5, (l[6] + 3 * l[7] + 2) >> 2);
            put(5, 4, (l[6] + 3 * l[7] + 2) >> 2);
            put(7, 3, (l[6] + 3 * l[7] + 2) >> 2);
            for (x, y) in [
                (0, 7), (1, 7), (2, 6), (2, 7), (3, 6), (3, 7), (4, 5), (4, 6), (4, 7), (5, 5),
                (5, 6), (5, 7), (6, 4), (6, 5), (6, 6), (6, 7), (7, 4), (7, 5), (7, 6), (7, 7),
            ] {
                put(x, y, l[7]);
            }
        }
        9 => {
            let dc = (l.iter().sum::<i32>() + 4) >> 3;
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, dc);
                }
            }
        }
        10 => {
            let dc = (t[..8].iter().sum::<i32>() + 4) >> 3;
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, dc);
                }
            }
        }
        _ => {
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, 1 << (bd - 1));
                }
            }
        }
    }
}

// @@NEXT@@

















