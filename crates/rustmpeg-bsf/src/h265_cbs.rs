//! Local subset of the HEVC Coded Bitstream (CBS) layer
//! (`libavcodec/cbs_h265.c`, `cbs_h265.h`, `cbs_h265_syntax_template.c`,
//! `cbs_h2645.c`, `h2645_parse.c`, release/9.1) used by the `h265_metadata`
//! bitstream filter.
//!
//! `h265_metadata` runs every packet (and the extradata) through
//! `ff_cbs_read_packet()` -> `update_fragment()` -> `ff_cbs_write_packet()`.
//! The filter edits the VPS timing info / profile level and the SPS VUI,
//! conformance window and level, so this port needs the read *and* write side
//! of VPS, SPS and AUD, plus enough of PPS/slice parsing for the AUD
//! insertion (`slice_type`) and the level guessing (`tiles`).
//!
//! Ported here:
//! * `ff_h2645_packet_split` for HEVC (2-byte NAL header, `nuh_layer_id` /
//!   `nuh_temporal_id_plus1`, HEVC `get_bit_length` minimum size) and
//!   `ff_cbs_h2645_assemble_fragment` with the HEVC zero-byte rule;
//! * `cbs_h265_split_fragment` including the HVCC extradata path;
//! * the bit-level primitive readers/writers (`ff_cbs_read_unsigned`,
//!   `ff_cbs_read_ue_golomb`, ... including their exact range checks);
//! * the full VPS syntax (profile tier level, sub-layer ordering, layer sets,
//!   timing info, HRD parameters) and the full SPS syntax (profile tier
//!   level, VUI with HRD, PPS-independent fields, extensions);
//! * AUD and filler data.
//!
//! Documented limits (see `h265_metadata.rs`): PPS, SEI, slice headers,
//! end-of-sequence/stream units are carried as raw RBSP data instead of being
//! decomposed and re-serialised (PPS/slice headers are parsed just far enough
//! for the fields the filter reads).  `st_ref_pic_set`, `scaling_list_data`
//! and the SPS/VPS extension payloads are captured as raw bits and replayed
//! verbatim.  For valid streams every CBS round trip is byte-identical, so
//! the filtered output is unchanged; malformed input that C would reject may
//! pass through here.

use std::collections::HashMap;

use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::filter_units::{find_next_start_code, get_bit_length, h2645_extract_rbsp};
use crate::h264_cbs::{read_rbsp_trailing_bits, write_rbsp_trailing_bits, CbsReader, CbsWriter};

// NAL unit types (`libavcodec/hevc/hevc.h`).
pub(crate) const HEVC_NAL_TRAIL_N: u32 = 0;
pub(crate) const HEVC_NAL_BLA_W_LP: u32 = 16;
pub(crate) const HEVC_NAL_IDR_W_RADL: u32 = 19;
pub(crate) const HEVC_NAL_IDR_N_LP: u32 = 20;
pub(crate) const HEVC_NAL_CRA_NUT: u32 = 21;
pub(crate) const HEVC_NAL_RSV_VCL31: u32 = 31;
pub(crate) const HEVC_NAL_VPS: u32 = 32;
pub(crate) const HEVC_NAL_SPS: u32 = 33;
pub(crate) const HEVC_NAL_PPS: u32 = 34;
pub(crate) const HEVC_NAL_AUD: u32 = 35;
pub(crate) const HEVC_NAL_FD_NUT: u32 = 38;
pub(crate) const HEVC_NAL_SEI_PREFIX: u32 = 39;
pub(crate) const HEVC_NAL_SEI_SUFFIX: u32 = 40;

// Slice types.
pub(crate) const HEVC_SLICE_B: u8 = 0;
pub(crate) const HEVC_SLICE_P: u8 = 1;
#[allow(dead_code)]
pub(crate) const HEVC_SLICE_I: u8 = 2;

// `hevc.h` limits.
pub(crate) const HEVC_MAX_LAYERS: usize = 63;
pub(crate) const HEVC_MAX_SUB_LAYERS: usize = 7;
pub(crate) const HEVC_MAX_LAYER_SETS: usize = 1024;
pub(crate) const HEVC_MAX_DPB_SIZE: usize = 16;
pub(crate) const HEVC_MAX_REFS: usize = HEVC_MAX_DPB_SIZE;
pub(crate) const HEVC_MAX_SHORT_TERM_REF_PIC_SETS: usize = 64;
pub(crate) const HEVC_MAX_LONG_TERM_REF_PICS: usize = 32;
pub(crate) const HEVC_MAX_CPB_CNT: usize = 32;
pub(crate) const HEVC_MAX_WIDTH: u32 = 16888;
pub(crate) const HEVC_MAX_HEIGHT: u32 = 16888;
pub(crate) const HEVC_MAX_TILE_ROWS: u32 = 22;
pub(crate) const HEVC_MAX_TILE_COLUMNS: u32 = 20;

// ---------------------------------------------------------------------------
// Raw bit capture
// ---------------------------------------------------------------------------

/// A verbatim run of bits, used for syntax regions this port does not model
/// (they are never edited, so replaying them is byte-identical to C's
/// read/write round trip).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RawBits {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl RawBits {
    /// Copies bits `[start, end)` of `data` (MSB-first, no padding).
    pub(crate) fn capture(data: &[u8], start: i32, end: i32) -> Self {
        let total = (data.len() * 8) as i32;
        let start = start.clamp(0, total) as usize;
        let end = end.clamp(0, total) as usize;
        let bit_len = end.saturating_sub(start);
        let mut bytes = vec![0u8; bit_len.div_ceil(8)];
        for i in 0..bit_len {
            let src = start + i;
            let bit = (data[src / 8] >> (7 - src % 8)) & 1;
            if bit != 0 {
                bytes[i / 8] |= 1 << (7 - i % 8);
            }
        }
        Self { bytes, bit_len }
    }

    fn bit(&self, i: usize) -> u32 {
        u32::from((self.bytes[i / 8] >> (7 - i % 8)) & 1)
    }

    /// Replays the bits into a CBS writer.
    pub(crate) fn write(&self, w: &mut CbsWriter) {
        let mut i = 0;
        while i < self.bit_len {
            let n = (self.bit_len - i).min(8);
            let mut v = 0u32;
            for k in 0..n {
                v = (v << 1) | self.bit(k + i);
            }
            w.put_bits(n as i32, v);
            i += n;
        }
    }
}

// ---------------------------------------------------------------------------
// NAL unit splitting / assembly
// ---------------------------------------------------------------------------

/// One NAL unit of the fragment: type/layer/temporal id from the 2-byte HEVC
/// header, `data` = RBSP bytes (header included, emulation prevention
/// removed, trailing zeroes trimmed).
#[derive(Clone, Debug)]
pub(crate) struct HevcNalUnit {
    pub(crate) type_: u32,
    pub(crate) layer_id: u8,
    pub(crate) temporal_id_plus1: u8,
    pub(crate) data: Vec<u8>,
}

/// `ff_h2645_packet_split` for HEVC (Annex B or length-prefixed).
pub(crate) fn hevc_packet_split(
    data: &[u8],
    nal_length_size: usize,
    mp4: bool,
) -> Result<Vec<HevcNalUnit>, i32> {
    let length = data.len();
    let next_avc_limit = if mp4 { 0usize } else { length };
    let mut next_avc = next_avc_limit;
    let mut pos = 0usize;
    let mut units: Vec<HevcNalUnit> = Vec::new();

    while pos + 4 <= length {
        let extract_length;
        let mut skip_trailing_zeros = true;

        if pos == next_avc {
            // get_nalsize: `if (*buf_index >= buf_size - nal_length_size)`
            if pos + nal_length_size > length {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut n = 0u32;
            for k in 0..nal_length_size {
                n = (n << 8) | u32::from(data[pos + k]);
            }
            pos += nal_length_size;
            let n = n as i32;
            // `if (nalsize <= 0 || nalsize > buf_size - *buf_index)`
            if n <= 0 || n as usize > length - pos {
                return Err(AVERROR_INVALIDDATA);
            }
            next_avc = pos + n as usize;
            extract_length = n as usize;
        } else {
            // search start code
            let buf_index = find_next_start_code(data, pos, next_avc);
            pos = if buf_index < 0 {
                // C: bytestream2_skip with a wrapped negative size.
                length
            } else {
                pos + buf_index as usize
            };
            if pos >= length {
                if !units.is_empty() {
                    // No more start codes: discarded irrelevant bytes at the
                    // end of the packet.
                    return Ok(units);
                }
                // "No start code is found."
                return Err(AVERROR_INVALIDDATA);
            }
            if pos >= next_avc {
                // skip to the start of the next NAL
                if pos > next_avc {
                    // C: bytestream2_skip with a wrapped negative size.
                    pos = length;
                }
                continue;
            }
            extract_length = (length - pos).min(next_avc - pos);
        }

        let src = &data[pos..pos + extract_length.min(length - pos)];
        let (nal_data, consumed) = h2645_extract_rbsp(src, extract_length, true);
        pos += consumed;

        // see commit 3566042a0
        if length - pos >= 4 && crate::rb32(&data[pos..]) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        // min_size = 1 + (codec_id == AV_CODEC_ID_HEVC)
        let size_bits = get_bit_length(&nal_data, 2, skip_trailing_zeros);
        // C: if (nal->size <= 0 || nal->size_bits <= 0) continue;
        if nal_data.is_empty() || size_bits <= 0 {
            continue;
        }

        // hevc_parse_nal_header: forbidden_zero_bit, 6/6/3 bits.  Reads past
        // size_bits are zero-filled by the GetBitContext.
        let b0 = nal_data[0];
        let b1 = nal_data.get(1).copied().unwrap_or(0);
        if b0 >> 7 != 0 {
            continue;
        }
        let type_ = u32::from((b0 >> 1) & 0x3f);
        let layer_id = ((b0 & 1) << 5) | (b1 >> 3);
        let temporal_id_plus1 = b1 & 7;
        if temporal_id_plus1 == 0 || layer_id == 63 {
            // temporal_id < 0 is an error; nuh_layer_id 63 is skipped.
            continue;
        }

        // ff_cbs_h2645_fragment_add_nals: remove trailing zeroes.
        let mut size = nal_data.len();
        while size > 0 && nal_data[size - 1] == 0 {
            size -= 1;
        }
        if size == 0 {
            continue;
        }
        // HEVC: units with a non-zero layer id that are not parameter sets
        // are discarded.
        if layer_id > 0 && !(HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&type_) {
            continue;
        }
        units.push(HevcNalUnit {
            type_,
            layer_id,
            temporal_id_plus1,
            data: nal_data[..size].to_vec(),
        });
    }

    Ok(units)
}

/// `ff_h2645_unit_requires_zero_byte` for HEVC.
fn hevc_unit_requires_zero_byte(type_: u32, nal_unit_index: usize) -> bool {
    // Section B.2.2 in H.265.
    if nal_unit_index == 0 {
        return true;
    }
    type_ == HEVC_NAL_VPS || type_ == HEVC_NAL_SPS || type_ == HEVC_NAL_PPS
}

/// `ff_cbs_h2645_assemble_fragment` for HEVC.
pub(crate) fn hevc_assemble_fragment(units: &[HevcNalUnit]) -> Vec<u8> {
    let mut data: Vec<u8> = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        if hevc_unit_requires_zero_byte(unit.type_, i) {
            // zero_byte
            data.push(0);
        }
        // start_code_prefix_one_3bytes
        data.extend_from_slice(&[0, 0, 1]);

        let mut zero_run = 0;
        for &b in &unit.data {
            if zero_run < 2 {
                if b == 0 {
                    zero_run += 1;
                } else {
                    zero_run = 0;
                }
            } else {
                if (b & !3) == 0 {
                    // emulation_prevention_three_byte
                    data.push(3);
                }
                zero_run = usize::from(b == 0);
            }
            data.push(b);
        }
    }
    data
}

/// `cbs_h265_split_fragment` for HVCC extradata: walks the parameter set
/// arrays and splits each one (2-byte length prefixes), setting
/// `mp4 = 1` and `nal_length_size` for the following packets.
pub(crate) fn split_hvcc_extradata(
    data: &[u8],
    mp4: &mut bool,
    nal_length_size: &mut usize,
) -> Result<Vec<HevcNalUnit>, i32> {
    use crate::ByteReader;

    *mp4 = true;
    let mut gb = ByteReader::new(data);
    if gb.bytes_left() < 23 {
        return Err(AVERROR_INVALIDDATA);
    }
    let version = gb.get_byte();
    if version != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip(20);
    *nal_length_size = (gb.get_byte() & 3) as usize + 1;

    let nb_arrays = gb.get_byte();
    let mut units = Vec::new();
    for _ in 0..nb_arrays {
        let _nal_unit_type = gb.get_byte() & 0x3f;
        let nb_nals = gb.get_be16();

        // The C code first scans the array (checked bytestream reads clamp
        // at the end), then splits the array bytes.
        let start = gb.tell();
        for _ in 0..nb_nals {
            if gb.bytes_left() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = gb.get_be16() as usize;
            if gb.bytes_left() < size as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip(size);
        }
        let end = gb.tell();
        units.extend(hevc_packet_split(&data[start..end], 2, true)?);
    }
    Ok(units)
}

// ---------------------------------------------------------------------------
// NAL unit header
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct H265RawNalUnitHeader {
    pub nal_unit_type: u8,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

/// `nal_unit_header()` read; `expected_nal_unit_type < 0` means `ub(6)`.
fn read_nal_unit_header(
    r: &mut CbsReader,
    h: &mut H265RawNalUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    r.fixed(1, 0)?; // forbidden_zero_bit
    if expected_nal_unit_type >= 0 {
        let v = expected_nal_unit_type as u32;
        h.nal_unit_type = r.u(6, v, v)? as u8;
    } else {
        h.nal_unit_type = r.ub(6)? as u8;
    }
    h.nuh_layer_id = r.u(6, 0, 62)? as u8;
    h.nuh_temporal_id_plus1 = r.u(3, 1, 7)? as u8;
    Ok(())
}

fn write_nal_unit_header(
    w: &mut CbsWriter,
    h: &H265RawNalUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    w.fixed(1, 0)?; // forbidden_zero_bit
    if expected_nal_unit_type >= 0 {
        let v = expected_nal_unit_type as u32;
        w.u(6, u32::from(h.nal_unit_type), v, v)?;
    } else {
        w.ub(6, u32::from(h.nal_unit_type))?;
    }
    w.u(6, u32::from(h.nuh_layer_id), 0, 62)?;
    w.u(3, u32::from(h.nuh_temporal_id_plus1), 1, 7)?;
    Ok(())
}

/// `infer()` on the write side.
fn infer<T: PartialEq>(current: T, expected: T) -> Result<(), i32> {
    if current != expected {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Profile tier level
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct H265RawProfileTierLevel {
    pub general_profile_space: u8,
    pub general_tier_flag: u8,
    pub general_profile_idc: u8,
    pub general_profile_compatibility_flag: [u8; 32],

    pub general_progressive_source_flag: u8,
    pub general_interlaced_source_flag: u8,
    pub general_non_packed_constraint_flag: u8,
    pub general_frame_only_constraint_flag: u8,

    pub general_max_12bit_constraint_flag: u8,
    pub general_max_10bit_constraint_flag: u8,
    pub general_max_8bit_constraint_flag: u8,
    pub general_max_422chroma_constraint_flag: u8,
    pub general_max_420chroma_constraint_flag: u8,
    pub general_max_monochrome_constraint_flag: u8,
    pub general_intra_constraint_flag: u8,
    pub general_one_picture_only_constraint_flag: u8,
    pub general_lower_bit_rate_constraint_flag: u8,
    pub general_max_14bit_constraint_flag: u8,

    pub general_inbld_flag: u8,

    pub general_level_idc: u8,

    pub sub_layer_profile_present_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_level_present_flag: [u8; HEVC_MAX_SUB_LAYERS],

    pub sub_layer_profile_space: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_tier_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_profile_idc: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_profile_compatibility_flag: [[u8; 32]; HEVC_MAX_SUB_LAYERS],

    pub sub_layer_progressive_source_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_interlaced_source_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_non_packed_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_frame_only_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],

    pub sub_layer_max_12bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_max_10bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_max_8bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_max_422chroma_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_max_420chroma_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_max_monochrome_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_intra_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_one_picture_only_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_lower_bit_rate_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub sub_layer_max_14bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS],

    pub sub_layer_inbld_flag: [u8; HEVC_MAX_SUB_LAYERS],

    pub sub_layer_level_idc: [u8; HEVC_MAX_SUB_LAYERS],
}

impl Default for H265RawProfileTierLevel {
    fn default() -> Self {
        Self {
            general_profile_space: 0,
            general_tier_flag: 0,
            general_profile_idc: 0,
            general_profile_compatibility_flag: [0; 32],
            general_progressive_source_flag: 0,
            general_interlaced_source_flag: 0,
            general_non_packed_constraint_flag: 0,
            general_frame_only_constraint_flag: 0,
            general_max_12bit_constraint_flag: 0,
            general_max_10bit_constraint_flag: 0,
            general_max_8bit_constraint_flag: 0,
            general_max_422chroma_constraint_flag: 0,
            general_max_420chroma_constraint_flag: 0,
            general_max_monochrome_constraint_flag: 0,
            general_intra_constraint_flag: 0,
            general_one_picture_only_constraint_flag: 0,
            general_lower_bit_rate_constraint_flag: 0,
            general_max_14bit_constraint_flag: 0,
            general_inbld_flag: 0,
            general_level_idc: 0,
            sub_layer_profile_present_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_level_present_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_profile_space: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_tier_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_profile_idc: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_profile_compatibility_flag: [[0; 32]; HEVC_MAX_SUB_LAYERS],
            sub_layer_progressive_source_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_interlaced_source_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_non_packed_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_frame_only_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_max_12bit_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_max_10bit_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_max_8bit_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_max_422chroma_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_max_420chroma_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_max_monochrome_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_intra_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_one_picture_only_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_lower_bit_rate_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_max_14bit_constraint_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_inbld_flag: [0; HEVC_MAX_SUB_LAYERS],
            sub_layer_level_idc: [0; HEVC_MAX_SUB_LAYERS],
        }
    }
}

fn profile_compatible(p: &H265RawProfileTierLevel, x: usize) -> bool {
    p.general_profile_idc as usize == x || p.general_profile_compatibility_flag[x] != 0
}

fn sub_layer_profile_compatible(p: &H265RawProfileTierLevel, i: usize, x: usize) -> bool {
    p.sub_layer_profile_idc[i] as usize == x || p.sub_layer_profile_compatibility_flag[i][x] != 0
}

/// `profile_tier_level()` read.
fn read_profile_tier_level(
    r: &mut CbsReader,
    p: &mut H265RawProfileTierLevel,
    profile_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if profile_present_flag {
        p.general_profile_space = r.u(2, 0, 0)? as u8;
        p.general_tier_flag = r.flag()?;
        p.general_profile_idc = r.ub(5)? as u8;

        for j in 0..32 {
            p.general_profile_compatibility_flag[j] = r.flag()?;
        }

        p.general_progressive_source_flag = r.flag()?;
        p.general_interlaced_source_flag = r.flag()?;
        p.general_non_packed_constraint_flag = r.flag()?;
        p.general_frame_only_constraint_flag = r.flag()?;

        if (4..=11).any(|x| profile_compatible(p, x)) {
            p.general_max_12bit_constraint_flag = r.flag()?;
            p.general_max_10bit_constraint_flag = r.flag()?;
            p.general_max_8bit_constraint_flag = r.flag()?;
            p.general_max_422chroma_constraint_flag = r.flag()?;
            p.general_max_420chroma_constraint_flag = r.flag()?;
            p.general_max_monochrome_constraint_flag = r.flag()?;
            p.general_intra_constraint_flag = r.flag()?;
            p.general_one_picture_only_constraint_flag = r.flag()?;
            p.general_lower_bit_rate_constraint_flag = r.flag()?;

            if [5, 9, 10, 11].iter().any(|&x| profile_compatible(p, x)) {
                p.general_max_14bit_constraint_flag = r.flag()?;
                r.fixed(24, 0)?;
                r.fixed(9, 0)?;
            } else {
                r.fixed(24, 0)?;
                r.fixed(10, 0)?;
            }
        } else if profile_compatible(p, 2) {
            r.fixed(7, 0)?;
            p.general_one_picture_only_constraint_flag = r.flag()?;
            r.fixed(24, 0)?;
            r.fixed(11, 0)?;
        } else {
            r.fixed(24, 0)?;
            r.fixed(19, 0)?;
        }

        if [1, 2, 3, 4, 5, 9, 11]
            .iter()
            .any(|&x| profile_compatible(p, x))
        {
            p.general_inbld_flag = r.flag()?;
        } else {
            r.fixed(1, 0)?;
        }
    }

    p.general_level_idc = r.ub(8)? as u8;

    for i in 0..max_num_sub_layers_minus1 as usize {
        p.sub_layer_profile_present_flag[i] = r.flag()?;
        p.sub_layer_level_present_flag[i] = r.flag()?;
    }

    if max_num_sub_layers_minus1 > 0 {
        for _ in max_num_sub_layers_minus1..8 {
            r.fixed(2, 0)?;
        }
    }

    for i in 0..max_num_sub_layers_minus1 as usize {
        if p.sub_layer_profile_present_flag[i] != 0 {
            p.sub_layer_profile_space[i] = r.u(2, 0, 0)? as u8;
            p.sub_layer_tier_flag[i] = r.flag()?;
            p.sub_layer_profile_idc[i] = r.ub(5)? as u8;

            for j in 0..32 {
                p.sub_layer_profile_compatibility_flag[i][j] = r.flag()?;
            }

            p.sub_layer_progressive_source_flag[i] = r.flag()?;
            p.sub_layer_interlaced_source_flag[i] = r.flag()?;
            p.sub_layer_non_packed_constraint_flag[i] = r.flag()?;
            p.sub_layer_frame_only_constraint_flag[i] = r.flag()?;

            if (4..=11).any(|x| sub_layer_profile_compatible(p, i, x)) {
                p.sub_layer_max_12bit_constraint_flag[i] = r.flag()?;
                p.sub_layer_max_10bit_constraint_flag[i] = r.flag()?;
                p.sub_layer_max_8bit_constraint_flag[i] = r.flag()?;
                p.sub_layer_max_422chroma_constraint_flag[i] = r.flag()?;
                p.sub_layer_max_420chroma_constraint_flag[i] = r.flag()?;
                p.sub_layer_max_monochrome_constraint_flag[i] = r.flag()?;
                p.sub_layer_intra_constraint_flag[i] = r.flag()?;
                p.sub_layer_one_picture_only_constraint_flag[i] = r.flag()?;
                p.sub_layer_lower_bit_rate_constraint_flag[i] = r.flag()?;

                if [5, 9, 10, 11]
                    .iter()
                    .any(|&x| sub_layer_profile_compatible(p, i, x))
                {
                    p.sub_layer_max_14bit_constraint_flag[i] = r.flag()?;
                    r.fixed(24, 0)?;
                    r.fixed(9, 0)?;
                } else {
                    r.fixed(24, 0)?;
                    r.fixed(10, 0)?;
                }
            } else if sub_layer_profile_compatible(p, i, 2) {
                r.fixed(7, 0)?;
                p.sub_layer_one_picture_only_constraint_flag[i] = r.flag()?;
                r.fixed(24, 0)?;
                r.fixed(11, 0)?;
            } else {
                r.fixed(24, 0)?;
                r.fixed(19, 0)?;
            }

            if [1, 2, 3, 4, 5, 9, 11]
                .iter()
                .any(|&x| sub_layer_profile_compatible(p, i, x))
            {
                p.sub_layer_inbld_flag[i] = r.flag()?;
            } else {
                r.fixed(1, 0)?;
            }
        }
        if p.sub_layer_level_present_flag[i] != 0 {
            p.sub_layer_level_idc[i] = r.ub(8)? as u8;
        }
    }

    Ok(())
}

/// `profile_tier_level()` write.
fn write_profile_tier_level(
    w: &mut CbsWriter,
    p: &H265RawProfileTierLevel,
    profile_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if profile_present_flag {
        w.u(2, u32::from(p.general_profile_space), 0, 0)?;
        w.flag(p.general_tier_flag)?;
        w.ub(5, u32::from(p.general_profile_idc))?;

        for j in 0..32 {
            w.flag(p.general_profile_compatibility_flag[j])?;
        }

        w.flag(p.general_progressive_source_flag)?;
        w.flag(p.general_interlaced_source_flag)?;
        w.flag(p.general_non_packed_constraint_flag)?;
        w.flag(p.general_frame_only_constraint_flag)?;

        if (4..=11).any(|x| profile_compatible(p, x)) {
            w.flag(p.general_max_12bit_constraint_flag)?;
            w.flag(p.general_max_10bit_constraint_flag)?;
            w.flag(p.general_max_8bit_constraint_flag)?;
            w.flag(p.general_max_422chroma_constraint_flag)?;
            w.flag(p.general_max_420chroma_constraint_flag)?;
            w.flag(p.general_max_monochrome_constraint_flag)?;
            w.flag(p.general_intra_constraint_flag)?;
            w.flag(p.general_one_picture_only_constraint_flag)?;
            w.flag(p.general_lower_bit_rate_constraint_flag)?;

            if [5, 9, 10, 11].iter().any(|&x| profile_compatible(p, x)) {
                w.flag(p.general_max_14bit_constraint_flag)?;
                w.fixed(24, 0)?;
                w.fixed(9, 0)?;
            } else {
                w.fixed(24, 0)?;
                w.fixed(10, 0)?;
            }
        } else if profile_compatible(p, 2) {
            w.fixed(7, 0)?;
            w.flag(p.general_one_picture_only_constraint_flag)?;
            w.fixed(24, 0)?;
            w.fixed(11, 0)?;
        } else {
            w.fixed(24, 0)?;
            w.fixed(19, 0)?;
        }

        if [1, 2, 3, 4, 5, 9, 11]
            .iter()
            .any(|&x| profile_compatible(p, x))
        {
            w.flag(p.general_inbld_flag)?;
        } else {
            w.fixed(1, 0)?;
        }
    }

    w.ub(8, u32::from(p.general_level_idc))?;

    for i in 0..max_num_sub_layers_minus1 as usize {
        w.flag(p.sub_layer_profile_present_flag[i])?;
        w.flag(p.sub_layer_level_present_flag[i])?;
    }

    if max_num_sub_layers_minus1 > 0 {
        for _ in max_num_sub_layers_minus1..8 {
            w.fixed(2, 0)?;
        }
    }

    for i in 0..max_num_sub_layers_minus1 as usize {
        if p.sub_layer_profile_present_flag[i] != 0 {
            w.u(2, u32::from(p.sub_layer_profile_space[i]), 0, 0)?;
            w.flag(p.sub_layer_tier_flag[i])?;
            w.ub(5, u32::from(p.sub_layer_profile_idc[i]))?;

            for j in 0..32 {
                w.flag(p.sub_layer_profile_compatibility_flag[i][j])?;
            }

            w.flag(p.sub_layer_progressive_source_flag[i])?;
            w.flag(p.sub_layer_interlaced_source_flag[i])?;
            w.flag(p.sub_layer_non_packed_constraint_flag[i])?;
            w.flag(p.sub_layer_frame_only_constraint_flag[i])?;

            if (4..=11).any(|x| sub_layer_profile_compatible(p, i, x)) {
                w.flag(p.sub_layer_max_12bit_constraint_flag[i])?;
                w.flag(p.sub_layer_max_10bit_constraint_flag[i])?;
                w.flag(p.sub_layer_max_8bit_constraint_flag[i])?;
                w.flag(p.sub_layer_max_422chroma_constraint_flag[i])?;
                w.flag(p.sub_layer_max_420chroma_constraint_flag[i])?;
                w.flag(p.sub_layer_max_monochrome_constraint_flag[i])?;
                w.flag(p.sub_layer_intra_constraint_flag[i])?;
                w.flag(p.sub_layer_one_picture_only_constraint_flag[i])?;
                w.flag(p.sub_layer_lower_bit_rate_constraint_flag[i])?;

                if [5, 9, 10, 11]
                    .iter()
                    .any(|&x| sub_layer_profile_compatible(p, i, x))
                {
                    w.flag(p.sub_layer_max_14bit_constraint_flag[i])?;
                    w.fixed(24, 0)?;
                    w.fixed(9, 0)?;
                } else {
                    w.fixed(24, 0)?;
                    w.fixed(10, 0)?;
                }
            } else if sub_layer_profile_compatible(p, i, 2) {
                w.fixed(7, 0)?;
                w.flag(p.sub_layer_one_picture_only_constraint_flag[i])?;
                w.fixed(24, 0)?;
                w.fixed(11, 0)?;
            } else {
                w.fixed(24, 0)?;
                w.fixed(19, 0)?;
            }

            if [1, 2, 3, 4, 5, 9, 11]
                .iter()
                .any(|&x| sub_layer_profile_compatible(p, i, x))
            {
                w.flag(p.sub_layer_inbld_flag[i])?;
            } else {
                w.fixed(1, 0)?;
            }
        }
        if p.sub_layer_level_present_flag[i] != 0 {
            w.ub(8, u32::from(p.sub_layer_level_idc[i]))?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// HRD parameters
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct H265RawSubLayerHrd {
    pub bit_rate_value_minus1: [u32; HEVC_MAX_CPB_CNT],
    pub cpb_size_value_minus1: [u32; HEVC_MAX_CPB_CNT],
    pub cpb_size_du_value_minus1: [u32; HEVC_MAX_CPB_CNT],
    pub bit_rate_du_value_minus1: [u32; HEVC_MAX_CPB_CNT],
    pub cbr_flag: [u8; HEVC_MAX_CPB_CNT],
}

#[derive(Clone, Debug)]
pub(crate) struct H265RawHrdParameters {
    pub nal_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters_present_flag: u8,

    pub sub_pic_hrd_params_present_flag: u8,
    pub tick_divisor_minus2: u8,
    pub du_cpb_removal_delay_increment_length_minus1: u8,
    pub sub_pic_cpb_params_in_pic_timing_sei_flag: u8,
    pub dpb_output_delay_du_length_minus1: u8,

    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub cpb_size_du_scale: u8,

    pub initial_cpb_removal_delay_length_minus1: u8,
    pub au_cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,

    pub fixed_pic_rate_general_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub fixed_pic_rate_within_cvs_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub elemental_duration_in_tc_minus1: [u16; HEVC_MAX_SUB_LAYERS],
    pub low_delay_hrd_flag: [u8; HEVC_MAX_SUB_LAYERS],
    pub cpb_cnt_minus1: [u8; HEVC_MAX_SUB_LAYERS],
    pub nal_sub_layer_hrd_parameters: [H265RawSubLayerHrd; HEVC_MAX_SUB_LAYERS],
    pub vcl_sub_layer_hrd_parameters: [H265RawSubLayerHrd; HEVC_MAX_SUB_LAYERS],
}

impl Default for H265RawHrdParameters {
    fn default() -> Self {
        Self {
            nal_hrd_parameters_present_flag: 0,
            vcl_hrd_parameters_present_flag: 0,
            sub_pic_hrd_params_present_flag: 0,
            tick_divisor_minus2: 0,
            du_cpb_removal_delay_increment_length_minus1: 0,
            sub_pic_cpb_params_in_pic_timing_sei_flag: 0,
            dpb_output_delay_du_length_minus1: 0,
            bit_rate_scale: 0,
            cpb_size_scale: 0,
            cpb_size_du_scale: 0,
            initial_cpb_removal_delay_length_minus1: 0,
            au_cpb_removal_delay_length_minus1: 0,
            dpb_output_delay_length_minus1: 0,
            fixed_pic_rate_general_flag: [0; HEVC_MAX_SUB_LAYERS],
            fixed_pic_rate_within_cvs_flag: [0; HEVC_MAX_SUB_LAYERS],
            elemental_duration_in_tc_minus1: [0; HEVC_MAX_SUB_LAYERS],
            low_delay_hrd_flag: [0; HEVC_MAX_SUB_LAYERS],
            cpb_cnt_minus1: [0; HEVC_MAX_SUB_LAYERS],
            nal_sub_layer_hrd_parameters: std::array::from_fn(|_| Default::default()),
            vcl_sub_layer_hrd_parameters: std::array::from_fn(|_| Default::default()),
        }
    }
}

fn read_sub_layer_hrd_parameters(
    r: &mut CbsReader,
    current: &mut H265RawSubLayerHrd,
    sub_pic_hrd_params_present_flag: u8,
    cpb_cnt_minus1: u8,
) -> Result<(), i32> {
    for i in 0..=cpb_cnt_minus1 as usize {
        current.bit_rate_value_minus1[i] = r.ue(0, u32::MAX - 1)?;
        current.cpb_size_value_minus1[i] = r.ue(0, u32::MAX - 1)?;
        if sub_pic_hrd_params_present_flag != 0 {
            current.cpb_size_du_value_minus1[i] = r.ue(0, u32::MAX - 1)?;
            current.bit_rate_du_value_minus1[i] = r.ue(0, u32::MAX - 1)?;
        }
        current.cbr_flag[i] = r.flag()?;
    }
    Ok(())
}

fn write_sub_layer_hrd_parameters(
    w: &mut CbsWriter,
    current: &H265RawSubLayerHrd,
    sub_pic_hrd_params_present_flag: u8,
    cpb_cnt_minus1: u8,
) -> Result<(), i32> {
    for i in 0..=cpb_cnt_minus1 as usize {
        w.ue(current.bit_rate_value_minus1[i], 0, u32::MAX - 1)?;
        w.ue(current.cpb_size_value_minus1[i], 0, u32::MAX - 1)?;
        if sub_pic_hrd_params_present_flag != 0 {
            w.ue(current.cpb_size_du_value_minus1[i], 0, u32::MAX - 1)?;
            w.ue(current.bit_rate_du_value_minus1[i], 0, u32::MAX - 1)?;
        }
        w.flag(current.cbr_flag[i])?;
    }
    Ok(())
}

fn read_hrd_parameters(
    r: &mut CbsReader,
    current: &mut H265RawHrdParameters,
    common_inf_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if common_inf_present_flag {
        current.nal_hrd_parameters_present_flag = r.flag()?;
        current.vcl_hrd_parameters_present_flag = r.flag()?;

        if current.nal_hrd_parameters_present_flag != 0
            || current.vcl_hrd_parameters_present_flag != 0
        {
            current.sub_pic_hrd_params_present_flag = r.flag()?;
            if current.sub_pic_hrd_params_present_flag != 0 {
                current.tick_divisor_minus2 = r.ub(8)? as u8;
                current.du_cpb_removal_delay_increment_length_minus1 = r.ub(5)? as u8;
                current.sub_pic_cpb_params_in_pic_timing_sei_flag = r.flag()?;
                current.dpb_output_delay_du_length_minus1 = r.ub(5)? as u8;
            }

            current.bit_rate_scale = r.ub(4)? as u8;
            current.cpb_size_scale = r.ub(4)? as u8;
            if current.sub_pic_hrd_params_present_flag != 0 {
                current.cpb_size_du_scale = r.ub(4)? as u8;
            }

            current.initial_cpb_removal_delay_length_minus1 = r.ub(5)? as u8;
            current.au_cpb_removal_delay_length_minus1 = r.ub(5)? as u8;
            current.dpb_output_delay_length_minus1 = r.ub(5)? as u8;
        } else {
            current.sub_pic_hrd_params_present_flag = 0;
            current.initial_cpb_removal_delay_length_minus1 = 23;
            current.au_cpb_removal_delay_length_minus1 = 23;
            current.dpb_output_delay_length_minus1 = 23;
        }
    }

    for i in 0..=max_num_sub_layers_minus1 as usize {
        current.fixed_pic_rate_general_flag[i] = r.flag()?;

        if current.fixed_pic_rate_general_flag[i] == 0 {
            current.fixed_pic_rate_within_cvs_flag[i] = r.flag()?;
        } else {
            current.fixed_pic_rate_within_cvs_flag[i] = 1;
        }

        if current.fixed_pic_rate_within_cvs_flag[i] != 0 {
            current.elemental_duration_in_tc_minus1[i] = r.ue(0, 2047)? as u16;
            current.low_delay_hrd_flag[i] = 0;
        } else {
            current.low_delay_hrd_flag[i] = r.flag()?;
        }

        if current.low_delay_hrd_flag[i] == 0 {
            current.cpb_cnt_minus1[i] = r.ue(0, 31)? as u8;
        } else {
            current.cpb_cnt_minus1[i] = 0;
        }

        let sub_pic = current.sub_pic_hrd_params_present_flag;
        let cpb_cnt = current.cpb_cnt_minus1[i];
        if current.nal_hrd_parameters_present_flag != 0 {
            read_sub_layer_hrd_parameters(
                r,
                &mut current.nal_sub_layer_hrd_parameters[i],
                sub_pic,
                cpb_cnt,
            )?;
        }
        if current.vcl_hrd_parameters_present_flag != 0 {
            read_sub_layer_hrd_parameters(
                r,
                &mut current.vcl_sub_layer_hrd_parameters[i],
                sub_pic,
                cpb_cnt,
            )?;
        }
    }
    Ok(())
}

fn write_hrd_parameters(
    w: &mut CbsWriter,
    current: &H265RawHrdParameters,
    common_inf_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if common_inf_present_flag {
        w.flag(current.nal_hrd_parameters_present_flag)?;
        w.flag(current.vcl_hrd_parameters_present_flag)?;

        if current.nal_hrd_parameters_present_flag != 0
            || current.vcl_hrd_parameters_present_flag != 0
        {
            w.flag(current.sub_pic_hrd_params_present_flag)?;
            if current.sub_pic_hrd_params_present_flag != 0 {
                w.ub(8, u32::from(current.tick_divisor_minus2))?;
                w.ub(
                    5,
                    u32::from(current.du_cpb_removal_delay_increment_length_minus1),
                )?;
                w.flag(current.sub_pic_cpb_params_in_pic_timing_sei_flag)?;
                w.ub(5, u32::from(current.dpb_output_delay_du_length_minus1))?;
            }

            w.ub(4, u32::from(current.bit_rate_scale))?;
            w.ub(4, u32::from(current.cpb_size_scale))?;
            if current.sub_pic_hrd_params_present_flag != 0 {
                w.ub(4, u32::from(current.cpb_size_du_scale))?;
            }

            w.ub(
                5,
                u32::from(current.initial_cpb_removal_delay_length_minus1),
            )?;
            w.ub(5, u32::from(current.au_cpb_removal_delay_length_minus1))?;
            w.ub(5, u32::from(current.dpb_output_delay_length_minus1))?;
        } else {
            infer(current.sub_pic_hrd_params_present_flag, 0)?;
            infer(current.initial_cpb_removal_delay_length_minus1, 23)?;
            infer(current.au_cpb_removal_delay_length_minus1, 23)?;
            infer(current.dpb_output_delay_length_minus1, 23)?;
        }
    }

    for i in 0..=max_num_sub_layers_minus1 as usize {
        w.flag(current.fixed_pic_rate_general_flag[i])?;

        if current.fixed_pic_rate_general_flag[i] == 0 {
            w.flag(current.fixed_pic_rate_within_cvs_flag[i])?;
        } else {
            infer(current.fixed_pic_rate_within_cvs_flag[i], 1)?;
        }

        if current.fixed_pic_rate_within_cvs_flag[i] != 0 {
            w.ue(
                u32::from(current.elemental_duration_in_tc_minus1[i]),
                0,
                2047,
            )?;
            infer(current.low_delay_hrd_flag[i], 0)?;
        } else {
            w.flag(current.low_delay_hrd_flag[i])?;
        }

        if current.low_delay_hrd_flag[i] == 0 {
            w.ue(u32::from(current.cpb_cnt_minus1[i]), 0, 31)?;
        } else {
            infer(current.cpb_cnt_minus1[i], 0)?;
        }

        let sub_pic = current.sub_pic_hrd_params_present_flag;
        let cpb_cnt = current.cpb_cnt_minus1[i];
        if current.nal_hrd_parameters_present_flag != 0 {
            write_sub_layer_hrd_parameters(
                w,
                &current.nal_sub_layer_hrd_parameters[i],
                sub_pic,
                cpb_cnt,
            )?;
        }
        if current.vcl_hrd_parameters_present_flag != 0 {
            write_sub_layer_hrd_parameters(
                w,
                &current.vcl_sub_layer_hrd_parameters[i],
                sub_pic,
                cpb_cnt,
            )?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// VUI parameters
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct H265RawVui {
    pub aspect_ratio_info_present_flag: u8,
    pub aspect_ratio_idc: u8,
    pub sar_width: u16,
    pub sar_height: u16,

    pub overscan_info_present_flag: u8,
    pub overscan_appropriate_flag: u8,

    pub video_signal_type_present_flag: u8,
    pub video_format: u8,
    pub video_full_range_flag: u8,
    pub colour_description_present_flag: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,

    pub chroma_loc_info_present_flag: u8,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,

    pub neutral_chroma_indication_flag: u8,
    pub field_seq_flag: u8,
    pub frame_field_info_present_flag: u8,

    pub default_display_window_flag: u8,
    pub def_disp_win_left_offset: u16,
    pub def_disp_win_right_offset: u16,
    pub def_disp_win_top_offset: u16,
    pub def_disp_win_bottom_offset: u16,

    pub vui_timing_info_present_flag: u8,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub vui_poc_proportional_to_timing_flag: u8,
    pub vui_num_ticks_poc_diff_one_minus1: u32,
    pub vui_hrd_parameters_present_flag: u8,
    pub hrd_parameters: H265RawHrdParameters,

    pub bitstream_restriction_flag: u8,
    pub tiles_fixed_structure_flag: u8,
    pub motion_vectors_over_pic_boundaries_flag: u8,
    pub restricted_ref_pic_lists_flag: u8,
    pub min_spatial_segmentation_idc: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
}

fn read_vui_parameters(
    r: &mut CbsReader,
    v: &mut H265RawVui,
    max_sub_layers_minus1: u8,
) -> Result<(), i32> {
    v.aspect_ratio_info_present_flag = r.flag()?;
    if v.aspect_ratio_info_present_flag != 0 {
        v.aspect_ratio_idc = r.ub(8)? as u8;
        if v.aspect_ratio_idc == 255 {
            v.sar_width = r.ub(16)? as u16;
            v.sar_height = r.ub(16)? as u16;
        }
    } else {
        v.aspect_ratio_idc = 0;
    }

    v.overscan_info_present_flag = r.flag()?;
    if v.overscan_info_present_flag != 0 {
        v.overscan_appropriate_flag = r.flag()?;
    }

    v.video_signal_type_present_flag = r.flag()?;
    if v.video_signal_type_present_flag != 0 {
        v.video_format = r.ub(3)? as u8;
        v.video_full_range_flag = r.flag()?;
        v.colour_description_present_flag = r.flag()?;
        if v.colour_description_present_flag != 0 {
            v.colour_primaries = r.ub(8)? as u8;
            v.transfer_characteristics = r.ub(8)? as u8;
            v.matrix_coefficients = r.ub(8)? as u8;
        } else {
            v.colour_primaries = 2;
            v.transfer_characteristics = 2;
            v.matrix_coefficients = 2;
        }
    } else {
        v.video_format = 5;
        v.video_full_range_flag = 0;
        v.colour_primaries = 2;
        v.transfer_characteristics = 2;
        v.matrix_coefficients = 2;
    }

    v.chroma_loc_info_present_flag = r.flag()?;
    if v.chroma_loc_info_present_flag != 0 {
        v.chroma_sample_loc_type_top_field = r.ue(0, 5)? as u8;
        v.chroma_sample_loc_type_bottom_field = r.ue(0, 5)? as u8;
    } else {
        v.chroma_sample_loc_type_top_field = 0;
        v.chroma_sample_loc_type_bottom_field = 0;
    }

    v.neutral_chroma_indication_flag = r.flag()?;
    v.field_seq_flag = r.flag()?;
    v.frame_field_info_present_flag = r.flag()?;

    v.default_display_window_flag = r.flag()?;
    if v.default_display_window_flag != 0 {
        v.def_disp_win_left_offset = r.ue(0, 16384)? as u16;
        v.def_disp_win_right_offset = r.ue(0, 16384)? as u16;
        v.def_disp_win_top_offset = r.ue(0, 16384)? as u16;
        v.def_disp_win_bottom_offset = r.ue(0, 16384)? as u16;
    }

    v.vui_timing_info_present_flag = r.flag()?;
    if v.vui_timing_info_present_flag != 0 {
        v.vui_num_units_in_tick = r.u(32, 1, u32::MAX)?;
        v.vui_time_scale = r.u(32, 1, u32::MAX)?;
        v.vui_poc_proportional_to_timing_flag = r.flag()?;
        if v.vui_poc_proportional_to_timing_flag != 0 {
            v.vui_num_ticks_poc_diff_one_minus1 = r.ue(0, u32::MAX - 1)?;
        }

        v.vui_hrd_parameters_present_flag = r.flag()?;
        if v.vui_hrd_parameters_present_flag != 0 {
            read_hrd_parameters(r, &mut v.hrd_parameters, true, max_sub_layers_minus1)?;
        }
    }

    v.bitstream_restriction_flag = r.flag()?;
    if v.bitstream_restriction_flag != 0 {
        v.tiles_fixed_structure_flag = r.flag()?;
        v.motion_vectors_over_pic_boundaries_flag = r.flag()?;
        v.restricted_ref_pic_lists_flag = r.flag()?;
        v.min_spatial_segmentation_idc = r.ue(0, 4095)? as u16;
        v.max_bytes_per_pic_denom = r.ue(0, 16)? as u8;
        v.max_bits_per_min_cu_denom = r.ue(0, 16)? as u8;
        v.log2_max_mv_length_horizontal = r.ue(0, 16)? as u8;
        v.log2_max_mv_length_vertical = r.ue(0, 16)? as u8;
    } else {
        v.tiles_fixed_structure_flag = 0;
        v.motion_vectors_over_pic_boundaries_flag = 1;
        v.min_spatial_segmentation_idc = 0;
        v.max_bytes_per_pic_denom = 2;
        v.max_bits_per_min_cu_denom = 1;
        v.log2_max_mv_length_horizontal = 15;
        v.log2_max_mv_length_vertical = 15;
    }

    Ok(())
}

fn write_vui_parameters(
    w: &mut CbsWriter,
    v: &H265RawVui,
    max_sub_layers_minus1: u8,
) -> Result<(), i32> {
    w.flag(v.aspect_ratio_info_present_flag)?;
    if v.aspect_ratio_info_present_flag != 0 {
        w.ub(8, u32::from(v.aspect_ratio_idc))?;
        if v.aspect_ratio_idc == 255 {
            w.ub(16, u32::from(v.sar_width))?;
            w.ub(16, u32::from(v.sar_height))?;
        }
    } else {
        infer(v.aspect_ratio_idc, 0)?;
    }

    w.flag(v.overscan_info_present_flag)?;
    if v.overscan_info_present_flag != 0 {
        w.flag(v.overscan_appropriate_flag)?;
    }

    w.flag(v.video_signal_type_present_flag)?;
    if v.video_signal_type_present_flag != 0 {
        w.ub(3, u32::from(v.video_format))?;
        w.flag(v.video_full_range_flag)?;
        w.flag(v.colour_description_present_flag)?;
        if v.colour_description_present_flag != 0 {
            w.ub(8, u32::from(v.colour_primaries))?;
            w.ub(8, u32::from(v.transfer_characteristics))?;
            w.ub(8, u32::from(v.matrix_coefficients))?;
        } else {
            infer(v.colour_primaries, 2)?;
            infer(v.transfer_characteristics, 2)?;
            infer(v.matrix_coefficients, 2)?;
        }
    } else {
        infer(v.video_format, 5)?;
        infer(v.video_full_range_flag, 0)?;
        infer(v.colour_primaries, 2)?;
        infer(v.transfer_characteristics, 2)?;
        infer(v.matrix_coefficients, 2)?;
    }

    w.flag(v.chroma_loc_info_present_flag)?;
    if v.chroma_loc_info_present_flag != 0 {
        w.ue(u32::from(v.chroma_sample_loc_type_top_field), 0, 5)?;
        w.ue(u32::from(v.chroma_sample_loc_type_bottom_field), 0, 5)?;
    } else {
        infer(v.chroma_sample_loc_type_top_field, 0)?;
        infer(v.chroma_sample_loc_type_bottom_field, 0)?;
    }

    w.flag(v.neutral_chroma_indication_flag)?;
    w.flag(v.field_seq_flag)?;
    w.flag(v.frame_field_info_present_flag)?;

    w.flag(v.default_display_window_flag)?;
    if v.default_display_window_flag != 0 {
        w.ue(u32::from(v.def_disp_win_left_offset), 0, 16384)?;
        w.ue(u32::from(v.def_disp_win_right_offset), 0, 16384)?;
        w.ue(u32::from(v.def_disp_win_top_offset), 0, 16384)?;
        w.ue(u32::from(v.def_disp_win_bottom_offset), 0, 16384)?;
    }

    w.flag(v.vui_timing_info_present_flag)?;
    if v.vui_timing_info_present_flag != 0 {
        w.u(32, v.vui_num_units_in_tick, 1, u32::MAX)?;
        w.u(32, v.vui_time_scale, 1, u32::MAX)?;
        w.flag(v.vui_poc_proportional_to_timing_flag)?;
        if v.vui_poc_proportional_to_timing_flag != 0 {
            w.ue(v.vui_num_ticks_poc_diff_one_minus1, 0, u32::MAX - 1)?;
        }

        w.flag(v.vui_hrd_parameters_present_flag)?;
        if v.vui_hrd_parameters_present_flag != 0 {
            write_hrd_parameters(w, &v.hrd_parameters, true, max_sub_layers_minus1)?;
        }
    }

    w.flag(v.bitstream_restriction_flag)?;
    if v.bitstream_restriction_flag != 0 {
        w.flag(v.tiles_fixed_structure_flag)?;
        w.flag(v.motion_vectors_over_pic_boundaries_flag)?;
        w.flag(v.restricted_ref_pic_lists_flag)?;
        w.ue(u32::from(v.min_spatial_segmentation_idc), 0, 4095)?;
        w.ue(u32::from(v.max_bytes_per_pic_denom), 0, 16)?;
        w.ue(u32::from(v.max_bits_per_min_cu_denom), 0, 16)?;
        w.ue(u32::from(v.log2_max_mv_length_horizontal), 0, 16)?;
        w.ue(u32::from(v.log2_max_mv_length_vertical), 0, 16)?;
    } else {
        infer(v.tiles_fixed_structure_flag, 0)?;
        infer(v.motion_vectors_over_pic_boundaries_flag, 1)?;
        infer(v.min_spatial_segmentation_idc, 0)?;
        infer(v.max_bytes_per_pic_denom, 2)?;
        infer(v.max_bits_per_min_cu_denom, 1)?;
        infer(v.log2_max_mv_length_horizontal, 15)?;
        infer(v.log2_max_mv_length_vertical, 15)?;
    }

    Ok(())
}

fn read_vui_parameters_default(v: &mut H265RawVui) {
    v.aspect_ratio_idc = 0;
    v.video_format = 5;
    v.video_full_range_flag = 0;
    v.colour_primaries = 2;
    v.transfer_characteristics = 2;
    v.matrix_coefficients = 2;
    v.chroma_sample_loc_type_top_field = 0;
    v.chroma_sample_loc_type_bottom_field = 0;
    v.tiles_fixed_structure_flag = 0;
    v.motion_vectors_over_pic_boundaries_flag = 1;
    v.min_spatial_segmentation_idc = 0;
    v.max_bytes_per_pic_denom = 2;
    v.max_bits_per_min_cu_denom = 1;
    v.log2_max_mv_length_horizontal = 15;
    v.log2_max_mv_length_vertical = 15;
}

fn write_vui_parameters_default(w: &mut CbsWriter, v: &H265RawVui) -> Result<(), i32> {
    let _ = w;
    infer(v.aspect_ratio_idc, 0)?;
    infer(v.video_format, 5)?;
    infer(v.video_full_range_flag, 0)?;
    infer(v.colour_primaries, 2)?;
    infer(v.transfer_characteristics, 2)?;
    infer(v.matrix_coefficients, 2)?;
    infer(v.chroma_sample_loc_type_top_field, 0)?;
    infer(v.chroma_sample_loc_type_bottom_field, 0)?;
    infer(v.tiles_fixed_structure_flag, 0)?;
    infer(v.motion_vectors_over_pic_boundaries_flag, 1)?;
    infer(v.min_spatial_segmentation_idc, 0)?;
    infer(v.max_bytes_per_pic_denom, 2)?;
    infer(v.max_bits_per_min_cu_denom, 1)?;
    infer(v.log2_max_mv_length_horizontal, 15)?;
    infer(v.log2_max_mv_length_vertical, 15)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// VPS
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct H265RawVps {
    pub nal_unit_header: H265RawNalUnitHeader,

    pub vps_video_parameter_set_id: u8,

    pub vps_base_layer_internal_flag: u8,
    pub vps_base_layer_available_flag: u8,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: u8,

    pub profile_tier_level: H265RawProfileTierLevel,

    pub vps_sub_layer_ordering_info_present_flag: u8,
    pub vps_max_dec_pic_buffering_minus1: [u8; HEVC_MAX_SUB_LAYERS],
    pub vps_max_num_reorder_pics: [u8; HEVC_MAX_SUB_LAYERS],
    pub vps_max_latency_increase_plus1: [u32; HEVC_MAX_SUB_LAYERS],

    pub vps_max_layer_id: u8,
    pub vps_num_layer_sets_minus1: u16,
    /// `layer_id_included_flag[i][j]`, `i` in `0..=vps_num_layer_sets_minus1`,
    /// `j` in `0..=vps_max_layer_id`.
    pub layer_id_included_flag: Vec<Vec<u8>>,

    pub vps_timing_info_present_flag: u8,
    pub vps_num_units_in_tick: u32,
    pub vps_time_scale: u32,
    pub vps_poc_proportional_to_timing_flag: u8,
    pub vps_num_ticks_poc_diff_one_minus1: u32,
    pub vps_num_hrd_parameters: u16,
    pub hrd_layer_set_idx: Vec<u16>,
    pub cprms_present_flag: Vec<u8>,
    pub hrd_parameters: Vec<H265RawHrdParameters>,

    pub vps_extension_flag: u8,
    /// Extension payload + trailing bits, replayed verbatim.
    pub extension_raw: Option<RawBits>,
}

/// `vps()` read.
pub(crate) fn read_vps(r: &mut CbsReader, data: &[u8]) -> Result<H265RawVps, i32> {
    let mut v = H265RawVps::default();

    read_nal_unit_header(r, &mut v.nal_unit_header, HEVC_NAL_VPS as i32)?;

    v.vps_video_parameter_set_id = r.ub(4)? as u8;

    v.vps_base_layer_internal_flag = r.flag()?;
    v.vps_base_layer_available_flag = r.flag()?;
    v.vps_max_layers_minus1 = r.u(6, 0, HEVC_MAX_LAYERS as u32 - 1)? as u8;
    v.vps_max_sub_layers_minus1 = r.u(3, 0, HEVC_MAX_SUB_LAYERS as u32 - 1)? as u8;
    v.vps_temporal_id_nesting_flag = r.flag()?;

    if v.vps_max_sub_layers_minus1 == 0 && v.vps_temporal_id_nesting_flag != 1 {
        return Err(AVERROR_INVALIDDATA);
    }

    r.fixed(16, 0xffff)?; // vps_reserved_0xffff_16bits

    read_profile_tier_level(
        r,
        &mut v.profile_tier_level,
        true,
        v.vps_max_sub_layers_minus1,
    )?;

    v.vps_sub_layer_ordering_info_present_flag = r.flag()?;
    let start = if v.vps_sub_layer_ordering_info_present_flag != 0 {
        0
    } else {
        v.vps_max_sub_layers_minus1 as usize
    };
    for i in start..=v.vps_max_sub_layers_minus1 as usize {
        v.vps_max_dec_pic_buffering_minus1[i] = r.ue(0, HEVC_MAX_DPB_SIZE as u32 - 1)? as u8;
        v.vps_max_num_reorder_pics[i] =
            r.ue(0, u32::from(v.vps_max_dec_pic_buffering_minus1[i]))? as u8;
        v.vps_max_latency_increase_plus1[i] = r.ue(0, u32::MAX - 1)?;
    }
    if v.vps_sub_layer_ordering_info_present_flag == 0 {
        for i in 0..v.vps_max_sub_layers_minus1 as usize {
            let last = v.vps_max_sub_layers_minus1 as usize;
            v.vps_max_dec_pic_buffering_minus1[i] = v.vps_max_dec_pic_buffering_minus1[last];
            v.vps_max_num_reorder_pics[i] = v.vps_max_num_reorder_pics[last];
            v.vps_max_latency_increase_plus1[i] = v.vps_max_latency_increase_plus1[last];
        }
    }

    v.vps_max_layer_id = r.u(6, 0, HEVC_MAX_LAYERS as u32 - 1)? as u8;
    v.vps_num_layer_sets_minus1 = r.ue(0, HEVC_MAX_LAYER_SETS as u32 - 1)? as u16;
    v.layer_id_included_flag = Vec::with_capacity(v.vps_num_layer_sets_minus1 as usize + 1);
    v.layer_id_included_flag
        .push((0..=v.vps_max_layer_id).map(|j| u8::from(j == 0)).collect());
    for _i in 1..=v.vps_num_layer_sets_minus1 {
        let mut row = Vec::with_capacity(v.vps_max_layer_id as usize + 1);
        for _j in 0..=v.vps_max_layer_id {
            row.push(r.flag()?);
        }
        v.layer_id_included_flag.push(row);
    }

    v.vps_timing_info_present_flag = r.flag()?;
    if v.vps_timing_info_present_flag != 0 {
        v.vps_num_units_in_tick = r.u(32, 1, u32::MAX)?;
        v.vps_time_scale = r.u(32, 1, u32::MAX)?;
        v.vps_poc_proportional_to_timing_flag = r.flag()?;
        if v.vps_poc_proportional_to_timing_flag != 0 {
            v.vps_num_ticks_poc_diff_one_minus1 = r.ue(0, u32::MAX - 1)?;
        }
        v.vps_num_hrd_parameters = r.ue(0, u32::from(v.vps_num_layer_sets_minus1) + 1)? as u16;
        for i in 0..v.vps_num_hrd_parameters as usize {
            let min = if v.vps_base_layer_internal_flag != 0 {
                0
            } else {
                1
            };
            v.hrd_layer_set_idx
                .push(r.ue(min, u32::from(v.vps_num_layer_sets_minus1))? as u16);
            if i > 0 {
                v.cprms_present_flag.push(r.flag()?);
            } else {
                v.cprms_present_flag.push(1);
            }
            let mut hrd = H265RawHrdParameters::default();
            read_hrd_parameters(
                r,
                &mut hrd,
                v.cprms_present_flag[i] != 0,
                v.vps_max_sub_layers_minus1,
            )?;
            v.hrd_parameters.push(hrd);
        }
    }

    v.vps_extension_flag = r.flag()?;
    if v.vps_extension_flag != 0 {
        let start = r.position();
        let end = (data.len() * 8) as i32;
        v.extension_raw = Some(RawBits::capture(data, start, end));
    } else {
        read_rbsp_trailing_bits(r)?;
    }

    Ok(v)
}

/// `vps()` write.
pub(crate) fn write_vps(w: &mut CbsWriter, v: &H265RawVps) -> Result<(), i32> {
    write_nal_unit_header(w, &v.nal_unit_header, HEVC_NAL_VPS as i32)?;

    w.ub(4, u32::from(v.vps_video_parameter_set_id))?;

    w.flag(v.vps_base_layer_internal_flag)?;
    w.flag(v.vps_base_layer_available_flag)?;
    w.u(
        6,
        u32::from(v.vps_max_layers_minus1),
        0,
        HEVC_MAX_LAYERS as u32 - 1,
    )?;
    w.u(
        3,
        u32::from(v.vps_max_sub_layers_minus1),
        0,
        HEVC_MAX_SUB_LAYERS as u32 - 1,
    )?;
    w.flag(v.vps_temporal_id_nesting_flag)?;

    w.fixed(16, 0xffff)?;

    write_profile_tier_level(w, &v.profile_tier_level, true, v.vps_max_sub_layers_minus1)?;

    w.flag(v.vps_sub_layer_ordering_info_present_flag)?;
    let start = if v.vps_sub_layer_ordering_info_present_flag != 0 {
        0
    } else {
        v.vps_max_sub_layers_minus1 as usize
    };
    for i in start..=v.vps_max_sub_layers_minus1 as usize {
        w.ue(
            u32::from(v.vps_max_dec_pic_buffering_minus1[i]),
            0,
            HEVC_MAX_DPB_SIZE as u32 - 1,
        )?;
        w.ue(
            u32::from(v.vps_max_num_reorder_pics[i]),
            0,
            u32::from(v.vps_max_dec_pic_buffering_minus1[i]),
        )?;
        w.ue(v.vps_max_latency_increase_plus1[i], 0, u32::MAX - 1)?;
    }
    if v.vps_sub_layer_ordering_info_present_flag == 0 {
        for i in 0..v.vps_max_sub_layers_minus1 as usize {
            let last = v.vps_max_sub_layers_minus1 as usize;
            infer(
                v.vps_max_dec_pic_buffering_minus1[i],
                v.vps_max_dec_pic_buffering_minus1[last],
            )?;
            infer(
                v.vps_max_num_reorder_pics[i],
                v.vps_max_num_reorder_pics[last],
            )?;
            infer(
                v.vps_max_latency_increase_plus1[i],
                v.vps_max_latency_increase_plus1[last],
            )?;
        }
    }

    w.u(
        6,
        u32::from(v.vps_max_layer_id),
        0,
        HEVC_MAX_LAYERS as u32 - 1,
    )?;
    w.ue(
        u32::from(v.vps_num_layer_sets_minus1),
        0,
        HEVC_MAX_LAYER_SETS as u32 - 1,
    )?;
    for i in 1..=v.vps_num_layer_sets_minus1 as usize {
        for j in 0..=v.vps_max_layer_id as usize {
            w.flag(v.layer_id_included_flag[i][j])?;
        }
    }
    for j in 0..=v.vps_max_layer_id as usize {
        infer(v.layer_id_included_flag[0][j], u8::from(j == 0))?;
    }

    w.flag(v.vps_timing_info_present_flag)?;
    if v.vps_timing_info_present_flag != 0 {
        w.u(32, v.vps_num_units_in_tick, 1, u32::MAX)?;
        w.u(32, v.vps_time_scale, 1, u32::MAX)?;
        w.flag(v.vps_poc_proportional_to_timing_flag)?;
        if v.vps_poc_proportional_to_timing_flag != 0 {
            w.ue(v.vps_num_ticks_poc_diff_one_minus1, 0, u32::MAX - 1)?;
        }
        w.ue(
            u32::from(v.vps_num_hrd_parameters),
            0,
            u32::from(v.vps_num_layer_sets_minus1) + 1,
        )?;
        for i in 0..v.vps_num_hrd_parameters as usize {
            let min = if v.vps_base_layer_internal_flag != 0 {
                0
            } else {
                1
            };
            w.ue(
                u32::from(v.hrd_layer_set_idx[i]),
                min,
                u32::from(v.vps_num_layer_sets_minus1),
            )?;
            if i > 0 {
                w.flag(v.cprms_present_flag[i])?;
            } else {
                infer(v.cprms_present_flag[0], 1)?;
            }

            write_hrd_parameters(
                w,
                &v.hrd_parameters[i],
                v.cprms_present_flag[i] != 0,
                v.vps_max_sub_layers_minus1,
            )?;
        }
    }

    w.flag(v.vps_extension_flag)?;
    match &v.extension_raw {
        Some(raw) => raw.write(w),
        None => write_rbsp_trailing_bits(w)?,
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// SPS support structures
// ---------------------------------------------------------------------------

/// Delta-step form of one short-term reference picture set, as reconstructed
/// by `st_ref_pic_set()` (only what later sets predict from).
#[derive(Clone, Debug, Default)]
struct StRps {
    num_negative_pics: u8,
    num_positive_pics: u8,
    delta_poc_s0_minus1: [u16; HEVC_MAX_REFS],
    delta_poc_s1_minus1: [u16; HEVC_MAX_REFS],
}

/// `st_ref_pic_set()` read (SPS path: `st_rps_idx < num_short_term_ref_pic_sets`
/// so `delta_idx_minus1` is inferred to 0).
fn skip_st_ref_pic_set(r: &mut CbsReader, sets: &mut [StRps], idx: usize) -> Result<(), i32> {
    let mut cur = StRps::default();

    let inter_ref_pic_set_prediction_flag = if idx != 0 { r.flag()? } else { 0 };

    if inter_ref_pic_set_prediction_flag != 0 {
        let ref_set = sets[idx - 1].clone();
        let num_delta_pocs =
            ref_set.num_negative_pics as usize + ref_set.num_positive_pics as usize;

        let delta_rps_sign = r.flag()?;
        let abs_delta_rps_minus1 = r.ue(0, i16::MAX as u32)?;
        let delta_rps = (1 - 2 * i32::from(delta_rps_sign)) * (abs_delta_rps_minus1 as i32 + 1);

        let mut used_by_curr_pic_flag = [0u8; 64];
        let mut use_delta_flag = [0u8; 64];
        let mut num_ref_pics = 0;
        for j in 0..=num_delta_pocs {
            used_by_curr_pic_flag[j] = r.flag()?;
            if used_by_curr_pic_flag[j] == 0 {
                use_delta_flag[j] = r.flag()?;
            } else {
                use_delta_flag[j] = 1;
            }
            if use_delta_flag[j] != 0 {
                num_ref_pics += 1;
            }
        }
        if num_ref_pics >= HEVC_MAX_DPB_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut ref_delta_poc_s0 = [0i32; 64];
        let mut ref_delta_poc_s1 = [0i32; 64];
        let mut d_poc = 0i32;
        for i in 0..ref_set.num_negative_pics as usize {
            d_poc -= i32::from(ref_set.delta_poc_s0_minus1[i]) + 1;
            ref_delta_poc_s0[i] = d_poc;
        }
        d_poc = 0;
        for i in 0..ref_set.num_positive_pics as usize {
            d_poc += i32::from(ref_set.delta_poc_s1_minus1[i]) + 1;
            ref_delta_poc_s1[i] = d_poc;
        }

        let mut delta_poc_s0 = [0i32; 64];
        let mut delta_poc_s1 = [0i32; 64];
        let mut used_by_curr_pic_s0 = [0u8; 64];
        let mut used_by_curr_pic_s1 = [0u8; 64];

        let mut i = 0usize;
        for j in (0..ref_set.num_positive_pics as usize).rev() {
            d_poc = ref_delta_poc_s1[j] + delta_rps;
            if d_poc < 0 && use_delta_flag[ref_set.num_negative_pics as usize + j] != 0 {
                delta_poc_s0[i] = d_poc;
                used_by_curr_pic_s0[i] =
                    used_by_curr_pic_flag[ref_set.num_negative_pics as usize + j];
                i += 1;
            }
        }
        if delta_rps < 0 && use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s0[i] = delta_rps;
            used_by_curr_pic_s0[i] = used_by_curr_pic_flag[num_delta_pocs];
            i += 1;
        }
        for j in 0..ref_set.num_negative_pics as usize {
            d_poc = ref_delta_poc_s0[j] + delta_rps;
            if d_poc < 0 && use_delta_flag[j] != 0 {
                delta_poc_s0[i] = d_poc;
                used_by_curr_pic_s0[i] = used_by_curr_pic_flag[j];
                i += 1;
            }
        }

        // C stores these in HEVC_MAX_REFS-sized arrays; a value beyond that is
        // out-of-bounds undefined behaviour upstream, rejected here.
        if i > HEVC_MAX_REFS {
            return Err(AVERROR_INVALIDDATA);
        }
        cur.num_negative_pics = i as u8;
        for i in 0..cur.num_negative_pics as usize {
            cur.delta_poc_s0_minus1[i] =
                (-(delta_poc_s0[i] - (if i == 0 { 0 } else { delta_poc_s0[i - 1] })) - 1) as u16;
            let _ = used_by_curr_pic_s0[i];
        }

        i = 0;
        for j in (0..ref_set.num_negative_pics as usize).rev() {
            d_poc = ref_delta_poc_s0[j] + delta_rps;
            if d_poc > 0 && use_delta_flag[j] != 0 {
                delta_poc_s1[i] = d_poc;
                used_by_curr_pic_s1[i] = used_by_curr_pic_flag[j];
                i += 1;
            }
        }
        if delta_rps > 0 && use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s1[i] = delta_rps;
            used_by_curr_pic_s1[i] = used_by_curr_pic_flag[num_delta_pocs];
            i += 1;
        }
        for j in 0..ref_set.num_positive_pics as usize {
            d_poc = ref_delta_poc_s1[j] + delta_rps;
            if d_poc > 0 && use_delta_flag[ref_set.num_negative_pics as usize + j] != 0 {
                delta_poc_s1[i] = d_poc;
                used_by_curr_pic_s1[i] =
                    used_by_curr_pic_flag[ref_set.num_negative_pics as usize + j];
                i += 1;
            }
        }

        if i > HEVC_MAX_REFS {
            return Err(AVERROR_INVALIDDATA);
        }
        cur.num_positive_pics = i as u8;
        for i in 0..cur.num_positive_pics as usize {
            cur.delta_poc_s1_minus1[i] =
                (delta_poc_s1[i] - (if i == 0 { 0 } else { delta_poc_s1[i - 1] }) - 1) as u16;
            let _ = used_by_curr_pic_s1[i];
        }
    } else {
        cur.num_negative_pics = r.ue(0, 15)? as u8;
        cur.num_positive_pics = r.ue(0, 15 - u32::from(cur.num_negative_pics))? as u8;

        for i in 0..cur.num_negative_pics as usize {
            cur.delta_poc_s0_minus1[i] = r.ue(0, i16::MAX as u32)? as u16;
            let _ = r.flag()?; // used_by_curr_pic_s0_flag
        }
        for i in 0..cur.num_positive_pics as usize {
            cur.delta_poc_s1_minus1[i] = r.ue(0, i16::MAX as u32)? as u16;
            let _ = r.flag()?; // used_by_curr_pic_s1_flag
        }
    }

    sets[idx] = cur;
    Ok(())
}

/// `scaling_list_data()` read, values discarded (the region is replayed).
fn skip_scaling_list_data(r: &mut CbsReader) -> Result<(), i32> {
    for size_id in 0..4i32 {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0i32;
        while matrix_id < 6 {
            let pred_mode = r.flag()?;
            if pred_mode == 0 {
                r.ue(
                    0,
                    if size_id == 3 {
                        (matrix_id / 3) as u32
                    } else {
                        matrix_id as u32
                    },
                )?;
            } else {
                let n = 64.min(1i32 << (4 + (size_id << 1)));
                if size_id > 1 {
                    r.se(-7, 247)?; // scaling_list_dc_coef_minus8
                }
                for _ in 0..n {
                    r.se(-128, 127)?; // scaling_list_delta_coeff
                }
            }
            matrix_id += step;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// SPS
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct H265RawSps {
    pub nal_unit_header: H265RawNalUnitHeader,

    pub sps_video_parameter_set_id: u8,

    pub sps_max_sub_layers_minus1: u8,
    pub sps_ext_or_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: u8,

    pub profile_tier_level: H265RawProfileTierLevel,

    pub sps_seq_parameter_set_id: u8,

    pub update_rep_format_flag: u8,
    pub sps_rep_format_idx: u8,

    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: u8,

    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,

    pub conformance_window_flag: u8,
    pub conf_win_left_offset: u16,
    pub conf_win_right_offset: u16,
    pub conf_win_top_offset: u16,
    pub conf_win_bottom_offset: u16,

    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,

    pub log2_max_pic_order_cnt_lsb_minus4: u8,

    pub sps_sub_layer_ordering_info_present_flag: u8,
    pub sps_max_dec_pic_buffering_minus1: [u8; HEVC_MAX_SUB_LAYERS],
    pub sps_max_num_reorder_pics: [u8; HEVC_MAX_SUB_LAYERS],
    pub sps_max_latency_increase_plus1: [u32; HEVC_MAX_SUB_LAYERS],

    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,

    pub scaling_list_enabled_flag: u8,
    pub sps_infer_scaling_list_flag: u8,
    pub sps_scaling_list_ref_layer_id: u8,
    pub sps_scaling_list_data_present_flag: u8,
    pub scaling_list_raw: Option<RawBits>,

    pub amp_enabled_flag: u8,
    pub sample_adaptive_offset_enabled_flag: u8,

    pub pcm_enabled_flag: u8,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub pcm_loop_filter_disabled_flag: u8,

    pub num_short_term_ref_pic_sets: u8,
    pub st_ref_pic_sets_raw: Option<RawBits>,

    pub long_term_ref_pics_present_flag: u8,
    pub num_long_term_ref_pics_sps: u8,
    pub lt_ref_pic_poc_lsb_sps: [u16; HEVC_MAX_LONG_TERM_REF_PICS],
    pub used_by_curr_pic_lt_sps_flag: [u8; HEVC_MAX_LONG_TERM_REF_PICS],

    pub sps_temporal_mvp_enabled_flag: u8,
    pub strong_intra_smoothing_enabled_flag: u8,

    pub vui_parameters_present_flag: u8,
    pub vui: H265RawVui,

    pub sps_extension_present_flag: u8,
    pub sps_range_extension_flag: u8,
    pub sps_multilayer_extension_flag: u8,
    pub sps_3d_extension_flag: u8,
    pub sps_scc_extension_flag: u8,
    pub sps_extension_4bits: u8,

    /// Extension payloads + trailing bits, replayed verbatim.
    pub extension_raw: Option<RawBits>,
}

impl H265RawSps {
    /// `PicWidthInCtbsY * PicHeightInCtbsY` (7.4.3.2.1).
    #[allow(dead_code)]
    pub(crate) fn pic_size_in_ctbs_y(&self) -> u32 {
        let ctb_log2 = u32::from(self.log2_min_luma_coding_block_size_minus3)
            + 3
            + u32::from(self.log2_diff_max_min_luma_coding_block_size);
        let width =
            ((u32::from(self.pic_width_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
        let height =
            ((u32::from(self.pic_height_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
        width * height
    }
}

/// `sps()` read.
pub(crate) fn read_sps(r: &mut CbsReader, data: &[u8], ctx: &H265Cbs) -> Result<H265RawSps, i32> {
    let mut s = H265RawSps::default();

    read_nal_unit_header(r, &mut s.nal_unit_header, HEVC_NAL_SPS as i32)?;

    s.sps_video_parameter_set_id = r.ub(4)? as u8;
    let Some(vps) = ctx.vps.get(&s.sps_video_parameter_set_id).copied() else {
        return Err(AVERROR_INVALIDDATA);
    };

    if s.nal_unit_header.nuh_layer_id == 0 {
        s.sps_max_sub_layers_minus1 = r.u(3, 0, u32::from(vps.max_sub_layers_minus1))? as u8;
    } else {
        s.sps_ext_or_max_sub_layers_minus1 = r.u(3, 0, HEVC_MAX_SUB_LAYERS as u32)? as u8;
        s.sps_max_sub_layers_minus1 =
            if s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS {
                vps.max_sub_layers_minus1
            } else {
                s.sps_ext_or_max_sub_layers_minus1
            };
    }
    let multi_layer_ext_sps_flag = s.nal_unit_header.nuh_layer_id != 0
        && s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS;

    if !multi_layer_ext_sps_flag {
        s.sps_temporal_id_nesting_flag = r.flag()?;

        if vps.temporal_id_nesting_flag != 0 && s.sps_temporal_id_nesting_flag == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if s.sps_max_sub_layers_minus1 == 0 && s.sps_temporal_id_nesting_flag != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        read_profile_tier_level(
            r,
            &mut s.profile_tier_level,
            true,
            s.sps_max_sub_layers_minus1,
        )?;
    } else {
        s.sps_temporal_id_nesting_flag = if s.sps_max_sub_layers_minus1 > 0 {
            vps.temporal_id_nesting_flag
        } else {
            1
        };
    }

    s.sps_seq_parameter_set_id = r.ue(0, 15)? as u8;

    if multi_layer_ext_sps_flag {
        s.update_rep_format_flag = r.flag()?;
        if s.update_rep_format_flag != 0 {
            s.sps_rep_format_idx = r.ub(8)? as u8;
        }
    } else {
        s.chroma_format_idc = r.ue(0, 3)? as u8;
        if s.chroma_format_idc == 3 {
            s.separate_colour_plane_flag = r.flag()?;
        } else {
            s.separate_colour_plane_flag = 0;
        }

        s.pic_width_in_luma_samples = r.ue(1, HEVC_MAX_WIDTH)? as u16;
        s.pic_height_in_luma_samples = r.ue(1, HEVC_MAX_HEIGHT)? as u16;

        s.conformance_window_flag = r.flag()?;
        if s.conformance_window_flag != 0 {
            let width = u32::from(s.pic_width_in_luma_samples);
            let height = u32::from(s.pic_height_in_luma_samples);
            s.conf_win_left_offset = r.ue(0, width)? as u16;
            s.conf_win_right_offset = r.ue(0, width)? as u16;
            s.conf_win_top_offset = r.ue(0, height)? as u16;
            s.conf_win_bottom_offset = r.ue(0, height)? as u16;
        } else {
            s.conf_win_left_offset = 0;
            s.conf_win_right_offset = 0;
            s.conf_win_top_offset = 0;
            s.conf_win_bottom_offset = 0;
        }

        s.bit_depth_luma_minus8 = r.ue(0, 8)? as u8;
        s.bit_depth_chroma_minus8 = r.ue(0, 8)? as u8;
    }

    s.log2_max_pic_order_cnt_lsb_minus4 = r.ue(0, 12)? as u8;

    if !multi_layer_ext_sps_flag {
        s.sps_sub_layer_ordering_info_present_flag = r.flag()?;
        let start = if s.sps_sub_layer_ordering_info_present_flag != 0 {
            0
        } else {
            s.sps_max_sub_layers_minus1 as usize
        };
        for i in start..=s.sps_max_sub_layers_minus1 as usize {
            s.sps_max_dec_pic_buffering_minus1[i] = r.ue(0, HEVC_MAX_DPB_SIZE as u32 - 1)? as u8;
            s.sps_max_num_reorder_pics[i] =
                r.ue(0, u32::from(s.sps_max_dec_pic_buffering_minus1[i]))? as u8;
            s.sps_max_latency_increase_plus1[i] = r.ue(0, u32::MAX - 1)?;
        }
        if s.sps_sub_layer_ordering_info_present_flag == 0 {
            for i in 0..s.sps_max_sub_layers_minus1 as usize {
                let last = s.sps_max_sub_layers_minus1 as usize;
                s.sps_max_dec_pic_buffering_minus1[i] = s.sps_max_dec_pic_buffering_minus1[last];
                s.sps_max_num_reorder_pics[i] = s.sps_max_num_reorder_pics[last];
                s.sps_max_latency_increase_plus1[i] = s.sps_max_latency_increase_plus1[last];
            }
        }
    }

    s.log2_min_luma_coding_block_size_minus3 = r.ue(0, 3)? as u8;
    let min_cb_log2_size_y = i32::from(s.log2_min_luma_coding_block_size_minus3) + 3;

    s.log2_diff_max_min_luma_coding_block_size = r.ue(0, 3)? as u8;
    let ctb_log2_size_y =
        min_cb_log2_size_y + i32::from(s.log2_diff_max_min_luma_coding_block_size);

    let min_cb_size_y = 1i32 << min_cb_log2_size_y;
    if i32::from(s.pic_width_in_luma_samples) % min_cb_size_y != 0
        || i32::from(s.pic_height_in_luma_samples) % min_cb_size_y != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }

    s.log2_min_luma_transform_block_size_minus2 = r.ue(0, (min_cb_log2_size_y - 3) as u32)? as u8;
    let min_tb_log2_size_y = i32::from(s.log2_min_luma_transform_block_size_minus2) + 2;

    s.log2_diff_max_min_luma_transform_block_size =
        r.ue(0, (ctb_log2_size_y.min(5) - min_tb_log2_size_y) as u32)? as u8;

    s.max_transform_hierarchy_depth_inter =
        r.ue(0, (ctb_log2_size_y - min_tb_log2_size_y) as u32)? as u8;
    s.max_transform_hierarchy_depth_intra =
        r.ue(0, (ctb_log2_size_y - min_tb_log2_size_y) as u32)? as u8;

    s.scaling_list_enabled_flag = r.flag()?;
    if s.scaling_list_enabled_flag != 0 {
        if multi_layer_ext_sps_flag {
            s.sps_infer_scaling_list_flag = r.flag()?;
        } else {
            s.sps_infer_scaling_list_flag = 0;
        }
        if s.sps_infer_scaling_list_flag != 0 {
            s.sps_scaling_list_ref_layer_id = r.ub(6)? as u8;
        } else {
            s.sps_scaling_list_data_present_flag = r.flag()?;
            if s.sps_scaling_list_data_present_flag != 0 {
                let start = r.position();
                skip_scaling_list_data(r)?;
                s.scaling_list_raw = Some(RawBits::capture(data, start, r.position()));
            }
        }
    } else {
        s.sps_scaling_list_data_present_flag = 0;
    }

    s.amp_enabled_flag = r.flag()?;
    s.sample_adaptive_offset_enabled_flag = r.flag()?;

    s.pcm_enabled_flag = r.flag()?;
    if s.pcm_enabled_flag != 0 {
        s.pcm_sample_bit_depth_luma_minus1 =
            r.u(4, 0, u32::from(s.bit_depth_luma_minus8) + 8 - 1)? as u8;
        s.pcm_sample_bit_depth_chroma_minus1 =
            r.u(4, 0, u32::from(s.bit_depth_chroma_minus8) + 8 - 1)? as u8;

        s.log2_min_pcm_luma_coding_block_size_minus3 = r.ue(
            (min_cb_log2_size_y.min(5) - 3) as u32,
            (ctb_log2_size_y.min(5) - 3) as u32,
        )? as u8;

        s.log2_diff_max_min_pcm_luma_coding_block_size = r.ue(
            0,
            (ctb_log2_size_y.min(5) - (i32::from(s.log2_min_pcm_luma_coding_block_size_minus3) + 3))
                as u32,
        )? as u8;

        s.pcm_loop_filter_disabled_flag = r.flag()?;
    }

    s.num_short_term_ref_pic_sets = r.ue(0, HEVC_MAX_SHORT_TERM_REF_PIC_SETS as u32)? as u8;
    {
        let start = r.position();
        let mut sets: Vec<StRps> = vec![StRps::default(); s.num_short_term_ref_pic_sets as usize];
        for i in 0..s.num_short_term_ref_pic_sets as usize {
            skip_st_ref_pic_set(r, &mut sets, i)?;
        }
        s.st_ref_pic_sets_raw = Some(RawBits::capture(data, start, r.position()));
    }

    s.long_term_ref_pics_present_flag = r.flag()?;
    if s.long_term_ref_pics_present_flag != 0 {
        s.num_long_term_ref_pics_sps = r.ue(0, HEVC_MAX_LONG_TERM_REF_PICS as u32)? as u8;
        for i in 0..s.num_long_term_ref_pics_sps as usize {
            s.lt_ref_pic_poc_lsb_sps[i] =
                r.ub(i32::from(s.log2_max_pic_order_cnt_lsb_minus4) + 4)? as u16;
            s.used_by_curr_pic_lt_sps_flag[i] = r.flag()?;
        }
    }

    s.sps_temporal_mvp_enabled_flag = r.flag()?;
    s.strong_intra_smoothing_enabled_flag = r.flag()?;

    s.vui_parameters_present_flag = r.flag()?;
    if s.vui_parameters_present_flag != 0 {
        read_vui_parameters(r, &mut s.vui, s.sps_max_sub_layers_minus1)?;
    } else {
        read_vui_parameters_default(&mut s.vui);
    }

    s.sps_extension_present_flag = r.flag()?;
    if s.sps_extension_present_flag != 0 {
        s.sps_range_extension_flag = r.flag()?;
        s.sps_multilayer_extension_flag = r.flag()?;
        s.sps_3d_extension_flag = r.flag()?;
        s.sps_scc_extension_flag = r.flag()?;
        s.sps_extension_4bits = r.ub(4)? as u8;

        let start = r.position();
        let end = (data.len() * 8) as i32;
        s.extension_raw = Some(RawBits::capture(data, start, end));
    } else {
        read_rbsp_trailing_bits(r)?;
    }

    Ok(s)
}

/// `sps()` write.
pub(crate) fn write_sps(w: &mut CbsWriter, s: &H265RawSps, ctx: &H265Cbs) -> Result<(), i32> {
    write_nal_unit_header(w, &s.nal_unit_header, HEVC_NAL_SPS as i32)?;

    w.ub(4, u32::from(s.sps_video_parameter_set_id))?;
    let Some(vps) = ctx.vps.get(&s.sps_video_parameter_set_id).copied() else {
        return Err(AVERROR_INVALIDDATA);
    };

    if s.nal_unit_header.nuh_layer_id == 0 {
        w.u(
            3,
            u32::from(s.sps_max_sub_layers_minus1),
            0,
            u32::from(vps.max_sub_layers_minus1),
        )?;
    } else {
        w.u(
            3,
            u32::from(s.sps_ext_or_max_sub_layers_minus1),
            0,
            HEVC_MAX_SUB_LAYERS as u32,
        )?;
        infer(
            s.sps_max_sub_layers_minus1,
            if s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS {
                vps.max_sub_layers_minus1
            } else {
                s.sps_ext_or_max_sub_layers_minus1
            },
        )?;
    }
    let multi_layer_ext_sps_flag = s.nal_unit_header.nuh_layer_id != 0
        && s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS;

    if !multi_layer_ext_sps_flag {
        w.flag(s.sps_temporal_id_nesting_flag)?;
        write_profile_tier_level(w, &s.profile_tier_level, true, s.sps_max_sub_layers_minus1)?;
    } else if s.sps_max_sub_layers_minus1 > 0 {
        infer(s.sps_temporal_id_nesting_flag, vps.temporal_id_nesting_flag)?;
    } else {
        infer(s.sps_temporal_id_nesting_flag, 1)?;
    }

    w.ue(u32::from(s.sps_seq_parameter_set_id), 0, 15)?;

    if multi_layer_ext_sps_flag {
        w.flag(s.update_rep_format_flag)?;
        if s.update_rep_format_flag != 0 {
            w.ub(8, u32::from(s.sps_rep_format_idx))?;
        }
    } else {
        w.ue(u32::from(s.chroma_format_idc), 0, 3)?;
        if s.chroma_format_idc == 3 {
            w.flag(s.separate_colour_plane_flag)?;
        } else {
            infer(s.separate_colour_plane_flag, 0)?;
        }

        w.ue(u32::from(s.pic_width_in_luma_samples), 1, HEVC_MAX_WIDTH)?;
        w.ue(u32::from(s.pic_height_in_luma_samples), 1, HEVC_MAX_HEIGHT)?;

        w.flag(s.conformance_window_flag)?;
        if s.conformance_window_flag != 0 {
            let width = u32::from(s.pic_width_in_luma_samples);
            let height = u32::from(s.pic_height_in_luma_samples);
            w.ue(u32::from(s.conf_win_left_offset), 0, width)?;
            w.ue(u32::from(s.conf_win_right_offset), 0, width)?;
            w.ue(u32::from(s.conf_win_top_offset), 0, height)?;
            w.ue(u32::from(s.conf_win_bottom_offset), 0, height)?;
        } else {
            infer(s.conf_win_left_offset, 0)?;
            infer(s.conf_win_right_offset, 0)?;
            infer(s.conf_win_top_offset, 0)?;
            infer(s.conf_win_bottom_offset, 0)?;
        }

        w.ue(u32::from(s.bit_depth_luma_minus8), 0, 8)?;
        w.ue(u32::from(s.bit_depth_chroma_minus8), 0, 8)?;
    }

    w.ue(u32::from(s.log2_max_pic_order_cnt_lsb_minus4), 0, 12)?;

    if !multi_layer_ext_sps_flag {
        w.flag(s.sps_sub_layer_ordering_info_present_flag)?;
        let start = if s.sps_sub_layer_ordering_info_present_flag != 0 {
            0
        } else {
            s.sps_max_sub_layers_minus1 as usize
        };
        for i in start..=s.sps_max_sub_layers_minus1 as usize {
            w.ue(
                u32::from(s.sps_max_dec_pic_buffering_minus1[i]),
                0,
                HEVC_MAX_DPB_SIZE as u32 - 1,
            )?;
            w.ue(
                u32::from(s.sps_max_num_reorder_pics[i]),
                0,
                u32::from(s.sps_max_dec_pic_buffering_minus1[i]),
            )?;
            w.ue(s.sps_max_latency_increase_plus1[i], 0, u32::MAX - 1)?;
        }
        if s.sps_sub_layer_ordering_info_present_flag == 0 {
            for i in 0..s.sps_max_sub_layers_minus1 as usize {
                let last = s.sps_max_sub_layers_minus1 as usize;
                infer(
                    s.sps_max_dec_pic_buffering_minus1[i],
                    s.sps_max_dec_pic_buffering_minus1[last],
                )?;
                infer(
                    s.sps_max_num_reorder_pics[i],
                    s.sps_max_num_reorder_pics[last],
                )?;
                infer(
                    s.sps_max_latency_increase_plus1[i],
                    s.sps_max_latency_increase_plus1[last],
                )?;
            }
        }
    }

    w.ue(u32::from(s.log2_min_luma_coding_block_size_minus3), 0, 3)?;
    let min_cb_log2_size_y = i32::from(s.log2_min_luma_coding_block_size_minus3) + 3;

    w.ue(u32::from(s.log2_diff_max_min_luma_coding_block_size), 0, 3)?;
    let ctb_log2_size_y =
        min_cb_log2_size_y + i32::from(s.log2_diff_max_min_luma_coding_block_size);

    w.ue(
        u32::from(s.log2_min_luma_transform_block_size_minus2),
        0,
        (min_cb_log2_size_y - 3) as u32,
    )?;
    let min_tb_log2_size_y = i32::from(s.log2_min_luma_transform_block_size_minus2) + 2;

    w.ue(
        u32::from(s.log2_diff_max_min_luma_transform_block_size),
        0,
        (ctb_log2_size_y.min(5) - min_tb_log2_size_y) as u32,
    )?;

    w.ue(
        u32::from(s.max_transform_hierarchy_depth_inter),
        0,
        (ctb_log2_size_y - min_tb_log2_size_y) as u32,
    )?;
    w.ue(
        u32::from(s.max_transform_hierarchy_depth_intra),
        0,
        (ctb_log2_size_y - min_tb_log2_size_y) as u32,
    )?;

    w.flag(s.scaling_list_enabled_flag)?;
    if s.scaling_list_enabled_flag != 0 {
        if multi_layer_ext_sps_flag {
            w.flag(s.sps_infer_scaling_list_flag)?;
        } else {
            infer(s.sps_infer_scaling_list_flag, 0)?;
        }
        if s.sps_infer_scaling_list_flag != 0 {
            w.ub(6, u32::from(s.sps_scaling_list_ref_layer_id))?;
        } else {
            w.flag(s.sps_scaling_list_data_present_flag)?;
            if s.sps_scaling_list_data_present_flag != 0 {
                match &s.scaling_list_raw {
                    Some(raw) => raw.write(w),
                    None => return Err(AVERROR_INVALIDDATA),
                }
            }
        }
    } else {
        infer(s.sps_scaling_list_data_present_flag, 0)?;
    }

    w.flag(s.amp_enabled_flag)?;
    w.flag(s.sample_adaptive_offset_enabled_flag)?;

    w.flag(s.pcm_enabled_flag)?;
    if s.pcm_enabled_flag != 0 {
        w.u(
            4,
            u32::from(s.pcm_sample_bit_depth_luma_minus1),
            0,
            u32::from(s.bit_depth_luma_minus8) + 8 - 1,
        )?;
        w.u(
            4,
            u32::from(s.pcm_sample_bit_depth_chroma_minus1),
            0,
            u32::from(s.bit_depth_chroma_minus8) + 8 - 1,
        )?;

        w.ue(
            u32::from(s.log2_min_pcm_luma_coding_block_size_minus3),
            (min_cb_log2_size_y.min(5) - 3) as u32,
            (ctb_log2_size_y.min(5) - 3) as u32,
        )?;

        w.ue(
            u32::from(s.log2_diff_max_min_pcm_luma_coding_block_size),
            0,
            (ctb_log2_size_y.min(5) - (i32::from(s.log2_min_pcm_luma_coding_block_size_minus3) + 3))
                as u32,
        )?;

        w.flag(s.pcm_loop_filter_disabled_flag)?;
    }

    w.ue(
        u32::from(s.num_short_term_ref_pic_sets),
        0,
        HEVC_MAX_SHORT_TERM_REF_PIC_SETS as u32,
    )?;
    match &s.st_ref_pic_sets_raw {
        Some(raw) => raw.write(w),
        None if s.num_short_term_ref_pic_sets == 0 => {}
        None => return Err(AVERROR_INVALIDDATA),
    }

    w.flag(s.long_term_ref_pics_present_flag)?;
    if s.long_term_ref_pics_present_flag != 0 {
        w.ue(
            u32::from(s.num_long_term_ref_pics_sps),
            0,
            HEVC_MAX_LONG_TERM_REF_PICS as u32,
        )?;
        for i in 0..s.num_long_term_ref_pics_sps as usize {
            w.ub(
                i32::from(s.log2_max_pic_order_cnt_lsb_minus4) + 4,
                u32::from(s.lt_ref_pic_poc_lsb_sps[i]),
            )?;
            w.flag(s.used_by_curr_pic_lt_sps_flag[i])?;
        }
    }

    w.flag(s.sps_temporal_mvp_enabled_flag)?;
    w.flag(s.strong_intra_smoothing_enabled_flag)?;

    w.flag(s.vui_parameters_present_flag)?;
    if s.vui_parameters_present_flag != 0 {
        write_vui_parameters(w, &s.vui, s.sps_max_sub_layers_minus1)?;
    } else {
        write_vui_parameters_default(w, &s.vui)?;
    }

    w.flag(s.sps_extension_present_flag)?;
    if s.sps_extension_present_flag != 0 {
        w.flag(s.sps_range_extension_flag)?;
        w.flag(s.sps_multilayer_extension_flag)?;
        w.flag(s.sps_3d_extension_flag)?;
        w.flag(s.sps_scc_extension_flag)?;
        w.ub(4, u32::from(s.sps_extension_4bits))?;
        match &s.extension_raw {
            Some(raw) => raw.write(w),
            None => return Err(AVERROR_INVALIDDATA),
        }
    } else {
        write_rbsp_trailing_bits(w)?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// PPS (parsed only as far as the filter needs)
// ---------------------------------------------------------------------------

/// Parameter set summaries kept by the CBS context between packets.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VpsInfo {
    pub max_sub_layers_minus1: u8,
    pub temporal_id_nesting_flag: u8,
    /// `vps_max_num_reorder_pics[0]` and `vps_max_latency_increase_plus1[0]`
    /// (used by the dts2pts latency estimate).
    pub max_num_reorder_pics: u8,
    pub max_latency_increase_plus1: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SpsInfo {
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub bit_depth_luma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub separate_colour_plane_flag: u8,
    pub vps_id: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PpsInfo {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub dependent_slice_segments_enabled_flag: u8,
    pub output_flag_present_flag: u8,
    pub num_extra_slice_header_bits: u8,
    pub tiles_enabled_flag: u8,
    pub num_tile_columns_minus1: u16,
    pub num_tile_rows_minus1: u16,
}

/// `pps()` read, stopping after the tile fields (the unit is kept raw).
fn read_pps(r: &mut CbsReader, ctx: &H265Cbs) -> Result<PpsInfo, i32> {
    let mut hdr = H265RawNalUnitHeader::default();
    read_nal_unit_header(r, &mut hdr, HEVC_NAL_PPS as i32)?;

    let pps_id = r.ue(0, 63)? as u8;
    let seq_id = r.ue(0, 15)? as u8;
    let Some(sps) = ctx.sps.get(&seq_id).copied() else {
        return Err(AVERROR_INVALIDDATA);
    };

    let dependent = r.flag()?;
    let output_flag_present_flag = r.flag()?;
    let extra = r.ub(3)? as u8;
    let _sign_data_hiding_enabled_flag = r.flag()?;
    let _cabac_init_present_flag = r.flag()?;

    let _num_ref_idx_l0_default_active_minus1 = r.ue(0, 14)?;
    let _num_ref_idx_l1_default_active_minus1 = r.ue(0, 14)?;

    let _init_qp_minus26 = r.se(-(26 + 6 * i32::from(sps.bit_depth_luma_minus8)), 25)?;

    let _constrained_intra_pred_flag = r.flag()?;
    let _transform_skip_enabled_flag = r.flag()?;
    let cu_qp_delta_enabled_flag = r.flag()?;
    if cu_qp_delta_enabled_flag != 0 {
        let _diff_cu_qp_delta_depth =
            r.ue(0, u32::from(sps.log2_diff_max_min_luma_coding_block_size))?;
    }

    let _pps_cb_qp_offset = r.se(-12, 12)?;
    let _pps_cr_qp_offset = r.se(-12, 12)?;
    let _pps_slice_chroma_qp_offsets_present_flag = r.flag()?;

    let _weighted_pred_flag = r.flag()?;
    let _weighted_bipred_flag = r.flag()?;

    let _transquant_bypass_enabled_flag = r.flag()?;
    let tiles = r.flag()?;
    let _entropy_coding_sync_enabled_flag = r.flag()?;

    let mut ntc = 0u16;
    let mut ntr = 0u16;
    if tiles != 0 {
        ntc = r.ue(0, HEVC_MAX_TILE_COLUMNS)? as u16;
        ntr = r.ue(0, HEVC_MAX_TILE_ROWS)? as u16;
        let uniform = r.flag()?;
        if uniform == 0 {
            for _ in 0..ntc {
                let _ = r.ue(0, u32::from(sps.pic_width_in_luma_samples))?;
            }
            for _ in 0..ntr {
                let _ = r.ue(0, u32::from(sps.pic_height_in_luma_samples))?;
            }
        }
        let _loop_filter_across_tiles_enabled_flag = r.flag()?;
    }

    Ok(PpsInfo {
        pps_pic_parameter_set_id: pps_id,
        pps_seq_parameter_set_id: seq_id,
        dependent_slice_segments_enabled_flag: dependent,
        output_flag_present_flag,
        num_extra_slice_header_bits: extra,
        tiles_enabled_flag: tiles,
        num_tile_columns_minus1: ntc,
        num_tile_rows_minus1: ntr,
    })
}

// ---------------------------------------------------------------------------
// Slice header (parsed only up to slice_type)
// ---------------------------------------------------------------------------

/// `av_log2()` of `libavutil/intmath.h` (0 for 0).
fn av_log2(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

/// Reads the slice header up to `slice_type` (the AUD insertion only uses
/// that field).  Dependent slice segments have no `slice_type`; the C struct
/// keeps its zero-initialised value (HEVC_SLICE_B), reproduced here.
fn parse_slice_type(r: &mut CbsReader, ctx: &H265Cbs) -> Result<u8, i32> {
    let mut hdr = H265RawNalUnitHeader::default();
    read_nal_unit_header(r, &mut hdr, -1)?;

    let first_slice_segment_in_pic_flag = r.flag()?;

    if (HEVC_NAL_BLA_W_LP..=23).contains(&u32::from(hdr.nal_unit_type)) {
        let _no_output_of_prior_pics_flag = r.flag()?;
    }

    let pps_id = r.ue(0, 63)? as u8;
    let Some(pps) = ctx.pps.get(&pps_id).copied() else {
        return Err(AVERROR_INVALIDDATA);
    };
    let Some(sps) = ctx.sps.get(&pps.pps_seq_parameter_set_id).copied() else {
        return Err(AVERROR_INVALIDDATA);
    };

    let pic_size_in_ctbs_y = {
        let ctb_log2 = u32::from(sps.log2_min_luma_coding_block_size_minus3)
            + 3
            + u32::from(sps.log2_diff_max_min_luma_coding_block_size);
        let width =
            ((u32::from(sps.pic_width_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
        let height =
            ((u32::from(sps.pic_height_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
        width * height
    };

    let dependent_slice_segment_flag;
    if first_slice_segment_in_pic_flag == 0 {
        let address_size = av_log2(pic_size_in_ctbs_y.wrapping_sub(1)) + 1;
        if pps.dependent_slice_segments_enabled_flag != 0 {
            dependent_slice_segment_flag = r.flag()?;
        } else {
            dependent_slice_segment_flag = 0;
        }
        let _slice_segment_address =
            r.u(address_size as i32, 0, pic_size_in_ctbs_y.wrapping_sub(1))?;
    } else {
        dependent_slice_segment_flag = 0;
    }

    if dependent_slice_segment_flag != 0 {
        return Ok(HEVC_SLICE_B);
    }

    for _ in 0..pps.num_extra_slice_header_bits {
        let _slice_reserved_flag = r.flag()?;
    }

    Ok(r.ue(0, 2)? as u8)
}

/// The part of `H265RawSliceHeader` the dts2pts filter reads.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H265SliceHeaderPoc {
    pub nal_unit_header: H265RawNalUnitHeader,
    pub first_slice_segment_in_pic_flag: u8,
    pub slice_pic_order_cnt_lsb: u32,
    /// `slice_pic_parameter_set_id`'s SPS (the POC SPS lookup).
    pub sps_id: u8,
}

/// `slice_segment_header()` read up to `slice_pic_order_cnt_lsb` (the fields
/// dts2pts reads). Dependent slice segments carry no POC: the C struct keeps
/// its zero-initialised `slice_pic_order_cnt_lsb`, reproduced here.
pub(crate) fn read_slice_header_poc(
    r: &mut CbsReader,
    ctx: &H265Cbs,
) -> Result<H265SliceHeaderPoc, i32> {
    let mut hdr = H265SliceHeaderPoc::default();
    read_nal_unit_header(r, &mut hdr.nal_unit_header, -1)?;
    let nal_unit_type = u32::from(hdr.nal_unit_header.nal_unit_type);

    hdr.first_slice_segment_in_pic_flag = r.flag()?;

    if (HEVC_NAL_BLA_W_LP..=23).contains(&nal_unit_type) {
        let _no_output_of_prior_pics_flag = r.flag()?;
    }

    let pps_id = r.ue(0, 63)? as u8;
    let Some(pps) = ctx.pps.get(&pps_id).copied() else {
        return Err(AVERROR_INVALIDDATA);
    };
    let Some(sps) = ctx.sps.get(&pps.pps_seq_parameter_set_id).copied() else {
        return Err(AVERROR_INVALIDDATA);
    };
    hdr.sps_id = pps.pps_seq_parameter_set_id;

    let pic_size_in_ctbs_y = {
        let ctb_log2 = u32::from(sps.log2_min_luma_coding_block_size_minus3)
            + 3
            + u32::from(sps.log2_diff_max_min_luma_coding_block_size);
        let width =
            ((u32::from(sps.pic_width_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
        let height =
            ((u32::from(sps.pic_height_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
        width * height
    };

    let dependent_slice_segment_flag;
    if hdr.first_slice_segment_in_pic_flag == 0 {
        let address_size = av_log2(pic_size_in_ctbs_y.wrapping_sub(1)) + 1;
        if pps.dependent_slice_segments_enabled_flag != 0 {
            dependent_slice_segment_flag = r.flag()?;
        } else {
            dependent_slice_segment_flag = 0;
        }
        let _slice_segment_address =
            r.u(address_size as i32, 0, pic_size_in_ctbs_y.wrapping_sub(1))?;
    } else {
        dependent_slice_segment_flag = 0;
    }

    if dependent_slice_segment_flag != 0 {
        return Ok(hdr);
    }

    for _ in 0..pps.num_extra_slice_header_bits {
        let _slice_reserved_flag = r.flag()?;
    }

    let _slice_type = r.ue(0, 2)?;

    if pps.output_flag_present_flag != 0 {
        let _pic_output_flag = r.flag()?;
    }

    if sps.separate_colour_plane_flag != 0 {
        let _colour_plane_id = r.u(2, 0, 2)?;
    }

    if nal_unit_type != HEVC_NAL_IDR_W_RADL && nal_unit_type != HEVC_NAL_IDR_N_LP {
        hdr.slice_pic_order_cnt_lsb = r
            .ub(i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4)?;
    }

    Ok(hdr)
}

// ---------------------------------------------------------------------------
// AUD / filler
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H265RawAud {
    pub nal_unit_header: H265RawNalUnitHeader,
    pub pic_type: u8,
}

pub(crate) fn read_aud(r: &mut CbsReader) -> Result<H265RawAud, i32> {
    let mut a = H265RawAud::default();
    read_nal_unit_header(r, &mut a.nal_unit_header, HEVC_NAL_AUD as i32)?;
    a.pic_type = r.u(3, 0, 2)? as u8;
    read_rbsp_trailing_bits(r)?;
    Ok(a)
}

pub(crate) fn write_aud(w: &mut CbsWriter, a: &H265RawAud) -> Result<(), i32> {
    write_nal_unit_header(w, &a.nal_unit_header, HEVC_NAL_AUD as i32)?;
    w.u(3, u32::from(a.pic_type), 0, 2)?;
    write_rbsp_trailing_bits(w)
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct H265RawFiller {
    pub nal_unit_header: H265RawNalUnitHeader,
    pub filler_size: u32,
}

pub(crate) fn read_filler(r: &mut CbsReader) -> Result<H265RawFiller, i32> {
    let mut f = H265RawFiller::default();
    read_nal_unit_header(r, &mut f.nal_unit_header, HEVC_NAL_FD_NUT as i32)?;
    while r.show_byte() == 0xff {
        r.fixed(8, 0xff)?;
        f.filler_size += 1;
    }
    read_rbsp_trailing_bits(r)?;
    Ok(f)
}

pub(crate) fn write_filler(w: &mut CbsWriter, f: &H265RawFiller) -> Result<(), i32> {
    write_nal_unit_header(w, &f.nal_unit_header, HEVC_NAL_FD_NUT as i32)?;
    for _ in 0..f.filler_size {
        w.fixed(8, 0xff)?;
    }
    write_rbsp_trailing_bits(w)
}

// ---------------------------------------------------------------------------
// Fragment / unit pipeline
// ---------------------------------------------------------------------------

/// Parsed content of one NAL unit.
#[derive(Clone, Debug)]
pub(crate) enum H265UnitContent {
    /// Not decomposed (SEI, EOS/EOB, unknown types): RBSP carried verbatim.
    Raw,
    Vps(Box<H265RawVps>),
    Sps(Box<H265RawSps>),
    /// PPS: parsed for the context, kept raw.
    Pps(PpsInfo),
    Aud(H265RawAud),
    Filler(H265RawFiller),
    /// Slice: only `slice_type` was parsed.
    Slice {
        slice_type: u8,
    },
    /// SEI: decomposed by C, kept raw here.
    Sei,
}

#[derive(Clone, Debug)]
pub(crate) struct H265Unit {
    pub type_: u32,
    pub layer_id: u8,
    pub temporal_id_plus1: u8,
    pub data: Vec<u8>,
    pub content: H265UnitContent,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct H265Fragment {
    pub units: Vec<H265Unit>,
}

/// HEVC CBS context state shared between fragments.
#[derive(Clone, Debug, Default)]
pub(crate) struct H265Cbs {
    pub mp4: bool,
    pub nal_length_size: usize,
    pub vps: HashMap<u8, VpsInfo>,
    pub sps: HashMap<u8, SpsInfo>,
    pub pps: HashMap<u8, PpsInfo>,
}

/// NAL unit types the C `cbs_h265_read_nal_unit` decomposes (their content is
/// non-NULL in the `h265_metadata_update_fragment` AUD loop).
fn has_content(type_: u32) -> bool {
    matches!(
        type_,
        HEVC_NAL_VPS
            | HEVC_NAL_SPS
            | HEVC_NAL_PPS
            | HEVC_NAL_AUD
            | HEVC_NAL_FD_NUT
            | HEVC_NAL_SEI_PREFIX
            | HEVC_NAL_SEI_SUFFIX
    ) || (HEVC_NAL_TRAIL_N..=9).contains(&type_)
        || (HEVC_NAL_BLA_W_LP..=HEVC_NAL_CRA_NUT).contains(&type_)
}

fn is_slice_type(type_: u32) -> bool {
    (HEVC_NAL_TRAIL_N..=9).contains(&type_)
        || (HEVC_NAL_BLA_W_LP..=HEVC_NAL_CRA_NUT).contains(&type_)
}

impl H265Cbs {
    /// `cbs_h265_split_fragment` + `cbs_read_fragment_content` for extradata.
    pub(crate) fn read_extradata(&mut self, data: &[u8]) -> Result<H265Fragment, i32> {
        if data.is_empty() {
            return Ok(H265Fragment::default());
        }
        let nals = if data[0] != 0 {
            // HVCC header.
            split_hvcc_extradata(data, &mut self.mp4, &mut self.nal_length_size)?
        } else {
            // Annex B.
            hevc_packet_split(data, self.nal_length_size, self.mp4)?
        };
        self.decompose(nals)
    }

    /// `ff_cbs_read_packet`.
    pub(crate) fn read_packet(&mut self, data: &[u8]) -> Result<H265Fragment, i32> {
        let nals = hevc_packet_split(data, self.nal_length_size, self.mp4)?;
        self.decompose(nals)
    }

    fn decompose(&mut self, nals: Vec<HevcNalUnit>) -> Result<H265Fragment, i32> {
        let mut units = Vec::with_capacity(nals.len());
        for nal in nals {
            let mut unit = H265Unit {
                type_: nal.type_,
                layer_id: nal.layer_id,
                temporal_id_plus1: nal.temporal_id_plus1,
                data: nal.data,
                content: H265UnitContent::Raw,
            };
            match unit.type_ {
                HEVC_NAL_VPS => {
                    let mut r = CbsReader::new(&unit.data);
                    let vps = read_vps(&mut r, &unit.data)?;
                    self.vps.insert(
                        vps.vps_video_parameter_set_id,
                        VpsInfo {
                            max_sub_layers_minus1: vps.vps_max_sub_layers_minus1,
                            temporal_id_nesting_flag: vps.vps_temporal_id_nesting_flag,
                            max_num_reorder_pics: vps.vps_max_num_reorder_pics[0],
                            max_latency_increase_plus1: vps
                                .vps_max_latency_increase_plus1[0],
                        },
                    );
                    unit.content = H265UnitContent::Vps(Box::new(vps));
                }
                HEVC_NAL_SPS => {
                    let mut r = CbsReader::new(&unit.data);
                    let sps = read_sps(&mut r, &unit.data, self)?;
                    self.sps.insert(
                        sps.sps_seq_parameter_set_id,
                        SpsInfo {
                            pic_width_in_luma_samples: sps.pic_width_in_luma_samples,
                            pic_height_in_luma_samples: sps.pic_height_in_luma_samples,
                            log2_min_luma_coding_block_size_minus3: sps
                                .log2_min_luma_coding_block_size_minus3,
                            log2_diff_max_min_luma_coding_block_size: sps
                                .log2_diff_max_min_luma_coding_block_size,
                            log2_max_pic_order_cnt_lsb_minus4: sps
                                .log2_max_pic_order_cnt_lsb_minus4,
                            separate_colour_plane_flag: sps.separate_colour_plane_flag,
                            vps_id: sps.sps_video_parameter_set_id,
                            bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
                        },
                    );
                    unit.content = H265UnitContent::Sps(Box::new(sps));
                }
                HEVC_NAL_PPS => {
                    let mut r = CbsReader::new(&unit.data);
                    let pps = read_pps(&mut r, self)?;
                    self.pps.insert(pps.pps_pic_parameter_set_id, pps);
                    unit.content = H265UnitContent::Pps(pps);
                }
                HEVC_NAL_AUD => {
                    let mut r = CbsReader::new(&unit.data);
                    unit.content = H265UnitContent::Aud(read_aud(&mut r)?);
                }
                HEVC_NAL_FD_NUT => {
                    let mut r = CbsReader::new(&unit.data);
                    unit.content = H265UnitContent::Filler(read_filler(&mut r)?);
                }
                HEVC_NAL_SEI_PREFIX | HEVC_NAL_SEI_SUFFIX => {
                    unit.content = H265UnitContent::Sei;
                }
                t if is_slice_type(t) => {
                    let mut r = CbsReader::new(&unit.data);
                    let slice_type = parse_slice_type(&mut r, self)?;
                    unit.content = H265UnitContent::Slice { slice_type };
                }
                _ => {}
            }
            units.push(unit);
        }
        Ok(H265Fragment { units })
    }

    /// `ff_cbs_write_fragment_data` + `ff_h2645_assemble_fragment`.
    pub(crate) fn write_fragment(&mut self, frag: &mut H265Fragment) -> Result<Vec<u8>, i32> {
        let mut nals = Vec::with_capacity(frag.units.len());
        for unit in &mut frag.units {
            let data = match &unit.content {
                H265UnitContent::Raw
                | H265UnitContent::Pps(_)
                | H265UnitContent::Sei
                | H265UnitContent::Slice { .. } => unit.data.clone(),
                H265UnitContent::Vps(vps) => {
                    let mut w = CbsWriter::new();
                    write_vps(&mut w, vps)?;
                    w.into_bytes()
                }
                H265UnitContent::Sps(sps) => {
                    let mut w = CbsWriter::new();
                    write_sps(&mut w, sps, self)?;
                    w.into_bytes()
                }
                H265UnitContent::Aud(aud) => {
                    let mut w = CbsWriter::new();
                    write_aud(&mut w, aud)?;
                    w.into_bytes()
                }
                H265UnitContent::Filler(f) => {
                    let mut w = CbsWriter::new();
                    write_filler(&mut w, f)?;
                    w.into_bytes()
                }
            };
            nals.push(HevcNalUnit {
                type_: unit.type_,
                layer_id: unit.layer_id,
                temporal_id_plus1: unit.temporal_id_plus1,
                data,
            });
        }
        Ok(hevc_assemble_fragment(&nals))
    }
}

/// Whether a unit's content is non-NULL for the C AUD-insertion loop.
pub(crate) fn unit_has_content(type_: u32) -> bool {
    has_content(type_)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264_cbs::CbsWriter;

    #[test]
    fn raw_bits_capture_and_replay() {
        let data = [0b1011_0010u8, 0b0100_1111, 0b1100_0001];
        let bits = RawBits::capture(&data, 3, 21);
        assert_eq!(bits.bit_len, 18);

        let mut w = CbsWriter::new();
        bits.write(&mut w);
        let out = w.into_bytes();
        // 18 bits replay as 8 + 8 + 2 bits, zero padded.
        assert_eq!(out, vec![0x92, 0x7E, 0x00]);
    }

    #[test]
    fn hevc_split_and_assemble() {
        // AUD with a 3-byte start code, then a VPS and a TRAIL_R slice.
        let input = [
            0, 0, 1, 0x46, 0x01, 0x08, // AUD, layer 0, tid 1
            0, 0, 1, 0x40, 0x01, 0xAA, // VPS
            0, 0, 1, 0x02, 0x01, 0xBB, // TRAIL_R
        ];
        let units = hevc_packet_split(&input, 0, false).unwrap();
        assert_eq!(units.len(), 3);
        assert_eq!(units[0].type_, HEVC_NAL_AUD);
        assert_eq!(units[1].type_, HEVC_NAL_VPS);
        assert_eq!(units[2].type_, 1);
        assert_eq!(units[0].temporal_id_plus1, 1);

        let out = hevc_assemble_fragment(&units);
        assert_eq!(
            out,
            [
                0, 0, 0, 1, 0x46, 0x01, 0x08, // first unit: zero byte
                0, 0, 0, 1, 0x40, 0x01, 0xAA, // VPS: zero byte
                0, 0, 1, 0x02, 0x01, 0xBB, // slice: 3-byte start code
            ]
        );
    }

    #[test]
    fn extension_tail_roundtrip() {
        // An SPS extension tail is replayed verbatim (including trailing
        // bits): construct one through capture/write.
        let data = [0xF0u8, 0x0F, 0xAA];
        let tail = RawBits::capture(&data, 4, 20);
        let mut w = CbsWriter::new();
        tail.write(&mut w);
        assert_eq!(w.into_bytes(), vec![0x00, 0xFA]);
    }
}
