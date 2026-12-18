//! Local subset of the LCEVC Coded Bitstream (CBS) layer
//! (`libavcodec/cbs_lcevc.c`, `cbs_lcevc.h`,
//! `cbs_lcevc_syntax_template.c`, `cbs_h2645.c`, `h2645_parse.c`,
//! release/9.1) used by the `lcevc_metadata` bitstream filter.
//!
//! The C filter runs every packet (and the extradata) through
//! `ff_cbs_read_packet()` -> `update_fragment()` -> `ff_cbs_write_packet()`.
//! The filter only manipulates whole Process Blocks (insert a VUI Additional
//! Info block after the first Global Config, delete Filler blocks), so this
//! port models a Process Block as its `payload_type`, `payload_size` and the
//! raw payload bits: the payload bytes of every block are preserved exactly
//! and replayed verbatim on write.  For valid (canonical) LCEVC the C
//! parse/rewrite of a payload is bit-exact, so the output is byte-identical;
//! non-canonical payload encodings that C would normalise are replayed as-is
//! (documented limit).
//!
//! Ported literally: `ff_h2645_packet_split` for LCEVC (Annex B and NALFF,
//! `H2645_FLAG_SMALL_PADDING`), the LVCC extradata header
//! (`cbs_lcevc_split_fragment`), `ff_cbs_h2645_fragment_add_nals` (trailing
//! zero removal), the NAL header, the Process Block list headers
//! (`payload_size_type` / `payload_type` / multi-byte size), the
//! `payload_size` bounds check and `ff_cbs_h2645_assemble_fragment` with the
//! LCEVC zero-byte rule.

use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::filter_units::{find_next_start_code, get_bit_length, h2645_extract_rbsp};
use crate::h264_cbs::{CbsReader, read_rbsp_trailing_bits};

// NAL unit types (`libavcodec/lcevc.h`).
pub(crate) const LCEVC_NON_IDR_NUT: u32 = 28;
pub(crate) const LCEVC_IDR_NUT: u32 = 29;

/// One `LCEVCRawProcessBlock` as far as the filter observes it: the type,
/// the payload size and the raw payload bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LcevcProcessBlock {
    pub payload_type: u32,
    pub payload_size: u32,
    /// Raw payload bits (`payload_size` bytes).
    pub payload: Vec<u8>,
}

/// `LCEVCRawNAL` content: header plus the Process Block list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LcevcNal {
    pub nal_unit_type: u8,
    pub reserved_flag: u16,
    pub blocks: Vec<LcevcProcessBlock>,
}

/// One unit of the fragment: `data` is the RBSP (emulation prevention
/// removed, trailing zeroes trimmed); `content` is set for the IDR/NON_IDR
/// NAL types that the LCEVC CBS parses.
#[derive(Clone, Debug, Default)]
pub(crate) struct LcevcUnit {
    pub type_: u32,
    pub data: Vec<u8>,
    pub content: Option<LcevcNal>,
}

// ---------------------------------------------------------------------------
// NAL unit splitting (h2645_parse.c / cbs_h2645.c)
// ---------------------------------------------------------------------------

/// `lcevc_parse_nal_header` over a checked bit reader: returns the NAL type
/// or `None` on error.
fn parse_nal_header(data: &[u8], size_bits: i64) -> Option<u32> {
    let mut index: i64 = 0;
    let size_in_bits_plus8 = size_bits + 8;
    let get_bit = |index: &mut i64| -> u32 {
        let byte = data
            .get((*index >> 3) as usize)
            .copied()
            .unwrap_or(0);
        let bit = u32::from((byte >> (7 - (*index & 7))) & 1);
        *index = (*index + 1).min(size_in_bits_plus8);
        bit
    };
    if get_bit(&mut index) != 0 {
        // forbidden_zero_bit
        return None;
    }
    if get_bit(&mut index) != 1 {
        // forbidden_one_bit
        return None;
    }
    let mut type_ = 0u32;
    for _ in 0..5 {
        type_ = (type_ << 1) | get_bit(&mut index);
    }
    Some(type_)
}

/// `ff_h2645_packet_split` for LCEVC (Annex B or NALFF).  Returns the units
/// with their RBSP data; the raw input offsets are not needed by the filter.
pub(crate) fn lcevc_packet_split(
    data: &[u8],
    nal_length_size: usize,
    mp4: bool,
) -> Result<Vec<LcevcUnit>, i32> {
    let length = data.len();
    let mut next_avc = if mp4 { 0usize } else { length };
    let mut pos = 0usize;
    let mut units: Vec<LcevcUnit> = Vec::new();

    while length - pos >= 4 {
        let mut skip_trailing_zeros = true;
        let extract_length;

        if pos == next_avc {
            // get_nalsize
            if pos + nal_length_size >= length {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut n = 0u32;
            for k in 0..nal_length_size {
                n = (n << 8) | u32::from(data[pos + k]);
            }
            pos += nal_length_size;
            if n == 0 || n as usize > length - pos {
                return Err(AVERROR_INVALIDDATA);
            }
            next_avc = pos + n as usize;
            extract_length = n as usize;
        } else {
            let buf_index = find_next_start_code(data, pos, next_avc);
            pos = if buf_index < 0 {
                length
            } else {
                pos + buf_index as usize
            };
            if pos >= length {
                if !units.is_empty() {
                    return Ok(units);
                }
                return Err(AVERROR_INVALIDDATA);
            }
            if pos >= next_avc {
                if pos > next_avc {
                    pos = length;
                }
                continue;
            }
            extract_length = (length - pos).min(next_avc - pos);
        }

        let src = &data[pos..pos + extract_length];
        let (nal_data, consumed) = h2645_extract_rbsp(src, extract_length, true);
        pos += consumed;

        if length - pos >= 4 && crate::rb32(&data[pos..]) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        // min_size = 1 + (codec_id == AV_CODEC_ID_HEVC)
        let size_bits = get_bit_length(&nal_data, 1, skip_trailing_zeros);
        if nal_data.is_empty() || size_bits <= 0 {
            continue;
        }

        let Some(type_) = parse_nal_header(&nal_data, size_bits) else {
            continue;
        };

        let mut size = nal_data.len();
        while size > 0 && nal_data[size - 1] == 0 {
            size -= 1;
        }
        if size == 0 {
            continue;
        }
        units.push(LcevcUnit {
            type_,
            data: nal_data[..size].to_vec(),
            content: None,
        });
    }

    Ok(units)
}

/// `cbs_lcevc_split_fragment` LVCC extradata path: parses the configuration
/// record and splits every array with 16-bit length prefixes.
pub(crate) fn split_lvcc_extradata(
    data: &[u8],
    nal_length_size: &mut usize,
) -> Result<Vec<LcevcUnit>, i32> {
    use crate::ByteReader;

    let mut gb = ByteReader::new(data);
    if gb.bytes_left() < 14 {
        return Err(AVERROR_INVALIDDATA);
    }

    let version = gb.get_byte();
    if version != 1 {
        return Err(AVERROR_INVALIDDATA);
    }

    gb.skip(3);
    *nal_length_size = (usize::from(gb.get_byte()) >> 6) + 1;

    gb.skip(9);
    let nb_arrays = gb.get_byte();

    let mut units = Vec::new();
    for _ in 0..nb_arrays {
        let _nal_unit_type = gb.get_byte() & 0x3f;
        let nb_nals = gb.get_be16();

        let start = gb.tell();
        for _ in 0..nb_nals {
            if gb.bytes_left() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = usize::from(gb.get_be16());
            if gb.bytes_left() < size as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip(size);
        }
        let end = gb.tell();

        units.extend(lcevc_packet_split(&data[start..end], 2, true)?);
    }
    Ok(units)
}

/// `ff_h2645_unit_requires_zero_byte` for LCEVC: only the first unit.
fn unit_requires_zero_byte(nal_unit_index: usize) -> bool {
    nal_unit_index == 0
}

/// `ff_cbs_h2645_assemble_fragment` for LCEVC.
pub(crate) fn assemble_fragment(units: &[LcevcUnit]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        if unit_requires_zero_byte(i) {
            out.push(0);
        }
        out.extend_from_slice(&[0, 0, 1]);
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
                    out.push(3);
                }
                zero_run = usize::from(b == 0);
            }
            out.push(b);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// NAL syntax (cbs_lcevc_syntax_template.c)
// ---------------------------------------------------------------------------

/// `cbs_read_multi_byte`.
fn read_multi_byte(r: &mut CbsReader) -> Result<u32, i32> {
    let mut value: u64 = 0;
    for _ in 0..10 {
        if r.bits_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let byte = r.get_bits(8);
        value = (value << 7) | u64::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            break;
        }
    }
    if value > u64::from(u32::MAX) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value as u32)
}

/// `cbs_write_multi_byte`.
fn write_multi_byte(w: &mut crate::h264_cbs::CbsWriter, value: u32) {
    let log2 = if value == 0 {
        0
    } else {
        31 - value.leading_zeros() as i32
    };
    let len = (log2 + 7) / 7;
    for i in (0..len).rev() {
        let mut byte = (value >> (7 * i)) & 0x7f;
        if i > 0 {
            byte |= 0x80;
        }
        w.put_bits(8, byte);
    }
}

/// `cbs_lcevc_read_nal`: header + Process Block list + trailing bits.
pub(crate) fn read_nal(data: &[u8]) -> Result<LcevcNal, i32> {
    let mut r = CbsReader::new(data);
    let mut nal = LcevcNal::default();

    // nal_unit_header
    r.fixed(1, 0)?; // forbidden_zero_bit
    r.fixed(1, 1)?; // forbidden_one_bit
    nal.nal_unit_type = r.ub(5)? as u8;
    let valid_type_mask = (1u32 << LCEVC_IDR_NUT) | (1u32 << LCEVC_NON_IDR_NUT);
    if (1u32 << nal.nal_unit_type) & valid_type_mask == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    nal.reserved_flag = r.ub(9)? as u16;

    // process_block_list
    loop {
        let payload_size_type = r.u(3, 0, 7)?;
        let payload_type = r.u(5, 0, 31)?;

        if payload_size_type == 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let payload_size = if payload_size_type == 7 {
            read_multi_byte(&mut r)?
        } else {
            payload_size_type
        };

        // There must be space remaining for the payload.
        if i64::from(payload_size) > i64::from(r.bits_left()) / 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut payload = Vec::with_capacity(payload_size as usize);
        for _ in 0..payload_size {
            payload.push(r.get_bits(8) as u8);
        }

        nal.blocks.push(LcevcProcessBlock {
            payload_type,
            payload_size,
            payload,
        });

        if !r.more_rbsp_data() {
            break;
        }
    }

    read_rbsp_trailing_bits(&mut r)?;

    Ok(nal)
}

/// `cbs_lcevc_write_nal`: header + Process Block list + trailing bits.
pub(crate) fn write_nal(nal: &LcevcNal) -> Result<Vec<u8>, i32> {
    let mut w = crate::h264_cbs::CbsWriter::new();

    // nal_unit_header
    w.fixed(1, 0)?;
    w.fixed(1, 1)?;
    w.ub(5, u32::from(nal.nal_unit_type))?;
    w.ub(9, u32::from(nal.reserved_flag))?;

    for block in &nal.blocks {
        let tmp = block.payload_size.min(7);
        let tmp = if tmp == 6 { 7 } else { tmp };
        w.u(3, tmp, 0, 7)?;
        w.u(5, block.payload_type, 0, 31)?;
        if tmp == 7 {
            write_multi_byte(&mut w, block.payload_size);
        }
        for &byte in &block.payload {
            w.put_bits(8, u32::from(byte));
        }
    }

    // rbsp_trailing_bits
    w.put_bits(1, 1);
    while w.put_bits_count() % 8 != 0 {
        w.put_bits(1, 0);
    }

    Ok(w.into_bytes())
}
