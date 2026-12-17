//! `filter_units` bitstream filter (`libavcodec/bsf/filter_units.c`,
//! release/9.1).
//!
//! Removes or keeps coded bitstream units by type (`remove_types` /
//! `pass_types`, with `<start>-<end>` ranges and `|` separators parsed with
//! C `strtol(..., 0)` syntax) and optionally discards whole pictures
//! (`discard`, `discard_flags`).
//!
//! This port implements the H.264 part of the Coded Bitstream layer the C
//! filter drives:
//!
//! * `ff_h2645_packet_split` + `ff_h2645_extract_rbsp`
//!   (`libavcodec/h2645_parse.c`): Annex B start-code splitting, emulation
//!   prevention removal, trailing-zero handling and NAL header parsing;
//! * `ff_cbs_h2645_fragment_add_nals` and `ff_cbs_h2645_assemble_fragment`
//!   (`libavcodec/cbs_h2645.c`), including the re-insertion of emulation
//!   prevention bytes and the zero-byte rule of H.264 Annex B;
//! * `cbs_h264_split_fragment` (`libavcodec/cbs_h264.c`) for `avcC`
//!   extradata, and the `cbs_h264_discarded_nal_unit` decisions
//!   (`discard`).
//!
//! As in C, with `discard == AVDISCARD_NONE` units are not decomposed: their
//! data is carried verbatim (minus trailing zeroes) and reassembled. With a
//! non-NONE `discard` value C decomposes every unit and re-serialises it; this
//! port keeps the raw unit data instead (documented limit), while applying
//! the same discard decisions. Slice types are read on demand from the RBSP
//! (`first_mb_in_slice`, `slice_type`).
//!
//! Supported codec: H.264 (`AV_CODEC_ID_H264`), Annex B and length-prefixed
//! (after `avcC` extradata). Other codecs of `ff_cbs_all_codec_ids` return
//! `AVERROR(EINVAL)` from `init`.
//!
//! `init` may rewrite the extradata (`ff_cbs_write_extradata`); the result is
//! exposed through [`FilterUnitsBsf::extradata_out`].

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

/// `AVDISCARD_*` (libavcodec/defs.h).
pub mod avdiscard {
    pub const NONE: i32 = -16;
    pub const DEFAULT: i32 = 0;
    pub const NONREF: i32 = 8;
    pub const BIDIR: i32 = 16;
    pub const NONINTRA: i32 = 24;
    pub const NONKEY: i32 = 32;
    pub const ALL: i32 = 48;
}

/// `DISCARD_FLAG_*` (libavcodec/cbs.h).
pub mod discard_flag {
    pub const NONE: i32 = 0;
    pub const KEEP_NON_VCL: i32 = 1;
}

const H264_NAL_SLICE: u32 = 1;
const H264_NAL_IDR_SLICE: u32 = 5;
const H264_NAL_SPS: u32 = 7;
const H264_NAL_PPS: u32 = 8;
const H264_NAL_AUXILIARY_SLICE: u32 = 19;

/// `ff_ctz(v)` for a non-zero byte.
fn ff_ctz(v: u8) -> u32 {
    v.trailing_zeros()
}

/// One NAL unit of the CBS fragment: `type`, `data` (RBSP bytes with
/// emulation prevention removed and trailing zeroes trimmed), plus the
/// `ref_idc` the H.264 header carries.
#[derive(Debug, Clone)]
pub(crate) struct NalUnit {
    pub(crate) type_: u32,
    pub(crate) ref_idc: u8,
    pub(crate) data: Vec<u8>,
}

/// `ff_h2645_extract_rbsp` (single-NAL case): removes emulation prevention
/// bytes and stops at the next start code. Returns `(data, consumed)`, where
/// `consumed` is the number of input bytes belonging to this NAL.
pub(crate) fn h2645_extract_rbsp(src: &[u8], length_in: usize, small_padding: bool) -> (Vec<u8>, usize) {
    let mut length = length_in;
    let mut i: usize = 0;

    // Find the first zero or an escaped zero / next start code.
    while i + 1 < length {
        if src[i] != 0 {
            i += 2;
            continue;
        }
        if i > 0 && src[i - 1] == 0 {
            i -= 1;
        }
        if i + 2 < length && src[i + 1] == 0 && (src[i + 2] == 3 || src[i + 2] == 1) {
            if src[i + 2] == 1 {
                // startcode, so we must be past the end
                length = i;
            }
            break;
        }
        i += 2;
    }

    if i >= length.saturating_sub(1) && small_padding {
        // no escaped 0
        return (src[..length].to_vec(), length);
    } else if i > length {
        i = length;
    }

    let mut dst: Vec<u8> = Vec::with_capacity(length);
    dst.extend_from_slice(&src[..i]);
    let mut si = i;
    let mut hit_nsc = false;
    while si + 2 < length {
        // remove escapes (very rare 1:2^22)
        if src[si + 2] > 3 {
            dst.push(src[si]);
            si += 1;
            dst.push(src[si]);
            si += 1;
        } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
            if src[si + 2] == 3 {
                // escape
                dst.push(0);
                dst.push(0);
                si += 3;
                continue;
            } else {
                // next start code (C: goto nsc)
                hit_nsc = true;
                break;
            }
        }
        dst.push(src[si]);
        si += 1;
    }
    if !hit_nsc {
        while si < length {
            dst.push(src[si]);
            si += 1;
        }
    }
    (dst, si)
}

/// `get_bit_length` (h2645_parse.c). Negative results are errors.
pub(crate) fn get_bit_length(data: &[u8], min_size: usize, skip_trailing_zeros: bool) -> i64 {
    let mut size = data.len();
    let mut trailing_padding = 0i64;

    while skip_trailing_zeros && size > 0 && data[size - 1] == 0 {
        size -= 1;
    }
    if size == 0 {
        return 0;
    }
    if size <= min_size {
        if data.len() < min_size {
            return AVERROR_INVALIDDATA as i64;
        }
        size = min_size;
    } else {
        let v = data[size - 1];
        // remove the stop bit and following trailing zeros, or nothing for
        // damaged bitstreams
        if v != 0 {
            trailing_padding = i64::from(ff_ctz(v)) + 1;
        }
    }
    if size > i32::MAX as usize / 8 {
        return averror(34) as i64; // AVERROR(ERANGE)
    }
    size as i64 * 8 - trailing_padding
}

/// `find_next_start_code` (h2645_parse.c), absolute positions. Returns a
/// negative value when `next_avc < pos` (C pointer difference), which the
/// caller turns into a `bytestream2_skip` to the end of the buffer.
pub(crate) fn find_next_start_code(buf: &[u8], pos: usize, next_avc: usize) -> i64 {
    if pos + 3 >= next_avc {
        return next_avc as i64 - pos as i64;
    }
    let mut i = 0usize;
    while pos + i + 3 < next_avc {
        if buf[pos + i] == 0 && buf[pos + i + 1] == 0 && buf[pos + i + 2] == 1 {
            break;
        }
        i += 1;
    }
    i as i64 + 3
}

/// `ff_h2645_packet_split` for H.264, both Annex B (`mp4 == false`) and
/// length-prefixed (`mp4 == true`, `nal_length_size` from `avcC`).
pub(crate) fn h2645_packet_split(
    data: &[u8],
    nal_length_size: usize,
    mp4: bool,
) -> Result<Vec<NalUnit>, i32> {
    let length = data.len();
    let next_avc_limit = if mp4 { 0usize } else { length };
    let mut next_avc = next_avc_limit;
    let mut pos = 0usize;
    let mut units: Vec<NalUnit> = Vec::new();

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

        let size_bits = get_bit_length(&nal_data, 1, skip_trailing_zeros);
        // C: if (nal->size <= 0 || nal->size_bits <= 0) continue;
        // (negative get_bit_length results are skipped, not propagated)
        if nal_data.is_empty() || size_bits <= 0 {
            continue;
        }

        // h264_parse_nal_header
        let b = nal_data[0];
        if b >> 7 != 0 {
            // forbidden_zero_bit
            continue;
        }
        let ref_idc = (b >> 5) & 3;
        let type_ = u32::from(b & 0x1f);

        // ff_cbs_h2645_fragment_add_nals: remove trailing zeroes.
        let mut size = nal_data.len();
        while size > 0 && nal_data[size - 1] == 0 {
            size -= 1;
        }
        if size == 0 {
            continue;
        }
        units.push(NalUnit {
            type_,
            ref_idc,
            data: nal_data[..size].to_vec(),
        });
    }

    Ok(units)
}

/// `ff_h2645_unit_requires_zero_byte` for H.264.
fn h2645_unit_requires_zero_byte(type_: u32, nal_unit_index: usize) -> bool {
    // Section B.1.2 in H.264.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return true;
    }
    type_ == H264_NAL_SPS || type_ == H264_NAL_PPS
}

/// `ff_cbs_h2645_assemble_fragment` for H.264.
pub(crate) fn h2645_assemble_fragment(units: &[NalUnit]) -> Vec<u8> {
    let mut data: Vec<u8> = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        if h2645_unit_requires_zero_byte(unit.type_, i) {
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

/// `cbs_h264_split_fragment` for `avcC` extradata: parses the SPS and PPS
/// arrays into NAL units and stores `nal_length_size` (`h2645->mp4 = 1`).
/// Like C, the SPS/PPS arrays are always read with a 16-bit length prefix
/// (`ff_h2645_packet_split(..., 2, ...)`), whatever `avcC` declares for
/// packets.
pub(crate) fn split_avcc_extradata(data: &[u8], nal_length_size: &mut usize) -> Result<Vec<NalUnit>, i32> {
    let mut pos = 0usize;
    let left = |pos: usize| data.len() as i64 - pos as i64;
    if left(pos) < 6 {
        return Err(AVERROR_INVALIDDATA);
    }
    let version = data[pos];
    pos += 1;
    if version != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    pos += 3;
    *nal_length_size = usize::from(data[pos] & 3) + 1;
    pos += 1;

    let mut units = Vec::new();

    // SPS array.
    let mut count = i64::from(data[pos] & 0x1f);
    pos += 1;
    let start = pos;
    for _ in 0..count {
        if left(pos) < 2 * count {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = u64::from(crate::rb16(&data[pos..]));
        pos += 2;
        if left(pos) < size as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += size as usize;
        count -= 1;
    }
    let end = pos;
    units.extend(h2645_packet_split(
        &data[start..end],
        2, // C: ff_h2645_packet_split(..., 2, ...) for the avcC arrays
        true,
    )?);

    // PPS array.
    // C reads the count with bytestream2_get_byte (checked: clamps to the end
    // and returns 0 when the avcC is exhausted), so a missing byte is count 0.
    let mut count = if left(pos) < 1 {
        0
    } else {
        let c = i64::from(data[pos]);
        pos += 1;
        c
    };
    let start = pos;
    for _ in 0..count {
        if left(pos) < 2 * count {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = u64::from(crate::rb16(&data[pos..]));
        pos += 2;
        if left(pos) < size as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += size as usize;
        count -= 1;
    }
    let end = pos;
    units.extend(h2645_packet_split(
        &data[start..end],
        2, // C: ff_h2645_packet_split(..., 2, ...) for the avcC arrays
        true,
    )?);

    Ok(units)
}

/// `CodedBitstreamUnitType` list parser (`filter_units_make_type_list`):
/// C `strtol(.., 0)` numbers, `a-b` ranges (which, exactly like C, also
/// append `b` on the next iteration) and `|` separators.
fn make_type_list(list_string: &str) -> Result<Vec<u32>, i32> {
    let bytes = list_string.as_bytes();
    // The C function walks the string twice: pass 1 only counts to size the
    // allocation, pass 2 fills it. The final contents are the second walk.
    let mut count = 0usize;
    walk_types(bytes, |_| count += 1)?;
    let mut list = Vec::with_capacity(count);
    walk_types(bytes, |v| list.push(v))?;
    Ok(list)
}

/// One pass of the C `for (str = list_string; *str;)` loop.
fn walk_types(bytes: &[u8], mut emit: impl FnMut(u32)) -> Result<(), i32> {
    let mut str_pos = 0usize;
    while str_pos < bytes.len() && bytes[str_pos] != 0 {
        let (value, value_end) = c_strtol(bytes, str_pos);
        if value_end == str_pos {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        str_pos = value_end;
        if bytes.get(str_pos) == Some(&b'-') {
            str_pos += 1;
            let (range_end, range_end_pos) = c_strtol(bytes, str_pos);
            if range_end_pos == str_pos {
                return Err(averror(22));
            }
            // NOTE: `str_pos` is deliberately not advanced past the range
            // end: C leaves `str` pointing at it, so the next iteration
            // parses range_end again and appends it.
            let mut v = value;
            while v < range_end {
                emit(v as u32);
                v += 1;
            }
        } else {
            emit(value as u32);
        }
        if bytes.get(str_pos) == Some(&b'|') {
            str_pos += 1;
        }
    }
    Ok(())
}

/// C `strtol(s, &end, 0)` on a byte string starting at `pos`.
/// Returns `(value, end_pos)`; `end_pos == pos` when no conversion happened.
fn c_strtol(bytes: &[u8], pos: usize) -> (i64, usize) {
    let mut i = pos;
    // skip whitespace
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let start_digits = i;
    let mut base = 10u32;
    if i < bytes.len() && bytes[i] == b'0' {
        if i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
            base = 16;
            i += 2;
        } else {
            base = 8;
        }
    }
    let mut value: i64 = 0;
    let mut any = false;
    while i < bytes.len() {
        let d = match bytes[i] {
            b'0'..=b'9' => u32::from(bytes[i] - b'0'),
            b'a'..=b'f' => u32::from(bytes[i] - b'a') + 10,
            b'A'..=b'F' => u32::from(bytes[i] - b'A') + 10,
            _ => 99,
        };
        if d >= base {
            break;
        }
        any = true;
        value = value.saturating_mul(i64::from(base)).saturating_add(i64::from(d));
        i += 1;
    }
    if !any {
        // no digits: C does not consume the sign either
        return (0, pos);
    }
    let _ = start_digits;
    (if neg { -value } else { value }, i)
}

/// The `filter_units` bitstream filter.
#[derive(Debug, Clone)]
pub struct FilterUnitsBsf {
    /// `pass_types` option (or `remove_types`).
    pass_types: Option<String>,
    remove_types: Option<String>,
    /// `discard` option (enum AVDiscard, default AVDISCARD_NONE).
    discard: i32,
    /// `discard_flags` option.
    discard_flags: i32,

    mode: Mode,
    type_list: Vec<u32>,
    passthrough: bool,

    // CodedBitstreamH2645Context state
    mp4: bool,
    nal_length_size: usize,
    extradata_out: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Noop,
    Pass,
    Remove,
}

impl Default for FilterUnitsBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl FilterUnitsBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pass_types: None,
            remove_types: None,
            discard: avdiscard::NONE,
            discard_flags: discard_flag::NONE,
            mode: Mode::Noop,
            type_list: Vec::new(),
            passthrough: false,
            mp4: false,
            nal_length_size: 0,
            extradata_out: Vec::new(),
        }
    }

    /// `pass_types` option.
    #[must_use]
    pub fn pass_types(mut self, list: &str) -> Self {
        self.pass_types = Some(list.to_owned());
        self
    }

    /// `remove_types` option.
    #[must_use]
    pub fn remove_types(mut self, list: &str) -> Self {
        self.remove_types = Some(list.to_owned());
        self
    }

    /// `discard` option (`AVDISCARD_*`).
    #[must_use]
    pub fn discard(mut self, discard: i32) -> Self {
        self.discard = discard;
        self
    }

    /// `discard_flags` option.
    #[must_use]
    pub fn discard_flags(mut self, flags: i32) -> Self {
        self.discard_flags = flags;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `ff_cbs_read_packet` for H.264.
    fn read_packet(&self, data: &[u8]) -> Result<Vec<NalUnit>, i32> {
        h2645_packet_split(data, self.nal_length_size, self.mp4)
    }

    /// `cbs_h264_discarded_nal_unit` (returns true when the unit is dropped).
    fn discarded_unit(&self, unit: &NalUnit, i: usize, nb_units: usize) -> bool {
        let skip = self.discard;
        if skip <= avdiscard::DEFAULT {
            return false;
        }
        // keep non-VCL
        if unit.type_ != H264_NAL_SLICE
            && unit.type_ != H264_NAL_IDR_SLICE
            && unit.type_ != H264_NAL_AUXILIARY_SLICE
        {
            return false;
        }
        if skip >= avdiscard::ALL {
            return true;
        }
        if skip >= avdiscard::NONKEY && unit.type_ != H264_NAL_IDR_SLICE {
            return true;
        }
        if skip >= avdiscard::NONREF && unit.ref_idc == 0 {
            return true;
        }
        let Some(slice_type) = parse_slice_type(&unit.data) else {
            return false;
        };
        let slice_type_i = slice_type % 5 == 2;
        let slice_type_b = slice_type % 5 == 1;
        let slice_type_si = slice_type % 5 == 4;
        if skip >= avdiscard::BIDIR && slice_type_b {
            return true;
        }
        if skip >= avdiscard::NONINTRA && !slice_type_i && !slice_type_si {
            return true;
        }
        let _ = (i, nb_units);
        false
    }

    /// `ff_cbs_discard_units`.
    fn discard_units(&self, units: &mut Vec<NalUnit>) {
        if self.discard <= avdiscard::DEFAULT {
            return;
        }
        let nb = units.len();
        for i in (0..nb).rev() {
            if i >= units.len() {
                continue;
            }
            if self.discarded_unit(&units[i], i, nb) {
                if self.discard_flags & discard_flag::KEEP_NON_VCL == 0 {
                    // discard all units
                    units.clear();
                    return;
                }
                units.remove(i);
            }
        }
    }
}

/// Reads `first_mb_in_slice` and `slice_type` (the first two ue(v) codes of a
/// slice header) from an unescaped slice NAL (header byte included).
fn parse_slice_type(data: &[u8]) -> Option<i64> {
    if data.len() < 2 {
        return None;
    }
    // skip the NAL unit header; CBS parses the slice header after it.
    let mut gb = GetBitContext::init_get_bits(&data[1..]);
    let _first_mb_in_slice = rustmpeg_bitstream::get_ue_golomb_long(&mut gb);
    let slice_type = rustmpeg_bitstream::get_ue_golomb_long(&mut gb);
    Some(i64::from(slice_type))
}

impl BitstreamFilter for FilterUnitsBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_H264 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        // AVBSFContext.par_out starts as a copy of par_in.
        self.extradata_out = par.extradata.clone();
        if self.pass_types.is_some() && self.remove_types.is_some() {
            // "Exactly one of pass_types or remove_types is required."
            return Err(averror(22));
        }
        if let Some(list) = &self.pass_types {
            self.mode = Mode::Pass;
            self.type_list = make_type_list(list)?;
        } else if let Some(list) = &self.remove_types {
            self.mode = Mode::Remove;
            self.type_list = make_type_list(list)?;
        } else if self.discard == avdiscard::NONE {
            self.passthrough = true;
            return Ok(());
        }

        if !par.extradata.is_empty() {
            let units = if par.extradata[0] != 0 {
                // AVCC header.
                self.mp4 = true;
                let mut nls = 0usize;
                let units = split_avcc_extradata(&par.extradata, &mut nls)?;
                self.nal_length_size = nls;
                units
            } else {
                // Annex B.
                h2645_packet_split(&par.extradata, 0, self.mp4)?
            };
            self.extradata_out = h2645_assemble_fragment(&units);
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if self.passthrough {
            return Ok(Some(packet.clone()));
        }

        let mut units = match self.read_packet(packet.data()) {
            Ok(u) => u,
            Err(e) => return Err(e),
        };

        if self.discard > avdiscard::DEFAULT {
            self.discard_units(&mut units);
        }

        if self.mode != Mode::Noop {
            let mut i = units.len() as i64 - 1;
            while i >= 0 {
                let mut j = 0usize;
                while j < self.type_list.len() {
                    if units[i as usize].type_ == self.type_list[j] {
                        break;
                    }
                    j += 1;
                }
                let remove = match self.mode {
                    Mode::Remove => j < self.type_list.len(),
                    Mode::Pass => j >= self.type_list.len(),
                    Mode::Noop => false,
                };
                if remove {
                    units.remove(i as usize);
                }
                i -= 1;
            }
        }

        if units.is_empty() {
            // Don't return packets with nothing in them.
            return Ok(None); // AVERROR(EAGAIN)
        }

        let out = h2645_assemble_fragment(&units);
        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "filter_units"
    }
}
