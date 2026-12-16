//! Shared MXF SMPTE-436M VBI/ANC helpers, ported from
//! `libavcodec/smpte_436m.c` and `libavcodec/smpte_436m.h` (release/9.1).
//!
//! These are the building blocks of the `eia608_to_smpte436m` and
//! `smpte436m_to_eia608` bitstream filters: the ANC packet structs, their
//! validation, the SMPTE 436M entry encoder/decoder with its iterator, and
//! the SMPTE 291M 8-bit payload encode/decode plus CTA-708 CDP extraction.

use crate::ByteReader;
use rustmpeg_util::error::{
    AVERROR_BUFFER_TOO_SMALL, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

/// `AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY`.
pub(crate) const ANC_PAYLOAD_CAPACITY: usize = 0xFF;
/// `AV_SMPTE_436M_CODED_ANC_SAMPLE_CAPACITY`.
pub(crate) const CODED_ANC_SAMPLE_CAPACITY: usize = ANC_PAYLOAD_CAPACITY + 4;
/// `AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY`.
pub(crate) const CODED_ANC_PAYLOAD_CAPACITY: usize =
    ((CODED_ANC_SAMPLE_CAPACITY + 2) / 3) * 4;

/// `AV_SMPTE_291M_ANC_DID_CTA_708`.
pub(crate) const ANC_DID_CTA_708: u8 = 0x61;
/// `AV_SMPTE_291M_ANC_SDID_CTA_708`.
pub(crate) const ANC_SDID_CTA_708: u8 = 0x1;

/// `AVSmpte436mWrappingType` values.
pub mod wrapping_type {
    pub const VANC_FRAME: u8 = 1;
    pub const VANC_FIELD_1: u8 = 2;
    pub const VANC_FIELD_2: u8 = 3;
    pub const VANC_PROGRESSIVE_FRAME: u8 = 4;
    pub const HANC_FRAME: u8 = 0x11;
    pub const HANC_FIELD_1: u8 = 0x12;
    pub const HANC_FIELD_2: u8 = 0x13;
    pub const HANC_PROGRESSIVE_FRAME: u8 = 0x14;
}

/// `AVSmpte436mPayloadSampleCoding` values.
pub mod sample_coding {
    pub const ONE_BIT_LUMA: u8 = 1;
    pub const ONE_BIT_COLOR_DIFF: u8 = 2;
    pub const ONE_BIT_LUMA_AND_COLOR_DIFF: u8 = 3;
    pub const EIGHT_BIT_LUMA: u8 = 4;
    pub const EIGHT_BIT_COLOR_DIFF: u8 = 5;
    pub const EIGHT_BIT_LUMA_AND_COLOR_DIFF: u8 = 6;
    pub const TEN_BIT_LUMA: u8 = 7;
    pub const TEN_BIT_COLOR_DIFF: u8 = 8;
    pub const TEN_BIT_LUMA_AND_COLOR_DIFF: u8 = 9;
    pub const EIGHT_BIT_LUMA_WITH_PARITY_ERROR: u8 = 10;
    pub const EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR: u8 = 11;
    pub const EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR: u8 = 12;
}

/// `AVSmpte291mAnc8bit`.
#[derive(Clone, Copy)]
pub(crate) struct Anc8bit {
    pub did: u8,
    pub sdid_or_dbn: u8,
    pub data_count: u8,
    pub payload: [u8; ANC_PAYLOAD_CAPACITY],
    pub checksum: u8,
}

impl Default for Anc8bit {
    fn default() -> Self {
        Self {
            did: 0,
            sdid_or_dbn: 0,
            data_count: 0,
            payload: [0; ANC_PAYLOAD_CAPACITY],
            checksum: 0,
        }
    }
}

/// `AVSmpte436mCodedAnc`.
#[derive(Clone, Copy)]
pub(crate) struct CodedAnc {
    pub line_number: u16,
    pub wrapping_type: u8,
    pub payload_sample_coding: u8,
    pub payload_sample_count: u16,
    pub payload_array_length: u32,
    pub payload: [u8; CODED_ANC_PAYLOAD_CAPACITY],
}

impl Default for CodedAnc {
    fn default() -> Self {
        Self {
            line_number: 0,
            wrapping_type: 0,
            payload_sample_coding: 0,
            payload_sample_count: 0,
            payload_array_length: 0,
            payload: [0; CODED_ANC_PAYLOAD_CAPACITY],
        }
    }
}

/// `validate_smpte_436m_anc_wrapping_type`.
fn validate_wrapping_type(wt: u8) -> i32 {
    match wt {
        wrapping_type::VANC_FRAME
        | wrapping_type::VANC_FIELD_1
        | wrapping_type::VANC_FIELD_2
        | wrapping_type::VANC_PROGRESSIVE_FRAME
        | wrapping_type::HANC_FRAME
        | wrapping_type::HANC_FIELD_1
        | wrapping_type::HANC_FIELD_2
        | wrapping_type::HANC_PROGRESSIVE_FRAME => 0,
        _ => AVERROR_INVALIDDATA,
    }
}

/// `validate_smpte_436m_anc_payload_sample_coding`.
fn validate_sample_coding(payload_sample_coding: u8) -> i32 {
    match payload_sample_coding {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => {
            // not allowed for ANC packets
            AVERROR_INVALIDDATA
        }
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => 0,
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_436m_coded_anc_payload_size`.
pub(crate) fn coded_anc_payload_size(sample_coding_: u8, sample_count: u16) -> i32 {
    if usize::from(sample_count) > CODED_ANC_SAMPLE_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    match sample_coding_ {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            // "The Payload Byte Array shall be padded to achieve UInt32
            // alignment."
            (i32::from(sample_count) + 3) & -4
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => {
            // encoded with 3 10-bit samples in a UInt32.
            4 * ((i32::from(sample_count) + 2) / 3)
        }
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_436m_coded_anc_validate`.
pub(crate) fn coded_anc_validate(anc: &CodedAnc) -> i32 {
    let ret = validate_wrapping_type(anc.wrapping_type);
    if ret < 0 {
        return ret;
    }
    let ret = validate_sample_coding(anc.payload_sample_coding);
    if ret < 0 {
        return ret;
    }
    if anc.payload_array_length as usize > CODED_ANC_PAYLOAD_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    let ret = coded_anc_payload_size(anc.payload_sample_coding, anc.payload_sample_count);
    if ret < 0 {
        return ret;
    }
    if (anc.payload_array_length as i32) < ret {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `SMPTE_436M_ANC_ENTRY_HEADER_SIZE`.
const ANC_ENTRY_HEADER_SIZE: usize = 2 + 1 + 1 + 2 + 4 + 4;

/// `smpte_436m_anc_decode_entry`: returns the number of read bytes or a
/// negative AVERROR.
fn anc_decode_entry(input: &[u8], anc: &mut CodedAnc) -> i32 {
    if ANC_ENTRY_HEADER_SIZE > input.len() {
        return AVERROR_INVALIDDATA;
    }
    let mut in_pos = 0usize;
    let mut needed_size = ANC_ENTRY_HEADER_SIZE;
    anc.line_number = crate::rb16(&input[in_pos..]);
    in_pos += 2;
    anc.wrapping_type = input[in_pos];
    in_pos += 1;
    anc.payload_sample_coding = input[in_pos];
    in_pos += 1;
    anc.payload_sample_count = crate::rb16(&input[in_pos..]);
    in_pos += 2;
    anc.payload_array_length = crate::rb32(&input[in_pos..]);
    in_pos += 4;
    let payload_array_element_size = crate::rb32(&input[in_pos..]);
    in_pos += 4;
    if payload_array_element_size != 1 {
        return AVERROR_INVALIDDATA;
    }
    needed_size = needed_size.wrapping_add(anc.payload_array_length as usize);
    if needed_size > input.len() {
        return AVERROR_INVALIDDATA;
    }
    if anc.payload_array_length as usize > CODED_ANC_PAYLOAD_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    anc.payload[..anc.payload_array_length as usize]
        .copy_from_slice(&input[in_pos..in_pos + anc.payload_array_length as usize]);
    let ret = coded_anc_validate(anc);
    if ret < 0 {
        return ret;
    }
    needed_size as i32
}

/// `smpte_436m_anc_encode_entry`: returns the number of written bytes, the
/// would-be size when `out` is None, or a negative AVERROR.
fn anc_encode_entry(out: Option<&mut [u8]>, anc: &CodedAnc) -> i32 {
    if anc.payload_array_length as usize > CODED_ANC_PAYLOAD_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    let needed_size = ANC_ENTRY_HEADER_SIZE + anc.payload_array_length as usize;
    let Some(out) = out else {
        return needed_size as i32;
    };
    if needed_size > out.len() {
        return AVERROR_BUFFER_TOO_SMALL;
    }
    out[0..2].copy_from_slice(&anc.line_number.to_be_bytes());
    out[2] = anc.wrapping_type;
    out[3] = anc.payload_sample_coding;
    out[4..6].copy_from_slice(&anc.payload_sample_count.to_be_bytes());
    out[6..10].copy_from_slice(&anc.payload_array_length.to_be_bytes());
    out[10..14].copy_from_slice(&1u32.to_be_bytes()); // payload_array_element_size
    out[14..14 + anc.payload_array_length as usize]
        .copy_from_slice(&anc.payload[..anc.payload_array_length as usize]);
    needed_size as i32
}

/// `av_smpte_436m_anc_encode`: encodes `anc_packets` into `out` (when given),
/// returning the number of bytes needed.
pub(crate) fn anc_encode(out: Option<&mut [u8]>, anc_packets: &[CodedAnc]) -> i32 {
    let anc_packet_count = anc_packets.len();
    if anc_packet_count >= (1usize << 16) {
        return AVERROR_INVALIDDATA;
    }
    let mut needed_size = 2i32;
    let mut out = out;
    let mut size_left: usize;
    match out.as_deref_mut() {
        Some(buf) => {
            if buf.len() < 2 {
                return AVERROR_BUFFER_TOO_SMALL;
            }
            buf[0..2].copy_from_slice(&(anc_packet_count as u16).to_be_bytes());
            size_left = buf.len() - 2;
        }
        None => size_left = 0,
    }
    let mut written = 2usize;
    for anc in anc_packets {
        let ret = match out.as_deref_mut() {
            Some(buf) => anc_encode_entry(Some(&mut buf[written..written + size_left]), anc),
            None => anc_encode_entry(None, anc),
        };
        if ret < 0 {
            return ret;
        }
        needed_size += ret;
        if out.is_some() {
            size_left -= ret as usize;
            written += ret as usize;
        }
    }
    needed_size
}

/// `AVSmpte436mAncIterator`.
pub(crate) struct AncIterator<'a> {
    anc_packets_left: u16,
    size_left: i64,
    data: &'a [u8],
    pos: usize,
}

/// `av_smpte_436m_anc_iter_init`.
pub(crate) fn anc_iter_init(data: &[u8]) -> Result<AncIterator<'_>, i32> {
    if data.len() < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let iter = AncIterator {
        anc_packets_left: crate::rb16(data),
        size_left: data.len() as i64 - 2,
        data,
        pos: 2,
    };
    if i64::from(iter.anc_packets_left) > iter.size_left {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(iter)
}

impl AncIterator<'_> {
    /// `av_smpte_436m_anc_iter_next`: `Ok(None)` at AVERROR_EOF.
    pub(crate) fn next(&mut self) -> Result<Option<CodedAnc>, i32> {
        if self.anc_packets_left == 0 {
            return Ok(None); // AVERROR_EOF
        }
        self.anc_packets_left -= 1;
        let mut anc = CodedAnc::default();
        let ret = anc_decode_entry(&self.data[self.pos..], &mut anc);
        if ret < 0 {
            self.anc_packets_left = 0;
            return Err(ret);
        }
        self.pos += ret as usize;
        self.size_left -= i64::from(ret);
        Ok(Some(anc))
    }
}

/// `av_smpte_291m_anc_8bit_fill_checksum` (8-bit wrapping sum).
pub(crate) fn anc_8bit_fill_checksum(anc: &mut Anc8bit) {
    let mut checksum = anc
        .did
        .wrapping_add(anc.sdid_or_dbn)
        .wrapping_add(anc.data_count);
    for i in 0..anc.data_count as usize {
        checksum = checksum.wrapping_add(anc.payload[i]);
    }
    anc.checksum = checksum;
}

/// `av_smpte_291m_anc_8bit_get_sample_count`.
pub(crate) fn anc_8bit_get_sample_count(anc: &Anc8bit, sample_coding_: u8) -> i32 {
    match sample_coding_ {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            // 3 for did, sdid_or_dbn, and data_count; checksum isn't stored
            // in 8-bit modes
            3 + i32::from(anc.data_count)
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => AVERROR_PATCHWELCOME, // AVERROR_PATCHWELCOME
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_291m_anc_8bit_encode`.
pub(crate) fn anc_8bit_encode(
    out: &mut CodedAnc,
    line_number: u16,
    wrapping_type_: u8,
    sample_coding_: u8,
    payload: &Anc8bit,
) -> i32 {
    out.line_number = line_number;
    out.wrapping_type = wrapping_type_;
    out.payload_sample_coding = sample_coding_;

    let ret = anc_8bit_get_sample_count(payload, sample_coding_);
    if ret < 0 {
        return ret;
    }
    out.payload_sample_count = ret as u16;

    let ret = coded_anc_payload_size(sample_coding_, out.payload_sample_count);
    if ret < 0 {
        return ret;
    }
    out.payload_array_length = ret as u32;

    match sample_coding_ {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            // fill trailing padding with zeros
            let len = out.payload_array_length as usize;
            debug_assert!(len >= 4);
            out.payload[len - 4..len].fill(0);

            out.payload[0] = payload.did;
            out.payload[1] = payload.sdid_or_dbn;
            out.payload[2] = payload.data_count;

            out.payload[3..3 + payload.data_count as usize]
                .copy_from_slice(&payload.payload[..payload.data_count as usize]);
            0
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => AVERROR_PATCHWELCOME, // AVERROR_PATCHWELCOME
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_291m_anc_8bit_decode`.
pub(crate) fn anc_8bit_decode(
    out: &mut Anc8bit,
    sample_coding_: u8,
    sample_count: u16,
    payload: &[u8],
) -> i32 {
    match sample_coding_ {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            if sample_count < 3 {
                return AVERROR_INVALIDDATA;
            }
            let mut p = 0usize;
            out.did = payload[p];
            p += 1;
            out.sdid_or_dbn = payload[p];
            p += 1;
            out.data_count = payload[p];
            p += 1;
            if i32::from(sample_count) < i32::from(out.data_count) + 3 {
                return AVERROR_INVALIDDATA;
            }
            out.payload[..out.data_count as usize]
                .copy_from_slice(&payload[p..p + out.data_count as usize]);
            // the checksum isn't stored in 8-bit mode, so calculate it.
            anc_8bit_fill_checksum(out);
            0
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => AVERROR_PATCHWELCOME, // AVERROR_PATCHWELCOME
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_291m_anc_8bit_extract_cta_708`: returns `cc_count`, `EAGAIN`
/// when the packet is not a CTA-708 ANC packet, or another error.
/// `cc_data`, when given, must have room for `3 * cc_count` bytes.
pub(crate) fn anc_8bit_extract_cta_708(
    anc: &Anc8bit,
    cc_data: Option<&mut [u8]>,
) -> Result<i32, i32> {
    if anc.did != ANC_DID_CTA_708 || anc.sdid_or_dbn != ANC_SDID_CTA_708 {
        return Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN);
    }
    let mut gb = ByteReader::new(&anc.payload[..anc.data_count as usize]);
    // based on Caption Distribution Packet (CDP) Definition
    let cdp_identifier = gb.get_be16();
    if cdp_identifier != 0x9669 {
        // CDPs always have this value
        return Err(AVERROR_INVALIDDATA);
    }
    gb.get_byte(); // cdp_length
    gb.get_byte(); // cdp_frame_rate and reserved
    gb.get_byte(); // flags
    gb.get_be16(); // cdp_hdr_sequence_cntr
    let mut section_id = u32::from(gb.get_byte());

    const TIME_CODE_SECTION_ID: u32 = 0x71;
    if section_id == TIME_CODE_SECTION_ID {
        gb.skip(4); // skip time code section
        section_id = u32::from(gb.get_byte());
    }
    const CC_DATA_SECTION_ID: u32 = 0x72;
    if section_id == CC_DATA_SECTION_ID {
        if gb.bytes_left() < 1 {
            return Err(AVERROR_INVALIDDATA); // "not enough bytes in cdp"
        }
        // 0x1F for lower 5 bits, upper 3 bits are marker bits
        let cc_count = u32::from(gb.get_byte()) & 0x1F;
        let data_length = cc_count as usize * 3; // EIA-608/CTA-708 triples are 3 bytes long
        if gb.bytes_left() < data_length as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(cc_data) = cc_data {
            gb.get_bufferu(&mut cc_data[..data_length]);
        }
        return Ok(cc_count as i32);
    }
    Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN)
}
