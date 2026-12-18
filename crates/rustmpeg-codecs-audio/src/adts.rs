//! AAC ADTS header parsing - literal port of `libavcodec/adts_header.c` and
//! `libavcodec/adts_parser.c`.
//!
//! ADTS frames start with a 7-byte header (syncword `0xFFF`, profile,
//! sample-rate index, channel configuration, frame length, ...). The parse
//! routines fill [`AacAdtsHeaderInfo`] and return the frame length in bytes,
//! or one of the `AAC_PARSE_ERROR_*` codes. `AV_AAC_ADTS_HEADER_SIZE` bytes
//! are always consumed from the reader, including on error.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::aacenc_tables::MPEG4_SAMPLE_RATES;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::AVERROR_INVALIDDATA;

/// `AV_AAC_ADTS_HEADER_SIZE`.
pub const AV_AAC_ADTS_HEADER_SIZE: usize = 7;

/// `AAC_PARSE_ERROR_SYNC` (`adts_header.h`).
pub const AAC_PARSE_ERROR_SYNC: i32 = -0x0103_0c0a;
/// `AAC_PARSE_ERROR_SAMPLE_RATE`.
pub const AAC_PARSE_ERROR_SAMPLE_RATE: i32 = -0x0303_0c0a;
/// `AAC_PARSE_ERROR_FRAME_SIZE`.
pub const AAC_PARSE_ERROR_FRAME_SIZE: i32 = -0x0403_0c0a;

/// `EINVAL` on the platforms this project targets.
const AVERROR_EINVAL: i32 = -22;

/// `AACADTSHeaderInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AacAdtsHeaderInfo {
    pub sample_rate: u32,
    pub samples: u32,
    pub bit_rate: u32,
    pub crc_absent: u8,
    pub object_type: u8,
    pub sampling_index: u8,
    pub chan_config: u8,
    pub num_aac_frames: u8,
    pub frame_length: u32,
}

/// `ff_mpeg4audio_sample_rates[sr]` with the 16-entry C table semantics
/// (entries 13..15 are zero).
fn sample_rate_for_index(sr: u32) -> i32 {
    MPEG4_SAMPLE_RATES.get(sr as usize).copied().unwrap_or(0)
}

/// `ff_adts_header_parse`.
pub fn ff_adts_header_parse(gbc: &mut GetBitContext, hdr: &mut AacAdtsHeaderInfo) -> i32 {
    *hdr = AacAdtsHeaderInfo::default();

    if gbc.get_bits(12) != 0xfff {
        return AAC_PARSE_ERROR_SYNC;
    }

    gbc.skip_bits1(); // id
    gbc.skip_bits(2); // layer
    let crc_abs = gbc.get_bits1(); // protection_absent
    let aot = gbc.get_bits(2); // profile_objecttype
    let sr = gbc.get_bits(4); // sample_frequency_index
    let sample_rate = sample_rate_for_index(sr);
    if sample_rate == 0 {
        return AAC_PARSE_ERROR_SAMPLE_RATE;
    }
    gbc.skip_bits1(); // private_bit
    let ch = gbc.get_bits(3); // channel_configuration

    gbc.skip_bits1(); // original/copy
    gbc.skip_bits1(); // home

    // adts_variable_header
    gbc.skip_bits1(); // copyright_identification_bit
    gbc.skip_bits1(); // copyright_identification_start
    let size = gbc.get_bits(13); // aac_frame_length
    if size < AV_AAC_ADTS_HEADER_SIZE as u32 {
        return AAC_PARSE_ERROR_FRAME_SIZE;
    }

    gbc.skip_bits(11); // adts_buffer_fullness
    let rdb = gbc.get_bits(2); // number_of_raw_data_blocks_in_frame

    hdr.object_type = (aot + 1) as u8;
    hdr.chan_config = ch as u8;
    hdr.crc_absent = crc_abs as u8;
    hdr.num_aac_frames = (rdb + 1) as u8;
    hdr.sampling_index = sr as u8;
    hdr.sample_rate = sample_rate as u32;
    hdr.samples = (rdb + 1) * 1024;
    // C: size * 8 * sample_rate is unsigned arithmetic and wraps.
    hdr.bit_rate = size.wrapping_mul(8).wrapping_mul(hdr.sample_rate) / hdr.samples;
    hdr.frame_length = size;

    size as i32
}

/// `ff_adts_header_parse_buf`; the C signature promises padding, the Rust
/// API zero-pads short slices instead of reading out of bounds.
pub fn ff_adts_header_parse_buf(buf: &[u8], hdr: &mut AacAdtsHeaderInfo) -> i32 {
    let mut tmp = [0u8; AV_AAC_ADTS_HEADER_SIZE + 64];
    let n = buf.len().min(AV_AAC_ADTS_HEADER_SIZE);
    tmp[..n].copy_from_slice(&buf[..n]);
    let mut gb = GetBitContext::init_get_bits(&tmp[..AV_AAC_ADTS_HEADER_SIZE]);
    ff_adts_header_parse(&mut gb, hdr)
}

/// `av_adts_header_parse`.
pub fn av_adts_header_parse(buf: Option<&[u8]>, samples: &mut u32, frames: &mut u8) -> i32 {
    let Some(buf) = buf else {
        return AVERROR_EINVAL;
    };
    let mut hdr = AacAdtsHeaderInfo::default();
    let err = ff_adts_header_parse_buf(buf, &mut hdr);
    if err < 0 {
        return err;
    }
    *samples = hdr.samples;
    *frames = hdr.num_aac_frames;
    0
}

/// `avpriv_adts_header_parse`: `*phdr` is allocated when null and freed again
/// when the parse fails, modelled with `Option`.
pub fn avpriv_adts_header_parse(
    phdr: &mut Option<AacAdtsHeaderInfo>,
    buf: &[u8],
    size: usize,
) -> i32 {
    if size < AV_AAC_ADTS_HEADER_SIZE {
        return AVERROR_INVALIDDATA;
    }

    let mut allocated = false;
    if phdr.is_none() {
        allocated = true;
        *phdr = Some(AacAdtsHeaderInfo::default());
    }

    let mut hdr = phdr.unwrap_or_default();
    let ret = ff_adts_header_parse_buf(buf, &mut hdr);
    if ret < 0 {
        if allocated {
            *phdr = None;
        } else {
            // C parsed straight into the caller's struct, which stays
            // zeroed/filled even on failure.
            *phdr = Some(hdr);
        }
        return ret;
    }
    *phdr = Some(hdr);
    0
}
