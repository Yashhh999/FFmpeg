//! `aac_adtstoasc` bitstream filter (`libavcodec/bsf/aac_adtstoasc.c`).
//!
//! Parses MPEG-2/4 ADTS headers, builds the MPEG-4 `AudioSpecificConfig`
//! extradata and strips the ADTS header (7 bytes, plus 2 when a CRC is
//! present).
//!
//! Ported helpers:
//! * `ff_adts_header_parse` (`libavcodec/adts_header.c`)
//! * `avpriv_mpeg4audio_get_config2` (`libavcodec/mpeg4audio.c`, used for
//!   extradata validation in `init`)
//! * `ff_copy_pce_data` (`libavcodec/mpeg4audio_copy_pce.h`)
//!
//! Error semantics: packet shorter than 7 bytes, bad sync word, bad sample
//! rate index or frame length -> `AVERROR_INVALIDDATA`; multiple raw data
//! blocks with CRC, or a PCE-based channel configuration that does not start
//! with a PCE -> `AVERROR_PATCHWELCOME`.
//!
//! The generated `AudioSpecificConfig` is attached to the first output
//! packet as `AV_PKT_DATA_NEW_EXTRADATA` side data, exactly like upstream.

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AAC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME},
    AVPacket,
};

use crate::AV_PKT_DATA_NEW_EXTRADATA;

/// `AV_AAC_ADTS_HEADER_SIZE` (7).
const AV_AAC_ADTS_HEADER_SIZE: usize = 7;

/// `MAX_PCE_SIZE` (mpeg4audio.h).
const MAX_PCE_SIZE: usize = 320;

/// `ff_mpeg4audio_sample_rates[16]` (last entries zero-padded).
const MPEG4AUDIO_SAMPLE_RATES: [i32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0, 0, 0,
];

/// `ff_mpeg4audio_channels[15]`.
const MPEG4AUDIO_CHANNELS: [u8; 15] = [0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8];

// `AACParseError` values (adts_header.h); the BSF maps all of them to
// AVERROR_INVALIDDATA.
const AAC_PARSE_ERROR_SYNC: i32 = -0x1030c0a;
const AAC_PARSE_ERROR_SAMPLE_RATE: i32 = -0x3030c0a;
const AAC_PARSE_ERROR_FRAME_SIZE: i32 = -0x4030c0a;

const AOT_NULL: i32 = 0;
const AOT_AAC_LC: i32 = 2;
const AOT_SBR: i32 = 5;
const AOT_PS: i32 = 29;
const AOT_ESCAPE: i32 = 31;
const AOT_ER_BSAC: i32 = 22;
const AOT_AAC_MAIN: i32 = 1;
const AOT_AAC_SSR: i32 = 3;
const AOT_AAC_LTP: i32 = 4;
const AOT_ER_AAC_LC: i32 = 17;
const AOT_ER_AAC_LD: i32 = 23;
const AOT_ER_AAC_ELD: i32 = 39;
const AOT_USAC: i32 = 42;
const AOT_ALS: i32 = 36;

/// `AACADTSHeaderInfo` (only the fields the BSF consumes are kept).
#[derive(Debug, Clone, Copy, Default)]
struct AacAdtsHeaderInfo {
    crc_absent: u8,
    object_type: u8,
    sampling_index: u8,
    chan_config: u8,
    num_aac_frames: u8,
}

/// `ff_adts_header_parse` (`libavcodec/adts_header.c`).
fn adts_header_parse(gbc: &mut GetBitContext<'_>) -> Result<AacAdtsHeaderInfo, i32> {
    let mut hdr = AacAdtsHeaderInfo::default();

    if gbc.get_bits(12) != 0xfff {
        return Err(AAC_PARSE_ERROR_SYNC);
    }
    gbc.skip_bits1(); // id
    gbc.skip_bits(2); // layer
    let crc_abs = gbc.get_bits1(); // protection_absent
    let aot = gbc.get_bits(2); // profile_objecttype
    let sr = gbc.get_bits(4); // sample_frequency_index
    if MPEG4AUDIO_SAMPLE_RATES[sr as usize] == 0 {
        return Err(AAC_PARSE_ERROR_SAMPLE_RATE);
    }
    gbc.skip_bits1(); // private_bit
    let ch = gbc.get_bits(3); // channel_configuration

    gbc.skip_bits1(); // original/copy
    gbc.skip_bits1(); // home

    // adts_variable_header
    gbc.skip_bits1(); // copyright_identification_bit
    gbc.skip_bits1(); // copyright_identification_start
    let size = gbc.get_bits(13); // aac_frame_length
    if (size as usize) < AV_AAC_ADTS_HEADER_SIZE {
        return Err(AAC_PARSE_ERROR_FRAME_SIZE);
    }
    gbc.skip_bits(11); // adts_buffer_fullness
    let rdb = gbc.get_bits(2); // number_of_raw_data_blocks_in_frame

    hdr.object_type = (aot + 1) as u8;
    hdr.chan_config = ch as u8;
    hdr.crc_absent = crc_abs as u8;
    hdr.num_aac_frames = (rdb + 1) as u8;
    hdr.sampling_index = sr as u8;
    Ok(hdr)
}

/// `ff_adts_header_parse_buf`: parse the first 7 bytes of `buf`.
fn adts_header_parse_buf(buf: &[u8]) -> Result<AacAdtsHeaderInfo, i32> {
    let mut gb = GetBitContext::init_get_bits(&buf[..AV_AAC_ADTS_HEADER_SIZE.min(buf.len())]);
    adts_header_parse(&mut gb)
}

/// `MPEG4AudioConfig` (mpeg4audio.h).
#[derive(Debug, Clone, Copy, Default)]
struct Mpeg4AudioConfig {
    object_type: i32,
    sampling_index: i32,
    sample_rate: i32,
    chan_config: i32,
    sbr: i32,
    ext_object_type: i32,
    ext_sampling_index: i32,
    ext_sample_rate: i32,
    ext_chan_config: i32,
    channels: i32,
    ps: i32,
    frame_length_short: i32,
    frame_length: i32,
}

fn get_object_type(gb: &mut GetBitContext<'_>) -> i32 {
    let mut object_type = gb.get_bits(5) as i32;
    if object_type == AOT_ESCAPE {
        object_type = 32 + gb.get_bits(6) as i32;
    }
    object_type
}

fn get_sample_rate(gb: &mut GetBitContext<'_>, index: &mut i32) -> i32 {
    *index = gb.get_bits(4) as i32;
    if *index == 0x0f {
        gb.get_bits(24) as i32
    } else {
        MPEG4AUDIO_SAMPLE_RATES[*index as usize]
    }
}

fn mkbetype(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from(a) << 24 | u32::from(b) << 16 | u32::from(c) << 8 | u32::from(d)
}

/// `parse_config_ALS`.
fn parse_config_als(
    gb: &mut GetBitContext<'_>,
    c: &mut Mpeg4AudioConfig,
) -> Result<(), i32> {
    if gb.bits_left() < 112 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits_long(32) != mkbetype(b'A', b'L', b'S', 0) {
        return Err(AVERROR_INVALIDDATA);
    }
    // override AudioSpecificConfig channel configuration and sample rate
    c.sample_rate = gb.get_bits_long(32) as i32;
    if c.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip_bits_long(32); // number of samples
    c.chan_config = 0;
    c.channels = gb.get_bits(16) as i32 + 1;
    Ok(())
}

/// `ff_mpeg4audio_get_config_gb`; returns the specific-config bit index
/// (negative values are `AVERROR_INVALIDDATA`).
fn mpeg4audio_get_config_gb(
    c: &mut Mpeg4AudioConfig,
    gb: &mut GetBitContext<'_>,
    sync_extension: bool,
) -> Result<i32, i32> {
    let start_bit_index = gb.get_bits_count();
    c.object_type = get_object_type(gb);
    c.sample_rate = get_sample_rate(gb, &mut c.sampling_index);
    c.chan_config = gb.get_bits(4) as i32;
    if c.chan_config < MPEG4AUDIO_CHANNELS.len() as i32 {
        c.channels = i32::from(MPEG4AUDIO_CHANNELS[c.chan_config as usize]);
    } else {
        return Err(AVERROR_INVALIDDATA); // Invalid chan_config
    }
    c.sbr = -1;
    c.ps = -1;
    if c.object_type == AOT_SBR
        || (c.object_type == AOT_PS
            // check for W6132 Annex YYYY draft MP3onMP4
            && !(gb.show_bits(3) & 0x03 != 0 && gb.show_bits(9) & 0x3F == 0))
    {
        if c.object_type == AOT_PS {
            c.ps = 1;
        }
        c.ext_object_type = AOT_SBR;
        c.sbr = 1;
        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
        c.object_type = get_object_type(gb);
        if c.object_type == AOT_ER_BSAC {
            c.ext_chan_config = gb.get_bits(4) as i32;
        }
    } else {
        c.ext_object_type = AOT_NULL;
        c.ext_sample_rate = 0;
    }
    let mut specific_config_bitindex = gb.get_bits_count();

    if c.object_type == AOT_ALS {
        gb.skip_bits(5);
        if gb.show_bits(24) != mkbetype(0, b'A', b'L', b'S') {
            gb.skip_bits(24);
        }
        specific_config_bitindex = gb.get_bits_count();
        parse_config_als(gb, c)?;
    }

    match c.object_type {
        AOT_AAC_MAIN | AOT_AAC_LC | AOT_AAC_SSR | AOT_AAC_LTP | AOT_ER_AAC_LC => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 960 } else { 1024 };
        }
        AOT_ER_AAC_LD | AOT_ER_AAC_ELD => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 480 } else { 512 };
        }
        AOT_USAC => {
            if gb.get_bits(5) == 0x1f {
                gb.skip_bits(24); // usacSamplingFrequency
            }
            let core_sbr_frame_len_idx = gb.get_bits(3) as i32;
            c.frame_length_short =
                i32::from(core_sbr_frame_len_idx == 0 || core_sbr_frame_len_idx == 2);
            let sbr_ratio = match core_sbr_frame_len_idx {
                2 => 2,
                3 => 3,
                4 => 1,
                _ => 0,
            };
            let (ratio_mult, ratio_dec) = match sbr_ratio {
                2 => (8, 3),
                3 => (2, 1),
                4 => (4, 1),
                _ => (1, 1),
            };
            let frame_length = if c.frame_length_short != 0 { 768 } else { 1024 };
            c.frame_length = (frame_length * ratio_mult) / ratio_dec;
        }
        _ => {}
    }

    if c.ext_object_type != AOT_SBR && sync_extension {
        while gb.bits_left() > 15 {
            if gb.show_bits(11) == 0x2b7 {
                // sync extension
                gb.get_bits(11);
                c.ext_object_type = get_object_type(gb);
                if c.ext_object_type == AOT_SBR {
                    c.sbr = gb.get_bits1() as i32;
                    if c.sbr == 1 {
                        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
                        if c.ext_sample_rate == c.sample_rate {
                            c.sbr = -1;
                        }
                    }
                }
                if gb.bits_left() > 11 && gb.get_bits(11) == 0x548 {
                    c.ps = gb.get_bits1() as i32;
                }
                break;
            } else {
                gb.get_bits1(); // skip 1 bit
            }
        }
    }

    // PS requires SBR
    if c.sbr == 0 {
        c.ps = 0;
    }
    // Limit implicit PS to the HE-AACv2 Profile
    if (c.ps == -1 && c.object_type != AOT_AAC_LC) || (c.channels & !0x01) != 0 {
        c.ps = 0;
    }

    Ok(specific_config_bitindex - start_bit_index)
}

/// `avpriv_mpeg4audio_get_config2` with `sync_extension = 1`.
fn mpeg4audio_get_config2(buf: &[u8]) -> Result<i32, i32> {
    if buf.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut gb = GetBitContext::init_get_bits(buf);
    let mut c = Mpeg4AudioConfig::default();
    mpeg4audio_get_config_gb(&mut c, &mut gb, true)
}

/// `ff_pce_copy_bits`.
fn pce_copy_bits(pb: &mut PutBitContext, gb: &mut GetBitContext<'_>, bits: i32) -> u32 {
    let el = gb.get_bits(bits);
    pb.put_bits(bits, u64::from(el));
    el
}

/// `ff_copy_pce_data` (mpeg4audio_copy_pce.h).
fn copy_pce_data(pb: &mut PutBitContext, gb: &mut GetBitContext<'_>) -> i32 {
    let offset = pb.put_bits_count();
    pce_copy_bits(pb, gb, 10); // Tag, Object Type, Frequency
    let mut five_bit_ch = pce_copy_bits(pb, gb, 4); // Front
    five_bit_ch += pce_copy_bits(pb, gb, 4); // Side
    five_bit_ch += pce_copy_bits(pb, gb, 4); // Back
    let mut four_bit_ch = pce_copy_bits(pb, gb, 2); // LFE
    four_bit_ch += pce_copy_bits(pb, gb, 3); // Data
    five_bit_ch += pce_copy_bits(pb, gb, 4); // Coupling
    if pce_copy_bits(pb, gb, 1) != 0 {
        // Mono Mixdown
        pce_copy_bits(pb, gb, 4);
    }
    if pce_copy_bits(pb, gb, 1) != 0 {
        // Stereo Mixdown
        pce_copy_bits(pb, gb, 4);
    }
    if pce_copy_bits(pb, gb, 1) != 0 {
        // Matrix Mixdown
        pce_copy_bits(pb, gb, 3);
    }
    let mut bits = five_bit_ch as i32 * 5 + four_bit_ch as i32 * 4;
    while bits > 16 {
        pce_copy_bits(pb, gb, 16);
        bits -= 16;
    }
    if bits != 0 {
        pce_copy_bits(pb, gb, bits);
    }
    pb.align_put_bits();
    gb.align_get_bits();
    let mut comment_size = pce_copy_bits(pb, gb, 8) as i32;
    while comment_size > 0 {
        pce_copy_bits(pb, gb, 8);
        comment_size -= 1;
    }
    pb.put_bits_count() - offset
}

/// The `aac_adtstoasc` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct AacAdtsToAscBsf {
    first_frame_done: bool,
    extradata_present: bool,
}

impl AacAdtsToAscBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl BitstreamFilter for AacAdtsToAscBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_AAC {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        self.extradata_present = !par.extradata.is_empty();
        // Validate the extradata if the stream is already AudioSpecificConfig.
        if self.extradata_present {
            mpeg4audio_get_config2(&par.extradata)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let in_data = packet.data();

        // Already has extradata and the packet is not ADTS: pass through.
        if self.extradata_present && in_data.len() >= 2 && (crate::rb16(in_data) >> 4) != 0xfff {
            return Ok(Some(packet.clone()));
        }

        if in_data.len() < AV_AAC_ADTS_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA); // "Input packet too small"
        }

        let hdr = adts_header_parse_buf(in_data).map_err(|_| AVERROR_INVALIDDATA)?;

        if hdr.crc_absent == 0 && hdr.num_aac_frames > 1 {
            // Multiple RDBs per frame with CRC.
            return Err(AVERROR_PATCHWELCOME);
        }

        let header_len = AV_AAC_ADTS_HEADER_SIZE + 2 * usize::from(hdr.crc_absent == 0);
        if in_data.len() <= header_len {
            return Err(AVERROR_INVALIDDATA); // "Input packet too small"
        }
        let mut payload = &in_data[header_len..];
        let mut side_data = packet.side_data.clone();

        if !self.first_frame_done {
            let mut pce_data: Vec<u8> = Vec::new();

            if hdr.chan_config == 0 {
                let mut gb = GetBitContext::init_get_bits(payload);
                if gb.get_bits(3) != 5 {
                    // PCE-based channel configuration without PCE as first
                    // syntax element.
                    return Err(AVERROR_PATCHWELCOME);
                }
                let mut pb = PutBitContext::with_capacity(MAX_PCE_SIZE);
                let pce_size = copy_pce_data(&mut pb, &mut gb) / 8;
                pb.flush_put_bits();
                pce_data.extend_from_slice(pb.output());
                if pce_data.len() > MAX_PCE_SIZE {
                    // C would overflow the MAX_PCE_SIZE stack buffer (assert).
                    return Err(AVERROR_INVALIDDATA);
                }
                pce_data.truncate(pce_size as usize);
                let consumed = gb.get_bits_count() / 8;
                payload = &payload[consumed as usize..];
            }

            // AudioSpecificConfig: 5+4+4+1+1+1 = 16 bits, then the PCE.
            let mut pb = PutBitContext::with_capacity(2 + pce_data.len());
            pb.put_bits(5, u64::from(hdr.object_type));
            pb.put_bits(4, u64::from(hdr.sampling_index));
            pb.put_bits(4, u64::from(hdr.chan_config));
            pb.put_bits(1, 0); // frame length - 1024 samples
            pb.put_bits(1, 0); // does not depend on core coder
            pb.put_bits(1, 0); // is not extension
            pb.flush_put_bits();
            let mut asc = pb.output().to_vec();
            asc.extend_from_slice(&pce_data);

            side_data.push((AV_PKT_DATA_NEW_EXTRADATA, asc));
            self.first_frame_done = true;
        }

        let mut out = crate::packet_with_data(packet, payload.to_vec());
        out.side_data = side_data;
        Ok(Some(out))
    }

    fn name(&self) -> &'static str {
        "aac_adtstoasc"
    }
}
