//! `libavcodec/mpeg4audio.c` + `libavcodec/mpeg4audio_sample_rates.c` -
//! literal port of the MPEG-4 AudioSpecificConfig parser.
//!
//! The bit reader is [`rustmpeg_bitstream::GetBitContext`] (checked mode, so
//! reads past the end return zeros exactly like C's padded cache reads).
//!
//! # Documented limits
//!
//! * `av_log(logctx, ...)` calls are not emitted: the local log facility takes
//!   an `OptObject` context and this crate does not thread one through the
//!   parser. Return codes are unchanged.
//! * `ff_mpeg4audio_sample_rates` is the upstream 13-element table padded to
//!   16 entries with zeroes, exactly as in `mpeg4audio_sample_rates.h`.
//! * `avpriv_mpeg4audio_get_config2()` takes `size` as `usize` (C: `int`),
//!   clamps it to the slice length (C would overread) and rejects
//!   `size > INT_MAX / 8` with `AVERROR(EINVAL)` exactly like
//!   `init_get_bits8()`.
//!
//! # Traps
//!
//! * `chan_config` is 4 bits but `ff_mpeg4audio_channels` has only 15
//!   entries: value 15 is `AVERROR_INVALIDDATA`.
//! * `sampling_index` is written before the 0x0f escape read, so it stays 15
//!   when an explicit 24-bit sample rate follows.
//! * The AOT_PS probe tests `show_bits(3) & 3` and `show_bits(9) & 0x3f`
//!   without consuming; the exact C `&&`/`!` precedence is preserved.
//! * The return value is the bit length of the specific config (from the
//!   start of the AudioSpecificConfig to the end of the object-specific
//!   part), not a status code.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// `MAX_PCE_SIZE` (mpeg4audio.h).
pub const MAX_PCE_SIZE: usize = 320;

/// `ff_mpeg4audio_sample_rates[16]` (mpeg4audio_sample_rates.h): 13 rates
/// padded with zeroes.
pub const FF_MPEG4AUDIO_SAMPLE_RATES: [i32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0, 0, 0,
];

/// `ff_mpeg4audio_channels[15]` (mpeg4audio.c).
pub const FF_MPEG4AUDIO_CHANNELS: [u8; 15] = [
    0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8,
];

/// `MPEG4AudioConfig` (mpeg4audio.h). The C struct is caller-zeroed
/// (`MPEG4AudioConfig c = { 0 }`), so `Default` is all zeroes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MPEG4AudioConfig {
    pub object_type: i32,
    pub sampling_index: i32,
    pub sample_rate: i32,
    pub chan_config: i32,
    /// -1 implicit, 1 presence.
    pub sbr: i32,
    pub ext_object_type: i32,
    pub ext_sampling_index: i32,
    pub ext_sample_rate: i32,
    pub ext_chan_config: i32,
    pub channels: i32,
    /// -1 implicit, 1 presence.
    pub ps: i32,
    pub frame_length_short: i32,
    /// Derived value.
    pub frame_length: i32,
}

/// `AudioObjectType` (mpeg4audio.h).
pub mod aot {
    pub const AOT_NULL: i32 = 0;
    pub const AOT_AAC_MAIN: i32 = 1;
    pub const AOT_AAC_LC: i32 = 2;
    pub const AOT_AAC_SSR: i32 = 3;
    pub const AOT_AAC_LTP: i32 = 4;
    pub const AOT_SBR: i32 = 5;
    pub const AOT_AAC_SCALABLE: i32 = 6;
    pub const AOT_TWINVQ: i32 = 7;
    pub const AOT_CELP: i32 = 8;
    pub const AOT_HVXC: i32 = 9;
    pub const AOT_TTSI: i32 = 12;
    pub const AOT_MAINSYNTH: i32 = 13;
    pub const AOT_WAVESYNTH: i32 = 14;
    pub const AOT_MIDI: i32 = 15;
    pub const AOT_SAFX: i32 = 16;
    pub const AOT_ER_AAC_LC: i32 = 17;
    pub const AOT_ER_AAC_LTP: i32 = 19;
    pub const AOT_ER_AAC_SCALABLE: i32 = 20;
    pub const AOT_ER_TWINVQ: i32 = 21;
    pub const AOT_ER_BSAC: i32 = 22;
    pub const AOT_ER_AAC_LD: i32 = 23;
    pub const AOT_ER_CELP: i32 = 24;
    pub const AOT_ER_HVXC: i32 = 25;
    pub const AOT_ER_HILN: i32 = 26;
    pub const AOT_ER_PARAM: i32 = 27;
    pub const AOT_SSC: i32 = 28;
    pub const AOT_PS: i32 = 29;
    pub const AOT_SURROUND: i32 = 30;
    pub const AOT_ESCAPE: i32 = 31;
    pub const AOT_L1: i32 = 32;
    pub const AOT_L2: i32 = 33;
    pub const AOT_L3: i32 = 34;
    pub const AOT_DST: i32 = 35;
    pub const AOT_ALS: i32 = 36;
    pub const AOT_SLS: i32 = 37;
    pub const AOT_SLS_NON_CORE: i32 = 38;
    pub const AOT_ER_AAC_ELD: i32 = 39;
    pub const AOT_SMR_SIMPLE: i32 = 40;
    pub const AOT_SMR_MAIN: i32 = 41;
    pub const AOT_USAC: i32 = 42;
    pub const AOT_SAOC: i32 = 43;
    pub const AOT_LD_SURROUND: i32 = 44;
}

/// `MKBETAG(a,b,c,d)` for byte constants.
const fn mkbe(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | d as u32
}

/// `parse_config_ALS()`.
fn parse_config_als(gb: &mut GetBitContext<'_>, c: &mut MPEG4AudioConfig) -> i32 {
    if gb.bits_left() < 112 {
        return AVERROR_INVALIDDATA;
    }

    if gb.get_bits_long(32) != mkbe(b'A', b'L', b'S', 0) {
        return AVERROR_INVALIDDATA;
    }

    // override AudioSpecificConfig channel configuration and sample rate
    // which are buggy in old ALS conformance files
    c.sample_rate = gb.get_bits_long(32) as i32;

    if c.sample_rate <= 0 {
        return AVERROR_INVALIDDATA;
    }

    // skip number of samples
    gb.skip_bits_long(32);

    // read number of channels
    c.chan_config = 0;
    c.channels = gb.get_bits(16) as i32 + 1;

    0
}

/// `get_object_type()`.
fn get_object_type(gb: &mut GetBitContext<'_>) -> i32 {
    let object_type = gb.get_bits(5) as i32;
    if object_type == aot::AOT_ESCAPE {
        32 + gb.get_bits(6) as i32
    } else {
        object_type
    }
}

/// `get_sample_rate()`.
fn get_sample_rate(gb: &mut GetBitContext<'_>, index: &mut i32) -> i32 {
    *index = gb.get_bits(4) as i32;
    if *index == 0x0f {
        gb.get_bits(24) as i32
    } else {
        FF_MPEG4AUDIO_SAMPLE_RATES[*index as usize]
    }
}

/// `ff_mpeg4audio_get_config_gb()`: parse an AudioSpecificConfig from `gb`.
///
/// Returns the specific-config bit length on success, or a negative
/// `AVERROR` code.
pub fn ff_mpeg4audio_get_config_gb(
    c: &mut MPEG4AudioConfig,
    gb: &mut GetBitContext<'_>,
    sync_extension: bool,
) -> i32 {
    let start_bit_index = gb.get_bits_count();
    c.object_type = get_object_type(gb);
    c.sample_rate = get_sample_rate(gb, &mut c.sampling_index);
    c.chan_config = gb.get_bits(4) as i32;
    if c.chan_config < FF_MPEG4AUDIO_CHANNELS.len() as i32 {
        c.channels = i32::from(FF_MPEG4AUDIO_CHANNELS[c.chan_config as usize]);
    } else {
        return AVERROR_INVALIDDATA;
    }
    c.sbr = -1;
    c.ps = -1;
    if c.object_type == aot::AOT_SBR
        || (c.object_type == aot::AOT_PS
            && !(gb.show_bits(3) & 0x03 != 0 && gb.show_bits(9) & 0x3F == 0))
    {
        if c.object_type == aot::AOT_PS {
            c.ps = 1;
        }
        c.ext_object_type = aot::AOT_SBR;
        c.sbr = 1;
        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
        c.object_type = get_object_type(gb);
        if c.object_type == aot::AOT_ER_BSAC {
            c.ext_chan_config = gb.get_bits(4) as i32;
        }
    } else {
        c.ext_object_type = aot::AOT_NULL;
        c.ext_sample_rate = 0;
    }
    let mut specific_config_bitindex = gb.get_bits_count();

    if c.object_type == aot::AOT_ALS {
        gb.skip_bits(5);
        if gb.show_bits(24) != mkbe(0, b'A', b'L', b'S') {
            gb.skip_bits(24);
        }

        specific_config_bitindex = gb.get_bits_count();

        let ret = parse_config_als(gb, c);
        if ret < 0 {
            return ret;
        }
    }
    match c.object_type {
        aot::AOT_AAC_MAIN | aot::AOT_AAC_LC | aot::AOT_AAC_SSR | aot::AOT_AAC_LTP
        | aot::AOT_ER_AAC_LC => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 960 } else { 1024 };
        }
        aot::AOT_ER_AAC_LD | aot::AOT_ER_AAC_ELD => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 480 } else { 512 };
        }
        aot::AOT_USAC => {
            if gb.get_bits(5) == 0x1f {
                /* usacSamplingFrequencyIndex */
                gb.skip_bits(24);
                /* usacSamplingFrequency */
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

    if c.ext_object_type != aot::AOT_SBR && sync_extension {
        while gb.bits_left() > 15 {
            if gb.show_bits(11) == 0x2b7 {
                // sync extension
                gb.get_bits(11);
                c.ext_object_type = get_object_type(gb);
                // C assigns inside the condition: the bit is consumed only
                // when the extension object type is SBR.
                if c.ext_object_type == aot::AOT_SBR {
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
    if (c.ps == -1 && c.object_type != aot::AOT_AAC_LC) || (c.channels & !0x01) != 0 {
        c.ps = 0;
    }

    specific_config_bitindex - start_bit_index
}

/// `avpriv_mpeg4audio_get_config2()`: parse an AudioSpecificConfig from a
/// byte buffer of `size` bytes.
///
/// Returns the specific-config bit length on success, or a negative
/// `AVERROR` code (`AVERROR_INVALIDDATA` for an empty buffer).
pub fn avpriv_mpeg4audio_get_config2(
    c: &mut MPEG4AudioConfig,
    buf: &[u8],
    size: usize,
    sync_extension: bool,
) -> i32 {
    if size == 0 {
        return AVERROR_INVALIDDATA;
    }
    if size > (i32::MAX / 8) as usize {
        // init_get_bits8(): buf_size > INT_MAX / 8 -> AVERROR(EINVAL).
        return -22;
    }
    let size = size.min(buf.len());
    let mut gb = GetBitContext::init_get_bits(&buf[..size]);
    ff_mpeg4audio_get_config_gb(c, &mut gb, sync_extension)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_rate_table_and_channels() {
        assert_eq!(FF_MPEG4AUDIO_SAMPLE_RATES.len(), 16);
        assert_eq!(FF_MPEG4AUDIO_SAMPLE_RATES[0], 96000);
        assert_eq!(FF_MPEG4AUDIO_SAMPLE_RATES[12], 7350);
        assert_eq!(&FF_MPEG4AUDIO_SAMPLE_RATES[13..], &[0, 0, 0]);
        assert_eq!(FF_MPEG4AUDIO_CHANNELS[2], 2);
        assert_eq!(FF_MPEG4AUDIO_CHANNELS[13], 24);
    }
}
