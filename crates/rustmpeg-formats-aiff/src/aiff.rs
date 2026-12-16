//! AIFF / AIFF-C shared tag and channel-layout tables — ports of
//! `libavformat/aiff.c` (`ff_codec_aiff_tags`) and the subset of
//! `libavformat/mov_chan.c` / `libavformat/isom.c` used by the AIFF
//! `CHAN` chunk.

use rustmpeg_codec_core::codec_id::*;

/// Pack four fourcc bytes as a little-endian u32 (C `MKTAG`).
#[must_use]
pub const fn tag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// One entry of `ff_codec_aiff_tags` (upstream order matters: lookup
/// returns the first matching tag).
pub const AIFF_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_S16BE, tag(b'N', b'O', b'N', b'E')),
    (AV_CODEC_ID_PCM_S8, tag(b'N', b'O', b'N', b'E')),
    (AV_CODEC_ID_PCM_U8, tag(b'r', b'a', b'w', b' ')),
    (AV_CODEC_ID_PCM_S24BE, tag(b'N', b'O', b'N', b'E')),
    (AV_CODEC_ID_PCM_S32BE, tag(b'N', b'O', b'N', b'E')),
    (AV_CODEC_ID_PCM_F32BE, tag(b'f', b'l', b'3', b'2')),
    (AV_CODEC_ID_PCM_F64BE, tag(b'f', b'l', b'6', b'4')),
    (AV_CODEC_ID_PCM_ALAW, tag(b'a', b'l', b'a', b'w')),
    (AV_CODEC_ID_PCM_MULAW, tag(b'u', b'l', b'a', b'w')),
    (AV_CODEC_ID_PCM_S24BE, tag(b'i', b'n', b'2', b'4')),
    (AV_CODEC_ID_PCM_S32BE, tag(b'i', b'n', b'3', b'2')),
    (AV_CODEC_ID_MACE3, tag(b'M', b'A', b'C', b'3')),
    (AV_CODEC_ID_MACE6, tag(b'M', b'A', b'C', b'6')),
    (AV_CODEC_ID_GSM, tag(b'G', b'S', b'M', b' ')),
    (AV_CODEC_ID_ADPCM_G722, tag(b'G', b'7', b'2', b'2')),
    (AV_CODEC_ID_ADPCM_G726LE, tag(b'G', b'7', b'2', b'6')),
    (AV_CODEC_ID_G728, tag(b'G', b'7', b'2', b'8')),
    (AV_CODEC_ID_PCM_S16BE, tag(b't', b'w', b'o', b's')),
    (AV_CODEC_ID_PCM_S16LE, tag(b's', b'o', b'w', b't')),
    (AV_CODEC_ID_ADPCM_IMA_QT, tag(b'i', b'm', b'a', b'4')),
    (AV_CODEC_ID_QDMC, tag(b'Q', b'D', b'M', b'C')),
    (AV_CODEC_ID_QDM2, tag(b'Q', b'D', b'M', b'2')),
    (AV_CODEC_ID_QCELP, tag(b'Q', b'c', b'l', b'p')),
    (AV_CODEC_ID_CBD2_DPCM, tag(b'C', b'B', b'D', b'2')),
    (AV_CODEC_ID_SDX2_DPCM, tag(b'S', b'D', b'X', b'2')),
    (AV_CODEC_ID_ADPCM_IMA_WS, tag(b'A', b'D', b'P', b'4')),
    (AV_CODEC_ID_ADPCM_N64, tag(b'V', b'A', b'P', b'C')),
    (AV_CODEC_ID_NONE, 0),
];

/// `NONE` fourcc (= AIFF container tag, not an AIFF-C compression type).
pub const TAG_NONE: u32 = tag(b'N', b'O', b'N', b'E');

/// `ff_codec_get_id(ff_codec_aiff_tags, tag)`: first entry with matching
/// fourcc; returns `AV_CODEC_ID_NONE` when absent.
#[must_use]
pub fn aiff_codec_get_id(tag: u32) -> i32 {
    for &(codec_id, t) in AIFF_CODEC_TAGS {
        if codec_id != AV_CODEC_ID_NONE && t == tag {
            return codec_id;
        }
        if codec_id == AV_CODEC_ID_NONE {
            break;
        }
    }
    AV_CODEC_ID_NONE
}

/// Reverse lookup (`ff_codec_get_tag(ff_codec_aiff_tags, codec_id)`):
/// first entry whose codec id matches (note PCM_S16BE maps to `NONE`).
#[must_use]
pub fn aiff_codec_get_tag(codec_id: i32) -> Option<u32> {
    for &(id, tag) in AIFF_CODEC_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if id == codec_id {
            return Some(tag);
        }
    }
    None
}

/// `aiff_codec_get_id(bps)` from `aiffdec.c`.
#[must_use]
pub fn aiff_codec_get_id_bps(bps: i32) -> i32 {
    if bps <= 8 {
        AV_CODEC_ID_PCM_S8
    } else if bps <= 16 {
        AV_CODEC_ID_PCM_S16BE
    } else if bps <= 24 {
        AV_CODEC_ID_PCM_S24BE
    } else if bps <= 32 {
        AV_CODEC_ID_PCM_S32BE
    } else {
        AV_CODEC_ID_NONE
    }
}

/// `av_get_bits_per_sample(codec_id)` for the PCM codecs the AIFF
/// container can carry. Upstream returns 0 for non-PCM codecs.
#[must_use]
pub fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S16LE => 16,
        AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S24LE => 24,
        AV_CODEC_ID_PCM_S32BE | AV_CODEC_ID_PCM_S32LE => 32,
        AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_F32LE => 32,
        AV_CODEC_ID_PCM_F64BE | AV_CODEC_ID_PCM_F64LE => 64,
        _ => 0,
    }
}

/// `av_rescale(sample_rate, block_align * 8, block_duration)` helper:
/// returns 0 when the rescaled bitrate would be negative.
#[must_use]
pub fn aiff_bit_rate(sample_rate: i32, block_align: i32, block_duration: i32) -> i64 {
    let r = rustmpeg_util::av_rescale(
        i64::from(sample_rate),
        i64::from(block_align) * 8,
        i64::from(block_duration),
    );
    if r < 0 { 0 } else { r }
}

/// `av_get_audio_frame_duration2()` cases reachable from AIFF-C.
/// `frame_bytes == block_align` at the AIFF caller, `ba` is also the
/// current `block_align`.
#[must_use]
pub fn audio_frame_duration(
    codec_id: i32,
    channels: i32,
    block_align: i32,
    bits_per_coded_sample: i32,
    frame_bytes: i32,
) -> i32 {
    // Fixed packet duration table.
    let fixed = match codec_id {
        AV_CODEC_ID_ADPCM_IMA_QT => Some(64),
        AV_CODEC_ID_GSM | AV_CODEC_ID_QCELP => Some(160),
        _ => None,
    };
    if let Some(d) = fixed {
        return d;
    }
    if channels > 0 && frame_bytes > 0 {
        match codec_id {
            AV_CODEC_ID_MACE3 => return 3 * frame_bytes / channels,
            AV_CODEC_ID_MACE6 => return 6 * frame_bytes / channels,
            _ => {}
        }
    }
    if block_align > 0 && frame_bytes > 0 && channels > 0 {
        match codec_id {
            AV_CODEC_ID_ADPCM_N64 => {
                let blocks = frame_bytes / (9 * channels);
                return blocks * 16;
            }
            _ => {}
        }
    }
    if frame_bytes > 0 && bits_per_coded_sample > 0 {
        if codec_id == AV_CODEC_ID_ADPCM_G726LE || codec_id == AV_CODEC_ID_ADPCM_G726 {
            return frame_bytes * 8 / bits_per_coded_sample;
        }
    }
    0
}

// AVChannel mask bits (libavutil/channel_layout.h).
const CH_FL: u64 = 0x1;
const CH_FR: u64 = 0x2;
const CH_FC: u64 = 0x4;
const CH_LFE: u64 = 0x8;
const CH_BL: u64 = 0x10;
const CH_BR: u64 = 0x20;
const CH_FLC: u64 = 0x40;
const CH_FRC: u64 = 0x80;
const CH_BC: u64 = 0x100;
const CH_SL: u64 = 0x200;
const CH_SR: u64 = 0x400;
const CH_STEREO_DOWNMIX: u64 = 0x2000_0000 | 0x4000_0000;

/// Named masks used by `mov_channel_layout` in `libavformat/isom.c`.
pub mod layout_masks {
    use super::{
        CH_BC, CH_BL, CH_BR, CH_FC, CH_FL, CH_FLC, CH_FR, CH_FRC, CH_LFE, CH_SL, CH_SR,
        CH_STEREO_DOWNMIX,
    };
    pub const MONO: u64 = CH_FL;
    pub const STEREO: u64 = CH_FL | CH_FR;
    pub const TWO_POINT_ONE: u64 = STEREO | CH_BC;
    pub const TWO_POINT_TWO: u64 = STEREO | CH_SL | CH_SR;
    pub const QUAD: u64 = STEREO | CH_BL | CH_BR;
    pub const SURROUND: u64 = STEREO | CH_FC;
    pub const FOUR_POINT_ZERO: u64 = SURROUND | CH_BC;
    pub const FIVE_POINT_ZERO: u64 = SURROUND | CH_SL | CH_SR;
    pub const FIVE_POINT_ONE: u64 = FIVE_POINT_ZERO | CH_LFE;
    pub const FIVE_POINT_ZERO_BACK: u64 = SURROUND | CH_BL | CH_BR;
    pub const FIVE_POINT_ONE_BACK: u64 = FIVE_POINT_ZERO_BACK | CH_LFE;
    pub const SEVEN_POINT_ONE: u64 = FIVE_POINT_ONE | CH_BL | CH_BR;
    pub const SEVEN_POINT_ONE_WIDE: u64 = FIVE_POINT_ONE | CH_FLC | CH_FRC;
    pub const TWO_POINT_ONE_LFE: u64 = TWO_POINT_ONE | CH_LFE;
    pub const QUAD_LFE: u64 = QUAD | CH_LFE;
    pub const TWO_POINT_TWO_LFE: u64 = TWO_POINT_TWO | CH_LFE;
    pub const TWO_POINT_ONE_RAW: u64 = STEREO | CH_LFE; // AV_CH_LAYOUT_2POINT1
    pub const THREE_POINT_ONE: u64 = SURROUND | CH_LFE;
    pub const FOUR_POINT_ONE: u64 = FOUR_POINT_ZERO | CH_LFE;
    pub const SIX_POINT_ONE_FIVE_BACK: u64 = FIVE_POINT_ONE_BACK | CH_STEREO_DOWNMIX;
}

/// `mov_channel_layout` table from `isom.c` in upstream order:
/// `(mask, layout_tag)`.
pub const MOV_CHANNEL_LAYOUT: &[(u64, u32)] = &[
    (layout_masks::MONO, (100 << 16) | 1),
    (layout_masks::STEREO, (101 << 16) | 2),
    (layout_masks::STEREO, (102 << 16) | 2),
    (layout_masks::TWO_POINT_ONE, (131 << 16) | 3),
    (layout_masks::QUAD, (132 << 16) | 4),
    (layout_masks::TWO_POINT_TWO, (132 << 16) | 4),
    (layout_masks::QUAD, (108 << 16) | 4),
    (layout_masks::SURROUND, (113 << 16) | 3),
    (layout_masks::FOUR_POINT_ZERO, (115 << 16) | 4),
    (layout_masks::FIVE_POINT_ZERO_BACK, (117 << 16) | 5),
    (layout_masks::FIVE_POINT_ZERO, (117 << 16) | 5),
    (layout_masks::FIVE_POINT_ONE_BACK, (121 << 16) | 6),
    (layout_masks::FIVE_POINT_ONE, (121 << 16) | 6),
    (layout_masks::SEVEN_POINT_ONE, (128 << 16) | 8),
    (layout_masks::SEVEN_POINT_ONE_WIDE, (126 << 16) | 8),
    (
        layout_masks::SIX_POINT_ONE_FIVE_BACK,
        (130 << 16) | 8,
    ),
    (layout_masks::TWO_POINT_ONE_RAW, (133 << 16) | 3),
    (layout_masks::TWO_POINT_ONE_LFE, (134 << 16) | 4),
    (layout_masks::QUAD_LFE, (135 << 16) | 4),
    (layout_masks::TWO_POINT_TWO_LFE, (135 << 16) | 4),
    (layout_masks::THREE_POINT_ONE, (136 << 16) | 4),
    (layout_masks::FOUR_POINT_ONE, (137 << 16) | 5),
];

/// `ff_mov_write_chan` payload: 12 bytes (layout tag, bitmap, 0 descriptions).
#[must_use]
pub fn chan_payload(mask: u64) -> [u8; 12] {
    let mut layout_tag = 0u32;
    for &(m, tag) in MOV_CHANNEL_LAYOUT {
        if m == mask {
            layout_tag = tag;
            break;
        }
    }
    let mut out = [0u8; 12];
    if layout_tag != 0 {
        out[0..4].copy_from_slice(&layout_tag.to_be_bytes());
    } else {
        out[0..4].copy_from_slice(&0x10000u32.to_be_bytes());
        out[4..8].copy_from_slice(&(mask as u32).to_be_bytes());
    }
    out
}

/// Reverse mapping from a `CHAN` layout tag (with low 16 bits = channel
/// count) to an FFmpeg native channel mask, restricted to the tags the
/// AIFF muxer emits.
#[must_use]
pub fn chan_layout_tag_to_mask(layout_tag: u32) -> Option<u64> {
    let tag = layout_tag >> 16;
    let mask = match tag {
        100 => layout_masks::MONO,
        101 | 102 => layout_masks::STEREO,
        108 => layout_masks::QUAD,
        113 => layout_masks::SURROUND,
        115 => layout_masks::FOUR_POINT_ZERO,
        117 => layout_masks::FIVE_POINT_ZERO,
        121 => layout_masks::FIVE_POINT_ONE,
        126 => layout_masks::SEVEN_POINT_ONE_WIDE,
        128 => layout_masks::SEVEN_POINT_ONE,
        130 => layout_masks::SIX_POINT_ONE_FIVE_BACK,
        131 => layout_masks::TWO_POINT_ONE,
        132 => layout_masks::TWO_POINT_TWO,
        133 => layout_masks::TWO_POINT_ONE_RAW,
        134 => layout_masks::TWO_POINT_ONE_LFE,
        135 => layout_masks::QUAD_LFE,
        136 => layout_masks::THREE_POINT_ONE,
        137 => layout_masks::FOUR_POINT_ONE,
        _ => return None,
    };
    Some(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_table_roundtrip() {
        assert_eq!(aiff_codec_get_id(tag(b'N', b'O', b'N', b'E')), AV_CODEC_ID_PCM_S16BE);
        assert_eq!(aiff_codec_get_id(tag(b's', b'o', b'w', b't')), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(aiff_codec_get_tag(AV_CODEC_ID_PCM_S16BE), Some(TAG_NONE));
        assert_eq!(aiff_codec_get_tag(AV_CODEC_ID_PCM_S24BE), Some(TAG_NONE));
        assert_eq!(aiff_codec_get_id(0x1234_5678), AV_CODEC_ID_NONE);
        assert_eq!(aiff_codec_get_tag(AV_CODEC_ID_MP3), None);
    }

    #[test]
    fn bps_mapping() {
        assert_eq!(aiff_codec_get_id_bps(8), AV_CODEC_ID_PCM_S8);
        assert_eq!(aiff_codec_get_id_bps(16), AV_CODEC_ID_PCM_S16BE);
        assert_eq!(aiff_codec_get_id_bps(24), AV_CODEC_ID_PCM_S24BE);
        assert_eq!(aiff_codec_get_id_bps(32), AV_CODEC_ID_PCM_S32BE);
        assert_eq!(aiff_codec_get_id_bps(33), AV_CODEC_ID_NONE);
        assert_eq!(bits_per_sample(AV_CODEC_ID_PCM_F32BE), 32);
        assert_eq!(bits_per_sample(AV_CODEC_ID_ADPCM_IMA_QT), 0);
    }

    #[test]
    fn chan_roundtrip() {
        let p = chan_payload(layout_masks::FIVE_POINT_ONE_BACK);
        assert_eq!(u32::from_be_bytes([p[0], p[1], p[2], p[3]]), (121 << 16) | 6);
        // mov_chan decodes MPEG_5_1_A (tag 121) as side-channel 5.1 (0x60F).
        assert_eq!(
            chan_layout_tag_to_mask((121 << 16) | 6),
            Some(layout_masks::FIVE_POINT_ONE)
        );
        assert_eq!(
            chan_payload(layout_masks::FIVE_POINT_ONE),
            chan_payload(layout_masks::FIVE_POINT_ONE_BACK)
        );
        let weird = chan_payload(0x0000_0000_0001_0001);
        assert_eq!(u32::from_be_bytes([weird[0], weird[1], weird[2], weird[3]]), 0x10000);
        assert_eq!(u32::from_be_bytes([weird[4], weird[5], weird[6], weird[7]]), 0x10001);
    }
}
