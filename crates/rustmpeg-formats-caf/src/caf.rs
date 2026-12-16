//! CAF shared helpers — `libavformat/caf.c` tag tables plus the subset of
//! `mov_chan.c`/`isom.c`/`riffdec.c` needed by the CAF demuxer/muxer.

use rustmpeg_codec_core::codec_id::*;

/// Pack four fourcc bytes as a big-endian u32 (`MKBETAG`).
#[must_use]
pub const fn btag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | (d as u32)
}

/// Pack four fourcc bytes as a little-endian u32 (`MKTAG`).
#[must_use]
pub const fn ltag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `ff_codec_caf_tags` (upstream order; first match wins in reverse
/// lookup for muxing).
pub const CAF_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_AAC, ltag(b'a', b'a', b'c', b' ')),
    (AV_CODEC_ID_AAC, ltag(b'a', b'a', b'c', b'l')),
    (AV_CODEC_ID_AC3, ltag(b'a', b'c', b'-', b'3')),
    (AV_CODEC_ID_ADPCM_IMA_QT, ltag(b'i', b'm', b'a', b'4')),
    (AV_CODEC_ID_ADPCM_IMA_WAV, ltag(b'm', b's', 0, 17)),
    (AV_CODEC_ID_ADPCM_MS, ltag(b'm', b's', 0, 2)),
    (AV_CODEC_ID_ALAC, ltag(b'a', b'l', b'a', b'c')),
    (AV_CODEC_ID_AMR_NB, ltag(b's', b'a', b'm', b'r')),
    (AV_CODEC_ID_GSM, ltag(b'a', b'g', b's', b'm')),
    (AV_CODEC_ID_GSM_MS, ltag(b'm', b's', 0, b'1')),
    (AV_CODEC_ID_ILBC, ltag(b'i', b'l', b'b', b'c')),
    (AV_CODEC_ID_FLAC, ltag(b'f', b'l', b'a', b'c')),
    (AV_CODEC_ID_MACE3, ltag(b'M', b'A', b'C', b'3')),
    (AV_CODEC_ID_MACE6, ltag(b'M', b'A', b'C', b'6')),
    (AV_CODEC_ID_MP1, ltag(b'.', b'm', b'p', b'1')),
    (AV_CODEC_ID_MP2, ltag(b'.', b'm', b'p', b'2')),
    (AV_CODEC_ID_MP3, ltag(b'.', b'm', b'p', b'3')),
    (AV_CODEC_ID_MP3, ltag(b'm', b's', 0, b'U')),
    (AV_CODEC_ID_OPUS, ltag(b'o', b'p', b'u', b's')),
    (AV_CODEC_ID_PCM_ALAW, ltag(b'a', b'l', b'a', b'w')),
    (AV_CODEC_ID_PCM_MULAW, ltag(b'u', b'l', b'a', b'w')),
    (AV_CODEC_ID_QCELP, ltag(b'Q', b'c', b'l', b'p')),
    (AV_CODEC_ID_QDM2, ltag(b'Q', b'D', b'M', b'2')),
    (AV_CODEC_ID_QDMC, ltag(b'Q', b'D', b'M', b'C')),
    (AV_CODEC_ID_PCM_S8, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S16LE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S16BE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S24LE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S24BE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S32LE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S32BE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_F32LE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_F32BE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_F64LE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_F64BE, ltag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_get_id(ff_codec_caf_tags, tag)` (first matching codec).
#[must_use]
pub fn caf_codec_get_id(tag: u32) -> i32 {
    for &(id, t) in CAF_CODEC_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag(ff_codec_caf_tags, codec_id)`.
#[must_use]
pub fn caf_codec_get_tag(codec_id: i32) -> Option<u32> {
    for &(id, t) in CAF_CODEC_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if id == codec_id {
            return Some(t);
        }
    }
    None
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (riffdec.c).
#[must_use]
pub fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 => {
                if be { AV_CODEC_ID_PCM_F32BE } else { AV_CODEC_ID_PCM_F32LE }
            }
            64 => {
                if be { AV_CODEC_ID_PCM_F64BE } else { AV_CODEC_ID_PCM_F64LE }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        return match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => if be { AV_CODEC_ID_PCM_S16BE } else { AV_CODEC_ID_PCM_S16LE },
            3 => if be { AV_CODEC_ID_PCM_S24BE } else { AV_CODEC_ID_PCM_S24LE },
            4 => if be { AV_CODEC_ID_PCM_S32BE } else { AV_CODEC_ID_PCM_S32LE },
            8 => if be { AV_CODEC_ID_PCM_S64BE } else { AV_CODEC_ID_PCM_S64LE },
            _ => AV_CODEC_ID_NONE,
        };
    }
    AV_CODEC_ID_NONE
}

/// `ff_mov_get_lpcm_codec_id(bps, flags)` (isom.h inline): lpcm flags
/// 0x1 = float, 0x2 = big-endian, 0x4 = signed.
#[must_use]
pub fn mov_get_lpcm_codec_id(bps: i32, flags: i32) -> i32 {
    ff_get_pcm_codec_id(bps, flags & 1 != 0, flags & 2 != 0, if flags & 4 != 0 { -1 } else { 0 })
}

/// `av_get_bits_per_sample(codec_id)` for CAF muxer's `mBitsPerChannel`.
#[must_use]
pub fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => 16,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => 24,
        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE => 32,
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE => 32,
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => 64,
        _ => 0,
    }
}

/// Channel layout constants (libavutil/channel_layout.h) used by the
/// CAF `chan` chunk helper (`ff_mov_write_chan` / `ff_mov_read_chan`).
pub mod layout_masks {
    pub const MONO: u64 = 0x4;
    pub const STEREO: u64 = 0x3;
    pub const TWO_POINT_ONE: u64 = 0x103; // stereo + back center
    pub const TWO_POINT_TWO: u64 = 0x603; // stereo + side l/r
    pub const QUAD: u64 = 0x33; // stereo + back l/r
    pub const SURROUND: u64 = 0x7; // stereo + front center
    pub const FOUR_POINT_ZERO: u64 = 0x107;
    pub const FIVE_POINT_ZERO: u64 = 0x607;
    pub const FIVE_POINT_ONE: u64 = 0x60F;
    pub const FIVE_POINT_ZERO_BACK: u64 = 0x37;
    pub const FIVE_POINT_ONE_BACK: u64 = 0x3F;
    pub const SEVEN_POINT_ONE: u64 = 0x63F;
    pub const SEVEN_POINT_ONE_WIDE: u64 = 0xC7;
    pub const TWO_POINT_ONE_LFE: u64 = 0x10B;
    pub const QUAD_LFE: u64 = 0x3B;
    pub const TWO_POINT_TWO_LFE: u64 = 0x60B;
    pub const TWO_POINT_ONE_RAW: u64 = 0xB;
    pub const THREE_POINT_ONE: u64 = 0xF;
    pub const FOUR_POINT_ONE: u64 = 0x10F;
    pub const SIX_POINT_ONE_FIVE_BACK: u64 = 0x6000_003F;
}

/// `mov_channel_layout` (isom.c) restricted to the tags used by
/// `ff_mov_write_chan` (mask -> tag).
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
    (layout_masks::SIX_POINT_ONE_FIVE_BACK, (130 << 16) | 8),
    (layout_masks::TWO_POINT_ONE_RAW, (133 << 16) | 3),
    (layout_masks::TWO_POINT_ONE_LFE, (134 << 16) | 4),
    (layout_masks::QUAD_LFE, (135 << 16) | 4),
    (layout_masks::TWO_POINT_TWO_LFE, (135 << 16) | 4),
    (layout_masks::THREE_POINT_ONE, (136 << 16) | 4),
    (layout_masks::FOUR_POINT_ONE, (137 << 16) | 5),
];

/// `ff_mov_write_chan`: 12-byte channel layout payload.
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

/// Reverse map from a CAF `chan` layout tag to a native mask for the
/// tags `chan_payload` can emit.
#[must_use]
pub fn chan_tag_to_mask(layout_tag: u32) -> Option<u64> {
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
    fn lpcm_mapping() {
        // flags passed through (flags ^ 0x2) | 0x4: bit0 float, bit1 be, bit2 signed
        assert_eq!(mov_get_lpcm_codec_id(16, (0 ^ 0x2) | 0x4), AV_CODEC_ID_PCM_S16BE);
        assert_eq!(mov_get_lpcm_codec_id(16, (2 ^ 0x2) | 0x4), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(mov_get_lpcm_codec_id(24, (2 ^ 0x2) | 0x4), AV_CODEC_ID_PCM_S24LE);
        assert_eq!(mov_get_lpcm_codec_id(32, (1 ^ 0x2) | 0x4), AV_CODEC_ID_PCM_F32BE);
        assert_eq!(mov_get_lpcm_codec_id(32, (3 ^ 0x2) | 0x4), AV_CODEC_ID_PCM_F32LE);
        assert_eq!(mov_get_lpcm_codec_id(8, (0 ^ 0x2) | 0x4), AV_CODEC_ID_PCM_S8);
        assert_eq!(mov_get_lpcm_codec_id(24, (3 ^ 0x2) | 0x4), AV_CODEC_ID_NONE);
    }

    #[test]
    fn tag_lookup() {
        assert_eq!(caf_codec_get_id(ltag(b'l', b'p', b'c', b'm')), AV_CODEC_ID_PCM_S8);
        assert_eq!(caf_codec_get_tag(AV_CODEC_ID_PCM_S16BE), Some(ltag(b'l', b'p', b'c', b'm')));
        assert_eq!(caf_codec_get_tag(AV_CODEC_ID_PCM_S16LE), Some(ltag(b'l', b'p', b'c', b'm')));
        assert_eq!(caf_codec_get_tag(AV_CODEC_ID_AAC), Some(ltag(b'a', b'a', b'c', b' ')));
        assert_eq!(caf_codec_get_id(0x1234_5678), AV_CODEC_ID_NONE);
    }

    #[test]
    fn chan_roundtrip() {
        let p = chan_payload(layout_masks::STEREO);
        assert_eq!(chan_tag_to_mask(u32::from_be_bytes([p[0], p[1], p[2], p[3]])), Some(layout_masks::STEREO));
        let p = chan_payload(layout_masks::FIVE_POINT_ONE);
        assert_eq!(u32::from_be_bytes([p[0], p[1], p[2], p[3]]), (121 << 16) | 6);
        assert_eq!(chan_tag_to_mask((121 << 16) | 6), Some(layout_masks::FIVE_POINT_ONE));
    }
}
