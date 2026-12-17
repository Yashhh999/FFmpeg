//! MXF muxer - literal port of `libavformat/mxfenc.c` (FFmpeg release/9.1).
//!
//! The C muxer is registered three times (`mxf`, `mxf_opatom`, `mxf_d10`); the
//! port exposes them as [`MxfMuxer::new`], [`MxfMuxer::new_opatom`] and
//! [`MxfMuxer::new_d10`]. OP1a, OPAtom and D-10 share one state machine:
//! `mxf_init` initializes the streams, the first packet lazily writes the
//! header partition (primer pack, header metadata sets), essence packets are
//! interleaved by [`Interleaver`], body partitions/index table segments are
//! emitted every `EDIT_UNITS_PER_BODY` edit units, and the footer writes the
//! last index segment plus the random index pack.
//!
//! As in the other workspace muxers, `AVIOContext` is represented by the
//! write-only [`AvioWrite`] trait. Every upstream seek-back is therefore
//! recorded as a patch while the muxer runs and replayed on the finished
//! buffer by [`MxfMuxer::patch_header`] (the same convention as ASF/W64). The
//! muxer itself is fully functional without ever seeking.
//!
//! Documented limits (infrastructure not present in this workspace):
//! - `AVPacketSideData` mastering-display metadata has no `AVCodecParameters`
//!   slot: the 0x8301-0x8304 primer entries are always declared unused, as
//!   upstream does when the side data is absent.
//! - Bitstream filters (`pcm_rechunk`, `eia608_to_smpte436m`,
//!   `h264_mp4toannexb`) are not part of the muxer API: callers hand over
//!   packets already in the shape the filters would produce (the MXF
//!   demuxer's edit-unit packets need no rechunking).
//! - `av_get_random_seed` has no libavutil counterpart here: a time-seeded
//!   xorshift generator is used for the UMID in non-bitexact mode. Bitexact
//!   mode (`AVFMT_FLAG_BITEXACT`) leaves the UMID zeroed exactly like
//!   upstream.
//! - `av_log` output is not part of the API; the warning/error paths return
//!   the same error codes as upstream.
//!
//! The byte-identical oracle matrix covers OP1a (MPEG-2, DV, JPEG 2000,
//! ProRes, FFV1, PCM, A/V), OPAtom PCM and long files crossing body
//! partitions. The D-10, H.264 and S436M-ANC paths are implemented but not
//! byte-compared: D-10 needs a strict CBR MPEG-2 encoder producing exactly
//! one edit unit per frame, H.264 needs the parser/`h264_mp4toannexb` stage
//! and S436M-ANC needs the `eia608_to_smpte436m` bitstream filter.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{color, field_order};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, OutputFormat, flags};
use rustmpeg_util::opt::{AV_DICT_IGNORE_SUFFIX, AVDictionary, AVDictionaryEntry, av_dict_get};
use rustmpeg_util::{
    AVPacket, AVRational, AvRounding, av_mul_q, av_pix_fmt_desc_get, av_reduce, av_rescale_rnd,
};

use crate::mxf::{
    COLOR_PRIMARIES_ULS, COLOR_SPACE_ULS, COLOR_TRC_ULS, DATA_DEFINITION_ULS,
    FF_MXF_RANDOM_INDEX_PACK_KEY, MXF_INDIRECT_VALUE_UTF16LE, MetaSetType, Uid,
};
use crate::timecode::{AV_TIMECODE_FLAG_DROPFRAME, AVTimecode, av_timecode_adjust_ntsc_framenum2};
use crate::utils::av_get_bits_per_sample;

// ---------------------------------------------------------------------------
// Small libavutil helpers
// ---------------------------------------------------------------------------

/// `av_clip`.
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_log2` for the unsigned 64-bit values used by `klv_ber_length`.
fn av_log2_u64(v: u64) -> u32 {
    if v == 0 { 0 } else { 63 - v.leading_zeros() }
}

/// `av_inv_q`.
fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

/// `ff_mxf_get_content_package_rate` (libavformat/mxf.c).
#[must_use]
pub fn ff_mxf_get_content_package_rate(time_base: AVRational) -> i32 {
    const RATES: &[(i32, AVRational)] = &[
        (2, AVRational { num: 1, den: 24 }),
        (
            3,
            AVRational {
                num: 1001,
                den: 24000,
            },
        ),
        (4, AVRational { num: 1, den: 25 }),
        (6, AVRational { num: 1, den: 30 }),
        (
            7,
            AVRational {
                num: 1001,
                den: 30000,
            },
        ),
        (8, AVRational { num: 1, den: 48 }),
        (
            9,
            AVRational {
                num: 1001,
                den: 48000,
            },
        ),
        (10, AVRational { num: 1, den: 50 }),
        (12, AVRational { num: 1, den: 60 }),
        (
            13,
            AVRational {
                num: 1001,
                den: 60000,
            },
        ),
        (14, AVRational { num: 1, den: 72 }),
        (
            15,
            AVRational {
                num: 1001,
                den: 72000,
            },
        ),
        (16, AVRational { num: 1, den: 75 }),
        (18, AVRational { num: 1, den: 90 }),
        (
            19,
            AVRational {
                num: 1001,
                den: 90000,
            },
        ),
        (20, AVRational { num: 1, den: 96 }),
        (
            21,
            AVRational {
                num: 1001,
                den: 96000,
            },
        ),
        (22, AVRational { num: 1, den: 100 }),
        (24, AVRational { num: 1, den: 120 }),
        (
            25,
            AVRational {
                num: 1001,
                den: 120000,
            },
        ),
    ];
    for &(rate, tb) in RATES {
        if time_base.num == tb.num && time_base.den == tb.den {
            return rate;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Constants (mxfenc.c)
// ---------------------------------------------------------------------------

/// `EDIT_UNITS_PER_BODY`.
pub const EDIT_UNITS_PER_BODY: u32 = 250;
/// `KAG_SIZE`.
pub const KAG_SIZE: u32 = 512;

/// `FF_COMPLIANCE_UNOFFICIAL`.
pub const FF_COMPLIANCE_UNOFFICIAL: i32 = -2;
/// `FF_COMPLIANCE_NORMAL`.
pub const FF_COMPLIANCE_NORMAL: i32 = 0;

// Reference libavformat version of FFmpeg release/9.1 (libavformat/version.h).
const LIBAVFORMAT_VERSION_MAJOR: u16 = 63;
const LIBAVFORMAT_VERSION_MINOR: u16 = 16;
const LIBAVFORMAT_VERSION_MICRO: u16 = 100;
/// `AV_STRINGIFY(LIBAVFORMAT_VERSION)`.
const LIBAVFORMAT_VERSION_STRING: &str = "63.16.100";

const PRODUCT_UID: Uid = [
    0xAD, 0xAB, 0x44, 0x24, 0x2f, 0x25, 0x4d, 0xc7, 0x92, 0xff, 0x29, 0xbd, 0x00, 0x0c, 0x00, 0x02,
];
const UUID_BASE: [u8; 10] = [0xAD, 0xAB, 0x44, 0x24, 0x2f, 0x25, 0x4d, 0xc7, 0x92, 0xff];
const UMID_UL: [u8; 13] = [
    0x06, 0x0A, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x01, 0x0D, 0x00, 0x13,
];

/// Complete key for operation pattern, partitions and primer pack.
pub const OP1A_UL: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x01, 0x09, 0x00,
];
/// `opatom_ul`.
pub const OPATOM_UL: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0D, 0x01, 0x02, 0x01, 0x10, 0x03, 0x00, 0x00,
];
/// `footer_partition_key` (ClosedComplete).
pub const FOOTER_PARTITION_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x04, 0x04, 0x00,
];
/// `primer_pack_key`.
pub const PRIMER_PACK_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x05, 0x01, 0x00,
];
/// `index_table_segment_key`.
pub const INDEX_TABLE_SEGMENT_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x10, 0x01, 0x00,
];
/// `header_open_partition_key` (OpenIncomplete).
pub const HEADER_OPEN_PARTITION_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x02, 0x01, 0x00,
];
/// `header_closed_partition_key` (ClosedComplete).
pub const HEADER_CLOSED_PARTITION_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x02, 0x04, 0x00,
];
/// `klv_fill_key`.
pub const KLV_FILL_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x10, 0x01, 0x00, 0x00, 0x00,
];
/// `body_partition_key` (ClosedComplete).
pub const BODY_PARTITION_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x03, 0x04, 0x00,
];
/// `mxf_rgba_descriptor_key`.
pub const MXF_RGBA_DESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x29, 0x00,
];
/// `header_metadata_key` (partial key, 13 bytes).
pub const HEADER_METADATA_KEY: [u8; 13] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01,
];
/// `multiple_desc_ul`.
pub const MULTIPLE_DESC_UL: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x7F, 0x01, 0x00,
];

const MXF_MASTERING_PREFIX: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x04, 0x20, 0x04, 0x01, 0x01,
];

/// `FF_MXF_MASTERING_CHROMA_DEN`.
pub const FF_MXF_MASTERING_CHROMA_DEN: i64 = 50000;
/// `FF_MXF_MASTERING_LUMA_DEN`.
pub const FF_MXF_MASTERING_LUMA_DEN: i64 = 10000;

// ---------------------------------------------------------------------------
// Essence container table (mxf_essence_container_uls)
// ---------------------------------------------------------------------------

/// `enum ULIndex`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum EssenceIndex {
    Mpeg2 = 0,
    Aes3,
    Wav,
    D10Video,
    D10Audio,
    Dv,
    Dnxhd,
    Jpeg2000,
    H264,
    S436m,
    Prores,
    Ffv1,
}

/// Descriptor writer selector (`write_desc` function pointers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorKind {
    Cdci,
    Aes3,
    Wav,
    GenericSound,
    S436m,
}

/// One `MXFContainerEssenceEntry`.
#[derive(Debug, Clone, Copy)]
pub struct MxfContainerEssenceEntry {
    pub container_ul: Uid,
    pub element_ul: Uid,
    pub codec_ul: Uid,
    pub write_desc: DescriptorKind,
}

const fn essence(
    container_ul: Uid,
    element_ul: Uid,
    codec_ul: Uid,
    d: DescriptorKind,
) -> MxfContainerEssenceEntry {
    MxfContainerEssenceEntry {
        container_ul,
        element_ul,
        codec_ul,
        write_desc: d,
    }
}

/// `mxf_essence_container_uls`.
pub static MXF_ESSENCE_CONTAINER_ULS: [MxfContainerEssenceEntry; 12] = [
    // MPEG-2
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x04,
            0x60, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x15, 0x01,
            0x05, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x00,
            0x00, 0x00,
        ],
        DescriptorKind::Cdci,
    ),
    // AES3
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x06,
            0x03, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x16, 0x01,
            0x03, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x00, 0x00,
            0x00, 0x00,
        ],
        DescriptorKind::Aes3,
    ),
    // WAV
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x06,
            0x01, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x16, 0x01,
            0x01, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x00, 0x00,
            0x00, 0x00,
        ],
        DescriptorKind::Wav,
    ),
    // D-10 Video
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01,
            0x01, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x05, 0x01,
            0x01, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02,
            0x01, 0x01,
        ],
        DescriptorKind::Cdci,
    ),
    // D-10 Audio
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01,
            0x01, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x06, 0x01,
            0x10, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x00, 0x00,
            0x00, 0x00,
        ],
        DescriptorKind::GenericSound,
    ),
    // DV
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x7F, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x18, 0x01,
            0x01, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x00,
            0x00, 0x00,
        ],
        DescriptorKind::Cdci,
    ),
    // DNxHD
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x11,
            0x01, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x15, 0x01,
            0x0C, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02, 0x71, 0x01,
            0x00, 0x00,
        ],
        DescriptorKind::Cdci,
    ),
    // JPEG2000
    essence(
        [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x07, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x0c,
            0x01, 0x00,
        ],
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x15, 0x01,
            0x08, 0x00,
        ],
        [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x07, 0x04, 0x01, 0x02, 0x02, 0x03, 0x01,
            0x01, 0x00,
        ],
        DescriptorKind::Cdci,
    ),
    // H.264
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x10,
            0x60, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x15, 0x01,
            0x05, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x00,
            0x00, 0x00,
        ],
        DescriptorKind::Cdci,
    ),
    // S436M ANC
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x0e,
            0x00, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x17, 0x01,
            0x02, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x01,
            0x5C, 0x00,
        ],
        DescriptorKind::S436m,
    ),
    // ProRes
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x1c,
            0x01, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x15, 0x01,
            0x17, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x03, 0x00,
        ],
        DescriptorKind::Cdci,
    ),
    // FFV1
    essence(
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x23,
            0x01, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x15, 0x01,
            0x1d, 0x00,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09,
            0x00, 0x00,
        ],
        DescriptorKind::Cdci,
    ),
];

/// `mxf_essence_mappings`.
pub static MXF_ESSENCE_MAPPINGS: &[(i32, EssenceIndex)] = &[
    (AV_CODEC_ID_MPEG2VIDEO, EssenceIndex::Mpeg2),
    (AV_CODEC_ID_PCM_S24LE, EssenceIndex::Aes3),
    (AV_CODEC_ID_PCM_S16LE, EssenceIndex::Aes3),
    (AV_CODEC_ID_DVVIDEO, EssenceIndex::Dv),
    (AV_CODEC_ID_DNXHD, EssenceIndex::Dnxhd),
    (AV_CODEC_ID_JPEG2000, EssenceIndex::Jpeg2000),
    (AV_CODEC_ID_H264, EssenceIndex::H264),
    (AV_CODEC_ID_PRORES, EssenceIndex::Prores),
    (AV_CODEC_ID_FFV1, EssenceIndex::Ffv1),
];

/// `mxf_d10_codec_uls`.
pub static MXF_D10_CODEC_ULS: [Uid; 6] = [
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x01,
        0x01,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x01,
        0x02,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x01,
        0x03,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x01,
        0x04,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x01,
        0x05,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x01,
        0x06,
    ],
];

/// `mxf_d10_container_uls`.
pub static MXF_D10_CONTAINER_ULS: [Uid; 6] = [
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01, 0x01,
        0x01,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01, 0x02,
        0x01,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01, 0x03,
        0x01,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01, 0x04,
        0x01,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01, 0x05,
        0x01,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x01, 0x06,
        0x01,
    ],
];

/// `mxf_ffv1_codec_uls`.
pub static MXF_FFV1_CODEC_ULS: [Uid; 5] = [
    [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09, 0x01,
        0x00,
    ],
    [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09, 0x02,
        0x00,
    ],
    [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09, 0x03,
        0x00,
    ],
    [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09, 0x04,
        0x00,
    ],
    [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0D, 0x04, 0x01, 0x02, 0x02, 0x03, 0x09, 0x05,
        0x00,
    ],
];

/// `mxf_dv_uls`: (container, codec).
pub static MXF_DV_ULS: [(Uid, Uid); 10] = [
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x01, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x01,
            0x01, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x02, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x01,
            0x02, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x40, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x01, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x41, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x02, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x50, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x03, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x51, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x04, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x60, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x05, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x61, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x06, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x62, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x07, 0x00,
        ],
    ),
    (
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x02,
            0x63, 0x01,
        ],
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02, 0x02, 0x02,
            0x08, 0x00,
        ],
    ),
];

/// `mxf_prores_codec_uls`.
pub static MXF_PRORES_CODEC_ULS: [(i32, Uid); 6] = [
    (
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x01, 0x00,
        ],
    ),
    (
        1,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x02, 0x00,
        ],
    ),
    (
        2,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x03, 0x00,
        ],
    ),
    (
        3,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x04, 0x00,
        ],
    ),
    (
        4,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x05, 0x00,
        ],
    ),
    (
        5,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x03, 0x06,
            0x06, 0x00,
        ],
    ),
];

/// `mxf_dnxhd_codec_uls`: (cid, interlaced, codec UL).
pub static MXF_DNXHD_CODEC_ULS: [(u16, u8, Uid); 20] = [
    (
        1235,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        1237,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x03,
            0x00, 0x00,
        ],
    ),
    (
        1238,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x04,
            0x00, 0x00,
        ],
    ),
    (
        1241,
        1,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x07,
            0x00, 0x00,
        ],
    ),
    (
        1242,
        1,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x08,
            0x00, 0x00,
        ],
    ),
    (
        1243,
        1,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x09,
            0x00, 0x00,
        ],
    ),
    (
        1244,
        1,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x0a,
            0x00, 0x00,
        ],
    ),
    (
        1250,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x10,
            0x00, 0x00,
        ],
    ),
    (
        1251,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x11,
            0x00, 0x00,
        ],
    ),
    (
        1252,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x12,
            0x00, 0x00,
        ],
    ),
    (
        1253,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x13,
            0x00, 0x00,
        ],
    ),
    (
        1256,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x16,
            0x00, 0x00,
        ],
    ),
    (
        1258,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x18,
            0x00, 0x00,
        ],
    ),
    (
        1259,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x19,
            0x00, 0x00,
        ],
    ),
    (
        1260,
        1,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x1a,
            0x00, 0x00,
        ],
    ),
    (
        1270,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x24,
            0x00, 0x00,
        ],
    ),
    (
        1271,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x25,
            0x00, 0x00,
        ],
    ),
    (
        1272,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x26,
            0x00, 0x00,
        ],
    ),
    (
        1273,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x27,
            0x00, 0x00,
        ],
    ),
    (
        1274,
        0,
        [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x71, 0x28,
            0x00, 0x00,
        ],
    ),
];

/// `mxf_mpeg2_codec_uls`.
pub static MXF_MPEG2_CODEC_ULS: [Uid; 10] = [
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x01, 0x10,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x01, 0x11,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x02,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x02, 0x03,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x03, 0x02,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x03, 0x03,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x04, 0x02,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x04, 0x03,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x05, 0x02,
        0x00,
    ],
    [
        0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x05, 0x03,
        0x00,
    ],
];

/// `mxf_h264_codec_uls` entry: (uid, frame_size, profile, interlaced, intra_only).
pub struct MxfH264CodecUl {
    pub uid: Uid,
    pub frame_size: i32,
    pub profile: u8,
    pub interlaced: u8,
    pub intra_only: i8,
}

/// `mxf_h264_codec_uls`.
pub static MXF_H264_CODEC_ULS: [MxfH264CodecUl; 23] = [
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x11, 0x01,
        ],
        frame_size: 0,
        profile: 66,
        interlaced: 0,
        intra_only: -1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x20, 0x01,
        ],
        frame_size: 0,
        profile: 77,
        interlaced: 0,
        intra_only: -1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x30, 0x01,
        ],
        frame_size: 0,
        profile: 88,
        interlaced: 0,
        intra_only: -1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x40, 0x01,
        ],
        frame_size: 0,
        profile: 100,
        interlaced: 0,
        intra_only: -1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x50, 0x01,
        ],
        frame_size: 0,
        profile: 110,
        interlaced: 0,
        intra_only: 0,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x60, 0x01,
        ],
        frame_size: 0,
        profile: 122,
        interlaced: 0,
        intra_only: 0,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31,
            0x70, 0x01,
        ],
        frame_size: 0,
        profile: 244,
        interlaced: 0,
        intra_only: 0,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x20, 0x01,
        ],
        frame_size: 0,
        profile: 110,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x21, 0x01,
        ],
        frame_size: 232960,
        profile: 110,
        interlaced: 1,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x21, 0x02,
        ],
        frame_size: 281088,
        profile: 110,
        interlaced: 1,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x21, 0x03,
        ],
        frame_size: 232960,
        profile: 110,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x21, 0x04,
        ],
        frame_size: 281088,
        profile: 110,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x21, 0x08,
        ],
        frame_size: 116736,
        profile: 110,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x21, 0x09,
        ],
        frame_size: 140800,
        profile: 110,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x30, 0x01,
        ],
        frame_size: 0,
        profile: 122,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x31, 0x01,
        ],
        frame_size: 472576,
        profile: 122,
        interlaced: 1,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x31, 0x02,
        ],
        frame_size: 568832,
        profile: 122,
        interlaced: 1,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x31, 0x03,
        ],
        frame_size: 472576,
        profile: 122,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x31, 0x04,
        ],
        frame_size: 568832,
        profile: 122,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x31, 0x08,
        ],
        frame_size: 236544,
        profile: 122,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x31, 0x09,
        ],
        frame_size: 284672,
        profile: 122,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x40, 0x01,
        ],
        frame_size: 0,
        profile: 244,
        interlaced: 0,
        intra_only: 1,
    },
    MxfH264CodecUl {
        uid: [
            0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x01, 0x02, 0x02, 0x01, 0x32,
            0x50, 0x01,
        ],
        frame_size: 0,
        profile: 44,
        interlaced: 0,
        intra_only: -1,
    },
];

// ---------------------------------------------------------------------------
// Local tag batch (mxf_local_tag_batch)
// ---------------------------------------------------------------------------

fn mastering_uid(last: u8) -> Uid {
    let mut uid = [0u8; 16];
    uid[..13].copy_from_slice(&MXF_MASTERING_PREFIX);
    uid[13] = last;
    uid
}

/// `mxf_local_tag_batch` as (local tag, 16-byte UL) in table order. The
/// order is ABI-relevant: the primer pack writes the surviving entries in
/// this order.
#[must_use]
pub fn mxf_local_tag_batch() -> Vec<(u16, Uid)> {
    vec![
        // preface set
        (
            0x3C0A,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x15, 0x02, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3B02,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x02, 0x04,
                0x00, 0x00,
            ],
        ),
        (
            0x3B05,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x01, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3B07,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x01, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3B06,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x04,
                0x00, 0x00,
            ],
        ),
        (
            0x3B03,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x3B09,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x02, 0x02, 0x03, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3B0A,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x02, 0x02, 0x10, 0x02, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x3B0B,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x02, 0x02, 0x10, 0x02, 0x02,
                0x00, 0x00,
            ],
        ),
        // Identification
        (
            0x3C09,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3C01,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x02, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x3C02,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x03, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x3C03,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3C04,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x05, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x3C05,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x07, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3C06,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x02, 0x03,
                0x00, 0x00,
            ],
        ),
        (
            0x3C07,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x0A, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3C08,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x06, 0x01,
                0x00, 0x00,
            ],
        ),
        // Content Storage
        (
            0x1901,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x05, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x1902,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x05, 0x02,
                0x00, 0x00,
            ],
        ),
        // Essence Container Data
        (
            0x2701,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x06, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3F07,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x01, 0x03, 0x04, 0x04, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        // Package
        (
            0x4401,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x15, 0x10, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x4405,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x01, 0x03,
                0x00, 0x00,
            ],
        ),
        (
            0x4404,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x02, 0x05,
                0x00, 0x00,
            ],
        ),
        (
            0x4402,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x01, 0x03, 0x03, 0x02, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x4403,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x05,
                0x00, 0x00,
            ],
        ),
        (
            0x4701,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x03,
                0x00, 0x00,
            ],
        ),
        // Track
        (
            0x4801,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x01, 0x07, 0x01, 0x01, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x4804,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x01, 0x04, 0x01, 0x03, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x4B01,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x30, 0x04, 0x05, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x4B02,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x03, 0x01, 0x03,
                0x00, 0x00,
            ],
        ),
        (
            0x4803,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x04,
                0x00, 0x00,
            ],
        ),
        // Sequence
        (
            0x0201,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x07, 0x01, 0x00, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x0202,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x02, 0x01, 0x01, 0x03,
                0x00, 0x00,
            ],
        ),
        (
            0x1001,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x09,
                0x00, 0x00,
            ],
        ),
        // Source Clip
        (
            0x1201,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x03, 0x01, 0x04,
                0x00, 0x00,
            ],
        ),
        (
            0x1101,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x03, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x1102,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x03, 0x02, 0x00,
                0x00, 0x00,
            ],
        ),
        // Timecode Component
        (
            0x1501,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x03, 0x01, 0x05,
                0x00, 0x00,
            ],
        ),
        (
            0x1502,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x04, 0x01, 0x01, 0x02, 0x06,
                0x00, 0x00,
            ],
        ),
        (
            0x1503,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x04, 0x01, 0x01, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        // File Descriptor
        (
            0x3F01,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x01, 0x04, 0x06, 0x0B,
                0x00, 0x00,
            ],
        ),
        (
            0x3006,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x06, 0x01, 0x01, 0x03, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3001,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x01, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3002,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x02, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3004,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x01, 0x02,
                0x00, 0x00,
            ],
        ),
        // Generic Picture Essence Descriptor
        (
            0x320C,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x03, 0x01, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x320D,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x03, 0x02, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3203,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x02, 0x02, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3202,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x02, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3216,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x03, 0x02, 0x08, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3205,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x08, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3204,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x07, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3206,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x09, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3207,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x0A, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3209,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x0C, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3208,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x0B, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x320A,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x0D, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x320B,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x0E, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3217,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x03, 0x02, 0x07, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x320E,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x01, 0x01, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3210,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x02, 0x01, 0x01, 0x01,
                0x02, 0x00,
            ],
        ),
        (
            0x321A,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x02, 0x01, 0x01, 0x03,
                0x01, 0x00,
            ],
        ),
        (
            0x3219,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x09, 0x04, 0x01, 0x02, 0x01, 0x01, 0x06,
                0x01, 0x00,
            ],
        ),
        (
            0x3213,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x18, 0x01, 0x02, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3214,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x18, 0x01, 0x03, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3201,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x06, 0x01, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3212,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x03, 0x01, 0x06, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3215,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x05, 0x01, 0x13, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        // CDCI Picture Essence Descriptor
        (
            0x3301,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x05, 0x03, 0x0A, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3302,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3308,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x05, 0x01, 0x10, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3303,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x06, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3307,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x18, 0x01, 0x04, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3304,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x03, 0x03, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3305,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x03, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3306,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x01, 0x05, 0x03, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        // RGBA Picture Essence Descriptor
        (
            0x3401,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x05, 0x03, 0x06, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3406,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x05, 0x03, 0x0B, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3407,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x05, 0x03, 0x0C, 0x00,
                0x00, 0x00,
            ],
        ),
        // Generic Sound Essence Descriptor
        (
            0x3D02,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x02, 0x03, 0x01, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3D03,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x01, 0x01, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x3D04,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x02, 0x01, 0x01, 0x03, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3D07,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x01, 0x01, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3D01,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x02, 0x03, 0x03, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3D06,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x02, 0x04, 0x02, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        // Index Table Segment
        (
            0x3F0B,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x05, 0x30, 0x04, 0x06, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3F0C,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x07, 0x02, 0x01, 0x03, 0x01, 0x0A,
                0x00, 0x00,
            ],
        ),
        (
            0x3F0D,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x07, 0x02, 0x02, 0x01, 0x01, 0x02,
                0x00, 0x00,
            ],
        ),
        (
            0x3F05,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x06, 0x02, 0x01, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3F06,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x01, 0x03, 0x04, 0x05, 0x00, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3F08,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x04, 0x04, 0x01, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3F09,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x04, 0x04, 0x01, 0x06, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3F0A,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x04, 0x04, 0x02, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        // MPEG video Descriptor
        (
            0x8000,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x06, 0x02, 0x01, 0x0B,
                0x00, 0x00,
            ],
        ),
        (
            0x8003,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x06, 0x02, 0x01, 0x05,
                0x00, 0x00,
            ],
        ),
        (
            0x8004,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x06, 0x02, 0x01, 0x06,
                0x00, 0x00,
            ],
        ),
        (
            0x8006,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x06, 0x02, 0x01, 0x08,
                0x00, 0x00,
            ],
        ),
        (
            0x8007,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x06, 0x02, 0x01, 0x0A,
                0x00, 0x00,
            ],
        ),
        (
            0x8008,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x06, 0x02, 0x01, 0x09,
                0x00, 0x00,
            ],
        ),
        // Wave Audio Essence Descriptor
        (
            0x3D09,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x03, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x3D0A,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x02, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        // mxf_user_comments_local_tag
        (
            0x4406,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x02, 0x01, 0x02, 0x0C, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x5001,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x02, 0x01, 0x02, 0x09, 0x01,
                0x00, 0x00,
            ],
        ),
        (
            0x5003,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x02, 0x01, 0x02, 0x0A, 0x01,
                0x00, 0x00,
            ],
        ),
        // sub descriptor used AVC, JPEG2000 and FFV1
        (
            0x8100,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x09, 0x06, 0x01, 0x01, 0x04, 0x06, 0x10,
                0x00, 0x00,
            ],
        ),
        // mxf_avc_subdescriptor_local_tags
        (
            0x8200,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x06, 0x06, 0x01, 0x0E,
                0x00, 0x00,
            ],
        ),
        (
            0x8201,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x06, 0x06, 0x01, 0x0A,
                0x00, 0x00,
            ],
        ),
        (
            0x8202,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x06, 0x06, 0x01, 0x0D,
                0x00, 0x00,
            ],
        ),
        // ff_mxf_mastering_display_local_tags
        (0x8301, mastering_uid(0x01)),
        (0x8302, mastering_uid(0x02)),
        (0x8303, mastering_uid(0x03)),
        (0x8304, mastering_uid(0x04)),
        // FFV1
        (
            0xDFD9,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x06, 0x0C, 0x06, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0xDFDA,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x06, 0x0C, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0xDFDB,
            [
                0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x0E, 0x04, 0x01, 0x06, 0x0C, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        // ff_mxf_jpeg2000_local_tags
        (
            0x8401,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x01, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8402,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x02, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8403,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x03, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8404,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x04, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8405,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x05, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8406,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x06, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8407,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x07, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8408,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x08, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x8409,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x09, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x840A,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x0A, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x840B,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x0B, 0x00,
                0x00, 0x00,
            ],
        ),
        (
            0x840C,
            [
                0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x06, 0x03, 0x0E, 0x00,
                0x00, 0x00,
            ],
        ),
    ]
}

// ---------------------------------------------------------------------------
// Muxer state
// ---------------------------------------------------------------------------

/// The three upstream muxer registrations sharing mxfenc.c.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MxfVariant {
    /// `mxf` (OP1a).
    Mxf,
    /// `mxf_opatom`.
    OpAtom,
    /// `mxf_d10`.
    D10,
}

/// Muxer options (`mxf_options` / `d10_options` / `opatom_options`).
#[derive(Debug, Clone)]
pub struct MxfMuxerOptions {
    /// `signal_standard` (-1 = unset, 1..7 = bt601..smpte428).
    pub signal_standard: i32,
    /// `store_user_comments` (default 1 for `mxf`/`mxf_opatom`, 0 for D-10).
    pub store_user_comments: bool,
    /// `d10_channelcount` (D-10 only, -1 = use stream layout).
    pub d10_channel_count: i32,
    /// `mxf_audio_edit_rate` (OPAtom only, default 25/1).
    pub mxf_audio_edit_rate: AVRational,
}

impl Default for MxfMuxerOptions {
    fn default() -> Self {
        Self {
            signal_standard: -1,
            store_user_comments: true,
            d10_channel_count: 0,
            mxf_audio_edit_rate: AVRational::new(25, 1),
        }
    }
}

/// `MXFIndexEntry`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MxfIndexEntry {
    pub offset: u64,
    /// Offset of audio slice.
    pub slice_offset: u32,
    pub temporal_ref: u16,
    pub flags: u8,
}

/// `j2k_info_t`.
#[derive(Debug, Clone, Copy, Default)]
pub struct J2kInfo {
    pub j2k_cap: u16,
    pub j2k_rsiz: u16,
    pub j2k_xsiz: u32,
    pub j2k_ysiz: u32,
    pub j2k_x0siz: u32,
    pub j2k_y0siz: u32,
    pub j2k_xtsiz: u32,
    pub j2k_ytsiz: u32,
    pub j2k_xt0siz: u32,
    pub j2k_yt0siz: u32,
    pub j2k_comp_desc: [u8; 12],
}

/// `sc->sub_descriptor` (`enum MXFMetadataSetType` subset, 0 = none).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SubDescriptor {
    #[default]
    None,
    Avc,
    Jpeg2000,
    Ffv1,
}

/// `sc->picture_descriptor_key` (pointer identity in C).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PictureDescriptorKey {
    #[default]
    Cdci,
    MpegVideo,
    Rgba,
}

/// `MXFStreamContext`.
#[derive(Debug, Clone, Default)]
pub struct MxfStreamContext {
    /// Packet counter for muxed packets.
    pub pkt_cnt: i64,
    pub track_essence_element_key: Uid,
    /// Index in the essence container table (-1 = unset).
    pub index: i32,
    pub codec_ul: Uid,
    pub container_ul: Uid,
    /// Interleaving order when DTS are equal.
    pub order: i32,
    /// Whether the picture is interlaced (0/1, also used as a shift).
    pub interlaced: i32,
    /// tff = 1, bff = 2.
    pub field_dominance: i32,
    pub signal_standard: i32,
    pub temporal_reordering: i32,
    pub aspect_ratio: AVRational,
    /// GOP is closed, used in MPEG-2 frame parsing.
    pub closed_gop: i32,
    pub video_bit_rate: i32,
    pub slice_offset: i32,
    /// Frame size in bytes.
    pub frame_size: i32,
    /// All GOPs in the sequence are closed (MPEG-2 descriptor).
    pub seq_closed_gop: i32,
    /// Maximum GOP size (MPEG-2 descriptor).
    pub max_gop: i32,
    /// Maximum number of consecutive B pictures (MPEG-2 descriptor).
    pub b_picture_count: i32,
    /// Low delay (MPEG-2 descriptor).
    pub low_delay: i32,
    /// Format version (FFV1 descriptor).
    pub version: i32,
    /// Format micro version (FFV1 descriptor).
    pub micro_version: i32,
    pub j2k_info: J2kInfo,
    pub sub_descriptor: SubDescriptor,
    pub picture_descriptor_key: PictureDescriptorKey,
    /// Compression id (DNxHD).
    pub cid: i32,
}

impl MxfStreamContext {
    fn new() -> Self {
        Self {
            index: -1,
            aspect_ratio: AVRational::new(0, 1),
            seq_closed_gop: 0,
            ..Self::default()
        }
    }
}

/// A recorded seek-back write: `offset` in the final output, `data` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MxfPatch {
    pub offset: i64,
    pub data: Vec<u8>,
}

/// Interleaver node (`PacketListEntry`).
#[derive(Debug, Default)]
struct PacketEntry {
    pkt: Option<AVPacket>,
    next: Option<usize>,
}

/// `mxf_interleave` + `ff_interleave_add_packet` + `mxf_interleave_get_packet`
/// state (the packet buffer lives in `AVFormatContext` upstream).
#[derive(Debug, Default)]
pub struct Interleaver {
    entries: Vec<PacketEntry>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    /// `last_in_packet_buffer` per stream.
    last_in_packet_buffer: Vec<Option<usize>>,
}

impl Interleaver {
    fn init(&mut self, nb_streams: usize) {
        self.entries.clear();
        self.free.clear();
        self.head = None;
        self.tail = None;
        self.last_in_packet_buffer = vec![None; nb_streams];
    }

    fn alloc(&mut self, pkt: AVPacket) -> usize {
        if let Some(i) = self.free.pop() {
            self.entries[i] = PacketEntry {
                pkt: Some(pkt),
                next: None,
            };
            i
        } else {
            self.entries.push(PacketEntry {
                pkt: Some(pkt),
                next: None,
            });
            self.entries.len() - 1
        }
    }

    fn compare(&self, orders: &[i32], existing: usize, new: usize) -> bool {
        let a = self.entries[existing].pkt.as_ref().unwrap();
        let b = self.entries[new].pkt.as_ref().unwrap();
        a.dts > b.dts
            || (a.dts == b.dts && orders[b.stream_index as usize] < orders[a.stream_index as usize])
    }

    /// `ff_interleave_add_packet` with `mxf_compare_timestamps`.
    fn add(&mut self, pkt: AVPacket, orders: &[i32]) -> Result<(), i32> {
        let st = pkt.stream_index as usize;
        let idx = self.alloc(pkt);
        let mut prev = self.last_in_packet_buffer[st];
        let mut next = match prev {
            Some(p) => self.entries[p].next,
            None => self.head,
        };
        if next.is_some() {
            let tail = self.tail.unwrap();
            if self.compare(orders, tail, idx) {
                while let Some(n) = next {
                    if !self.compare(orders, n, idx) {
                        prev = Some(n);
                        next = self.entries[n].next;
                    } else {
                        break;
                    }
                }
            } else {
                prev = self.tail;
                next = None;
            }
        }
        self.entries[idx].next = next;
        match prev {
            Some(p) => self.entries[p].next = Some(idx),
            None => self.head = Some(idx),
        }
        if next.is_none() {
            self.tail = Some(idx);
        }
        self.last_in_packet_buffer[st] = Some(idx);
        Ok(())
    }

    fn drop_from(&mut self, mut node: Option<usize>) {
        while let Some(n) = node {
            let next = self.entries[n].next;
            self.entries[n] = PacketEntry::default();
            self.free.push(n);
            node = next;
        }
    }

    /// `mxf_interleave_get_packet`: at most one packet per call.
    fn get(&mut self, nb_streams: usize, flush: bool) -> Option<AVPacket> {
        let stream_count = self
            .last_in_packet_buffer
            .iter()
            .filter(|x| x.is_some())
            .count();
        if stream_count == 0 || (nb_streams != stream_count && !flush) {
            return None;
        }
        let mut pktl = self.head;
        if nb_streams != stream_count {
            let mut last: Option<usize> = None;
            let mut sc = stream_count;
            while let Some(n) = pktl {
                if sc == 0 || self.entries[n].pkt.as_ref().unwrap().stream_index == 0 {
                    break;
                }
                let si = self.entries[n].pkt.as_ref().unwrap().stream_index as usize;
                if self.last_in_packet_buffer[si] != Some(n) {
                    self.last_in_packet_buffer[si] = Some(n);
                }
                last = Some(n);
                pktl = self.entries[n].next;
                sc -= 1;
            }
            self.drop_from(pktl);
            match last {
                Some(l) => {
                    self.entries[l].next = None;
                    self.tail = Some(l);
                }
                None => {
                    self.head = None;
                    self.tail = None;
                    return None;
                }
            }
            pktl = self.head;
        }
        let n = pktl?;
        let si = self.entries[n].pkt.as_ref().unwrap().stream_index as usize;
        if self.last_in_packet_buffer[si] == Some(n) {
            self.last_in_packet_buffer[si] = None;
        }
        self.head = self.entries[n].next;
        if self.head.is_none() {
            self.tail = None;
        }
        let pkt = self.entries[n].pkt.take();
        self.entries[n].next = None;
        self.free.push(n);
        pkt
    }
}

/// Writer wrapper: forwards appends to the real `AVIOContext` analogue and
/// captures seek-back writes as [`MxfPatch`]es for
/// [`MxfMuxer::patch_header`] (the port's replacement for `avio_seek` on a
/// write-only sink).
struct MxfIo<'a> {
    io: &'a mut dyn AvioWrite,
    pos: i64,
    patches: Vec<MxfPatch>,
    error: i32,
}

impl<'a> MxfIo<'a> {
    fn new(io: &'a mut dyn AvioWrite, patches: Vec<MxfPatch>) -> Self {
        let pos = io.avio_tell();
        Self {
            io,
            pos,
            patches,
            error: 0,
        }
    }

    fn w8(&mut self, v: u8) {
        self.write(&[v]);
    }

    fn wb16(&mut self, v: u16) {
        self.write(&v.to_be_bytes());
    }

    fn wb24(&mut self, v: u32) {
        self.write(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
    }

    fn wb32(&mut self, v: u32) {
        self.write(&v.to_be_bytes());
    }

    fn wb64(&mut self, v: u64) {
        self.write(&v.to_be_bytes());
    }

    fn wl16(&mut self, v: u16) {
        self.write(&v.to_le_bytes());
    }

    fn wl32(&mut self, v: u32) {
        self.write(&v.to_le_bytes());
    }

    fn write(&mut self, data: &[u8]) {
        self.write_checked(data);
    }

    fn write_checked(&mut self, data: &[u8]) -> usize {
        let end = self.io.avio_tell();
        if self.pos == end {
            match self.io.avio_write(data) {
                Ok(n) => {
                    self.pos += n as i64;
                    n
                }
                Err(e) => {
                    self.error = e;
                    0
                }
            }
        } else {
            // Seek-back write: capture for patch_header.
            self.patches.push(MxfPatch {
                offset: self.pos,
                data: data.to_vec(),
            });
            self.pos += data.len() as i64;
            data.len()
        }
    }

    fn fill(&mut self, b: u8, count: i64) {
        if count <= 0 {
            return;
        }
        let chunk = [b; 1024];
        let mut left = count;
        while left > 0 {
            let n = chunk.len().min(left as usize);
            self.write(&chunk[..n]);
            left -= n as i64;
        }
    }

    fn seek(&mut self, offset: i64, whence: i32) -> i64 {
        let base = match whence {
            0 => 0,                   // SEEK_SET
            1 => self.pos,            // SEEK_CUR
            2 => self.io.avio_tell(), // SEEK_END
            _ => return -1,
        };
        self.pos = base + offset;
        self.pos
    }

    fn tell(&mut self) -> i64 {
        self.pos
    }
}

// ---------------------------------------------------------------------------
// Dictionary / string helpers
// ---------------------------------------------------------------------------

/// `av_dict_get` on the `AVStream.metadata` vec (same matching rules).
fn vec_dict_get<'a>(
    m: &'a [(String, String)],
    key: &str,
    start: usize,
    ignore_suffix: bool,
) -> Option<(usize, &'a str, &'a str)> {
    let kb = key.as_bytes();
    for (i, (k, v)) in m.iter().enumerate().skip(start) {
        let s = k.as_bytes();
        let mut j = 0usize;
        while j < s.len() && j < kb.len() && s[j].to_ascii_uppercase() == kb[j].to_ascii_uppercase()
        {
            j += 1;
        }
        if kb.get(j).is_some_and(|c| *c != 0) {
            continue;
        }
        if s.get(j).is_some_and(|c| *c != 0) && !ignore_suffix {
            continue;
        }
        return Some((i, k, v));
    }
    None
}

fn dict_entry<'a>(d: &'a Option<AVDictionary>, key: &str) -> Option<&'a AVDictionaryEntry> {
    av_dict_get(d.as_ref(), key, None, 0)
}

fn dict_str<'a>(d: &'a Option<AVDictionary>, key: &str) -> Option<&'a str> {
    dict_entry(d, key).and_then(|e| e.value.as_deref())
}

/// Iterator over `comment_*` metadata entries (`AV_DICT_IGNORE_SUFFIX`).
fn comment_entries(d: &Option<AVDictionary>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut prev: Option<&AVDictionaryEntry> = None;
    while let Some(e) = av_dict_get(d.as_ref(), "comment_", prev, AV_DICT_IGNORE_SUFFIX) {
        out.push((e.key.clone(), e.value.clone().unwrap_or_default()));
        prev = Some(e);
    }
    out
}

/// `GET_UTF8`: decode one UTF-8 code point at `*pos`, advancing past it.
/// Invalid sequences return `None` (the C macro jumps to its error label).
fn get_utf8(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut val = u32::from(*buf.get(*pos)?);
    *pos += 1;
    let mut top = (val & 128) >> 1;
    if (val & 0xc0) == 0x80 || val >= 0xFE {
        return None;
    }
    while val & top != 0 {
        let tmp = u32::from(*buf.get(*pos)?).wrapping_sub(128);
        *pos += 1;
        if tmp >> 6 != 0 {
            return None;
        }
        val = val.wrapping_shl(6).wrapping_add(tmp);
        top = top.wrapping_shl(5);
    }
    val &= top.wrapping_shl(1).wrapping_sub(1);
    Some(val)
}

/// `mxf_utf16len`: length in UTF-16 code units of `s` including the NUL.
#[must_use]
pub fn mxf_utf16len(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut size = 0u64;
    while pos < bytes.len() {
        match get_utf8(bytes, &mut pos) {
            Some(ch) => {
                if ch < 0x10000 {
                    size += 1;
                } else {
                    size += 2;
                }
            }
            None => {
                // Upstream logs and keeps scanning from the next byte.
                if pos >= bytes.len() {
                    break;
                }
            }
        }
    }
    size + 1
}

/// `mxf_utf16_local_tag_length`.
#[must_use]
pub fn mxf_utf16_local_tag_length(s: Option<&str>) -> i32 {
    let Some(s) = s else { return 0 };
    let size = mxf_utf16len(s);
    if size >= u64::from(u16::MAX) / 2 {
        return 0;
    }
    (4 + size * 2) as i32
}

/// `PUT_UTF16`: append the UTF-16 code units of one code point.
fn put_utf16(ch: u32, out: &mut Vec<u16>) {
    if ch < 0x10000 {
        out.push(ch as u16);
    } else {
        let tmp = ch - 0x10000;
        out.push(0xD800 | (tmp >> 10) as u16);
        out.push(0xDC00 | (tmp & 0x3FF) as u16);
    }
}

fn utf16_units(s: &str) -> Vec<u16> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < bytes.len() {
        match get_utf8(bytes, &mut pos) {
            Some(ch) => put_utf16(ch, &mut out),
            None => {
                if pos >= bytes.len() {
                    break;
                }
            }
        }
    }
    out
}

/// `put_str16(s, str, be)`: UTF-16 string + terminating NUL.
fn put_str16(w: &mut MxfIo, s: &str, be: bool) {
    for u in utf16_units(s) {
        if be {
            w.wb16(u);
        } else {
            w.wl16(u);
        }
    }
    if be {
        w.wb16(0);
    } else {
        w.wl16(0);
    }
}

// ---------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------

/// `MXFPackage`.
#[derive(Debug, Clone)]
struct MxfPackage {
    name: Option<String>,
    type_: MetaSetType,
    instance: i32,
    /// Index of the referenced package in the package array.
    ref_: Option<usize>,
}

/// Reference to the fake timecode track or a real stream (`AVStream *`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackId {
    Timecode,
    Stream(usize),
}

/// MXF muxer (`ff_mxf_muxer` / `ff_mxf_opatom_muxer` / `ff_mxf_d10_muxer`).
#[derive(Debug)]
pub struct MxfMuxer {
    pub variant: MxfVariant,
    /// User-set muxer options; copied into the live fields at `write_header`.
    pub options: MxfMuxerOptions,
    /// `AVFormatContext.metadata` analogue.
    pub metadata: Option<AVDictionary>,
    /// `AVFormatContext.strict_std_compliance`.
    pub strict_std_compliance: i32,

    pub streams: Vec<MxfStreamContext>,
    local_tags: Vec<(u16, Uid)>,
    unused_tags: Vec<bool>,

    pub footer_partition_offset: i64,
    pub essence_container_count: i32,
    pub time_base: AVRational,
    pub header_written: bool,
    pub index_entries: Vec<MxfIndexEntry>,
    pub edit_units_count: u32,
    /// Timestamp as year(16),month(8),day(8),hour(8),minutes(8),msec/4(8).
    pub timestamp: u64,
    /// Index slice count minus 1 (1 if no audio, 0 otherwise).
    pub slice_count: u8,
    pub last_indexed_edit_unit: i32,
    pub body_partition_offset: Vec<u64>,
    /// Index of the last key frame.
    pub last_key_index: i32,
    pub duration: u64,
    /// Timecode context.
    pub tc: AVTimecode,
    timecode_track_priv: MxfStreamContext,
    /// Rounded time code base (25 or 30).
    pub timecode_base: i32,
    /// Fixed edit unit byte count.
    pub edit_unit_byte_count: i32,
    /// Content package rate in system element (SMPTE 326M).
    pub content_package_rate: i32,
    pub body_offset: u64,
    pub instance_number: u32,
    /// Unique material identifier.
    pub umid: Uid,
    pub channel_count: i32,
    pub signal_standard: i32,
    pub tagged_value_count: u32,
    pub audio_edit_rate: AVRational,
    pub store_user_comments: bool,
    /// Used to generate MXFTrack UUIDs.
    pub track_instance_count: i32,
    /// Use a constant bitrate index.
    pub cbr_index: bool,

    /// Seek-back writes applied by [`MxfMuxer::patch_header`].
    pub patches: Vec<MxfPatch>,
    /// `av_interleaved_write_frame` packet queue for this muxer.
    pub interleaver: Interleaver,

    random_state: u64,
}

impl Default for MxfMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MxfMuxer {
    /// The `mxf` (OP1a) muxer.
    #[must_use]
    pub fn new() -> Self {
        Self::with_variant(MxfVariant::Mxf)
    }

    /// The `mxf_opatom` muxer.
    #[must_use]
    pub fn new_opatom() -> Self {
        Self::with_variant(MxfVariant::OpAtom)
    }

    /// The `mxf_d10` muxer.
    #[must_use]
    pub fn new_d10() -> Self {
        Self::with_variant(MxfVariant::D10)
    }

    fn with_variant(variant: MxfVariant) -> Self {
        let mut options = MxfMuxerOptions::default();
        if variant == MxfVariant::D10 {
            options.store_user_comments = false;
            options.d10_channel_count = -1;
        }
        let local_tags = mxf_local_tag_batch();
        let unused_tags = vec![false; local_tags.len()];
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15)
            | 1;
        Self {
            variant,
            options,
            metadata: None,
            strict_std_compliance: FF_COMPLIANCE_NORMAL,
            streams: Vec::new(),
            local_tags,
            unused_tags,
            footer_partition_offset: 0,
            essence_container_count: 0,
            time_base: AVRational::new(0, 1),
            header_written: false,
            index_entries: Vec::new(),
            edit_units_count: 0,
            timestamp: 0,
            slice_count: 0,
            last_indexed_edit_unit: 0,
            body_partition_offset: Vec::new(),
            last_key_index: 0,
            duration: u64::MAX, // (uint64_t)-1 until the trailer
            tc: AVTimecode::default(),
            timecode_track_priv: MxfStreamContext::default(),
            timecode_base: 0,
            edit_unit_byte_count: 0,
            content_package_rate: 0,
            body_offset: 0,
            instance_number: 0,
            umid: [0; 16],
            channel_count: 0,
            signal_standard: -1,
            tagged_value_count: 0,
            audio_edit_rate: AVRational::new(25, 1),
            store_user_comments: true,
            track_instance_count: 0,
            cbr_index: false,
            patches: Vec::new(),
            interleaver: Interleaver::default(),
            random_state: seed ^ (u64::from(seed as u32) << 32),
        }
    }

    /// The muxer name (`mxf`, `mxf_opatom` or `mxf_d10`).
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self.variant {
            MxfVariant::Mxf => "mxf",
            MxfVariant::OpAtom => "mxf_opatom",
            MxfVariant::D10 => "mxf_d10",
        }
    }

    fn is_opatom(&self) -> bool {
        self.variant == MxfVariant::OpAtom
    }

    fn is_d10(&self) -> bool {
        self.variant == MxfVariant::D10
    }

    fn is_bitexact(&self, ctx: &AVFormatContext) -> bool {
        ctx.flags & flags::BITEXACT != 0
    }

    // -- basic writers ---------------------------------------------------

    fn write_uuid(w: &mut MxfIo, type_: MetaSetType, value: i32) {
        w.write(&UUID_BASE);
        w.wb16(type_ as i32 as u16);
        w.wb32(value as u32);
    }

    fn write_umid(&self, w: &mut MxfIo, type_: i32) {
        w.write(&UMID_UL);
        w.wb24(self.instance_number);
        w.write(&self.umid[..15]);
        w.w8(type_ as u8);
    }

    fn write_refs_count(w: &mut MxfIo, ref_count: i32) {
        w.wb32(ref_count as u32);
        w.wb32(16);
    }

    /// `klv_ber_length`.
    #[must_use]
    pub fn klv_ber_length(len: u64) -> i32 {
        if len < 128 {
            1
        } else {
            (av_log2_u64(len) >> 3) as i32 + 2
        }
    }

    /// `klv_encode_ber_length`.
    fn klv_encode_ber_length(w: &mut MxfIo, len: u64) -> i32 {
        let mut size = Self::klv_ber_length(len);
        if size == 1 {
            w.w8(len as u8);
            return 1;
        }
        size -= 1;
        w.w8((0x80 + size) as u8);
        while size > 0 {
            size -= 1;
            w.w8((len >> (8 * size) & 0xff) as u8);
        }
        0
    }

    fn klv_encode_ber4_length(w: &mut MxfIo, len: i32) {
        w.w8(0x80 + 3);
        w.wb24(len as u32);
    }

    fn klv_encode_ber9_length(w: &mut MxfIo, len: u64) {
        w.w8(0x80 + 8);
        w.wb64(len);
    }

    fn get_essence_container_ul_index(id: i32) -> i32 {
        for &(codec_id, index) in MXF_ESSENCE_MAPPINGS {
            if codec_id == id {
                return index as i32;
            }
        }
        -1
    }

    fn lookup_local_tag(&self, tag: u16) -> Option<usize> {
        self.local_tags.iter().position(|&(t, _)| t == tag)
    }

    fn mark_tag_unused(&mut self, tag: u16) {
        let i = self
            .lookup_local_tag(tag)
            .expect("tag in mxf_local_tag_batch");
        self.unused_tags[i] = true;
    }

    fn write_metadata_key(w: &mut MxfIo, value: u32) {
        w.write(&HEADER_METADATA_KEY);
        w.wb24(value);
    }

    fn get_codec_ul_by_id(uls: &[crate::mxf::MxfCodecUl], id: i32) -> Uid {
        for ul in uls {
            if ul.uid[0] == 0 {
                return ul.uid;
            }
            if id == ul.id {
                return ul.uid;
            }
        }
        [0; 16]
    }

    // -- primer / local tags ---------------------------------------------

    fn write_primer_pack(&mut self, ctx: &AVFormatContext, w: &mut MxfIo) {
        let mut local_tag_number = self.local_tags.len() as i32;
        let mut will_have_avc_tags = false;
        let mut will_have_mastering_tags = false;
        let mut will_have_ffv1_tags = false;
        let mut will_have_jpeg2000_tags = false;
        let mut will_have_sub_descriptor = false;
        let mut will_have_rgba_descriptor = false;

        for (i, st) in ctx.streams.iter().enumerate() {
            let sc = &self.streams[i];
            if st.codecpar.codec_id == AV_CODEC_ID_H264 && sc.sub_descriptor != SubDescriptor::None
            {
                will_have_avc_tags = true;
            }
            // Mastering display metadata has no codecpar slot (documented).
            let _ = will_have_mastering_tags;
            if st.codecpar.codec_id == AV_CODEC_ID_FFV1 {
                will_have_ffv1_tags = true;
            }
            if st.codecpar.codec_id == AV_CODEC_ID_JPEG2000 {
                will_have_jpeg2000_tags = true;
            }
            if sc.sub_descriptor != SubDescriptor::None {
                will_have_sub_descriptor = true;
            }
            if sc.picture_descriptor_key == PictureDescriptorKey::Rgba {
                will_have_rgba_descriptor = true;
            }
        }
        will_have_mastering_tags = false;

        if !self.store_user_comments {
            self.mark_tag_unused(0x4406);
            self.mark_tag_unused(0x5001);
            self.mark_tag_unused(0x5003);
        }
        if !will_have_sub_descriptor {
            self.mark_tag_unused(0x8100);
        }
        if !will_have_rgba_descriptor {
            self.mark_tag_unused(0x3401);
            self.mark_tag_unused(0x3406);
            self.mark_tag_unused(0x3407);
        }
        if !will_have_avc_tags {
            self.mark_tag_unused(0x8200);
            self.mark_tag_unused(0x8201);
            self.mark_tag_unused(0x8202);
        }
        if !will_have_mastering_tags {
            self.mark_tag_unused(0x8301);
            self.mark_tag_unused(0x8302);
            self.mark_tag_unused(0x8303);
            self.mark_tag_unused(0x8304);
        }
        if !will_have_ffv1_tags {
            self.mark_tag_unused(0xDFD9);
            self.mark_tag_unused(0xDFDA);
            self.mark_tag_unused(0xDFDB);
        }
        if !will_have_jpeg2000_tags {
            for tag in 0x8401..=0x840C {
                self.mark_tag_unused(tag);
            }
        }

        for &unused in &self.unused_tags {
            if unused {
                local_tag_number -= 1;
            }
        }

        w.write(&PRIMER_PACK_KEY);
        Self::klv_encode_ber_length(w, u64::from(local_tag_number as u32) * 18 + 8);
        w.wb32(local_tag_number as u32);
        w.wb32(18);

        for (i, &(tag, ref uid)) in self.local_tags.iter().enumerate() {
            if !self.unused_tags[i] {
                w.wb16(tag);
                w.write(uid);
            }
        }
    }

    fn write_local_tag(&self, w: &mut MxfIo, size: u16, tag: u16) {
        let i = self.lookup_local_tag(tag).expect("local tag declared");
        debug_assert!(!self.unused_tags[i], "local tag {tag:#x} declared unused");
        w.wb16(tag);
        w.wb16(size);
    }

    fn write_local_tag_utf16(&self, w: &mut MxfIo, tag: u16, value: &str) {
        let size = mxf_utf16len(value);
        if size >= u64::from(u16::MAX) / 2 {
            return;
        }
        self.write_local_tag(w, (size * 2) as u16, tag);
        put_str16(w, value, true);
    }

    // -- header metadata sets --------------------------------------------

    fn write_essence_container_refs(&self, w: &mut MxfIo) {
        let count = descriptor_count(self.essence_container_count);
        Self::write_refs_count(w, count);
        for sc in &self.streams {
            // Check first track of essence container type and only write once.
            if sc.track_essence_element_key[15] != 0 {
                continue;
            }
            w.write(&sc.container_ul);
            if self.essence_container_count == 1 {
                break;
            }
        }
        if self.essence_container_count > 1 {
            w.write(&MULTIPLE_DESC_UL);
        }
    }

    fn write_preface(&mut self, w: &mut MxfIo) {
        Self::write_metadata_key(w, 0x012f00);
        Self::klv_encode_ber_length(
            w,
            (138 + 16 * descriptor_count(self.essence_container_count)) as u64,
        );

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::Preface, 0);
        self.write_local_tag(w, 8, 0x3B02);
        w.wb64(self.timestamp);
        self.write_local_tag(w, 2, 0x3B05);
        w.wb16(259); // v1.3
        self.write_local_tag(w, 4, 0x3B07);
        w.wb32(1);
        self.write_local_tag(w, 24, 0x3B06);
        Self::write_refs_count(w, 1);
        Self::write_uuid(w, MetaSetType::Identification, 0);
        self.write_local_tag(w, 16, 0x3B03);
        Self::write_uuid(w, MetaSetType::ContentStorage, 0);
        self.write_local_tag(w, 16, 0x3B09);
        if self.is_opatom() {
            w.write(&OPATOM_UL);
        } else {
            w.write(&OP1A_UL);
        }
        self.write_local_tag(
            w,
            (8 + 16 * descriptor_count(self.essence_container_count)) as u16,
            0x3B0A,
        );
        self.write_essence_container_refs(w);
        self.write_local_tag(w, 8, 0x3B0B);
        w.wb64(0);
    }

    fn store_version(&self, ctx: &AVFormatContext, w: &mut MxfIo) {
        if self.is_bitexact(ctx) {
            w.wb16(0);
            w.wb16(0);
            w.wb16(0);
        } else {
            w.wb16(LIBAVFORMAT_VERSION_MAJOR);
            w.wb16(LIBAVFORMAT_VERSION_MINOR);
            w.wb16(LIBAVFORMAT_VERSION_MICRO);
        }
        w.wb16(0); // patch
        w.wb16(0); // release
    }

    fn write_identification(&self, ctx: &AVFormatContext, w: &mut MxfIo) {
        let company = dict_str(&self.metadata, "company_name").unwrap_or("FFmpeg");
        let product = dict_str(&self.metadata, "product_name").unwrap_or(if self.is_opatom() {
            "OPAtom Muxer"
        } else {
            "OP1a Muxer"
        });
        let platform = if self.is_bitexact(ctx) {
            "Lavf"
        } else {
            "Lavf (mingw32)"
        };
        let version =
            dict_str(&self.metadata, "product_version").unwrap_or(if self.is_bitexact(ctx) {
                "0.0.0"
            } else {
                LIBAVFORMAT_VERSION_STRING
            });

        Self::write_metadata_key(w, 0x013000);
        let length = 100
            + mxf_utf16_local_tag_length(Some(company))
            + mxf_utf16_local_tag_length(Some(product))
            + mxf_utf16_local_tag_length(Some(platform))
            + mxf_utf16_local_tag_length(Some(version));
        Self::klv_encode_ber_length(w, length as u64);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::Identification, 0);
        self.write_local_tag(w, 16, 0x3C09);
        Self::write_uuid(w, MetaSetType::Identification, 1);
        self.write_local_tag_utf16(w, 0x3C01, company);
        self.write_local_tag_utf16(w, 0x3C02, product);
        self.write_local_tag(w, 10, 0x3C03);
        self.store_version(ctx, w);
        self.write_local_tag_utf16(w, 0x3C04, version);
        self.write_local_tag_utf16(w, 0x3C08, platform);
        self.write_local_tag(w, 16, 0x3C05);
        w.write(&PRODUCT_UID);
        self.write_local_tag(w, 8, 0x3C06);
        w.wb64(self.timestamp);
        self.write_local_tag(w, 10, 0x3C07);
        self.store_version(ctx, w);
    }

    fn write_content_storage(&self, w: &mut MxfIo, packages: &[MxfPackage]) {
        Self::write_metadata_key(w, 0x011800);
        Self::klv_encode_ber_length(w, (60 + 16 * packages.len()) as u64);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::ContentStorage, 0);

        self.write_local_tag(w, (16 * packages.len() + 8) as u16, 0x1901);
        Self::write_refs_count(w, packages.len() as i32);
        for p in packages {
            Self::write_uuid(w, p.type_, p.instance);
        }

        self.write_local_tag(w, 24, 0x1902);
        Self::write_refs_count(w, 1);
        Self::write_uuid(w, MetaSetType::EssenceContainerData, 0);
    }

    fn write_track(
        &self,
        _ctx: &AVFormatContext,
        w: &mut MxfIo,
        track: TrackId,
        package: &MxfPackage,
    ) {
        let sc = match track {
            TrackId::Timecode => &self.timecode_track_priv,
            TrackId::Stream(i) => &self.streams[i],
        };
        let st_index = match track {
            TrackId::Timecode => -1,
            TrackId::Stream(i) => i as i32,
        };

        Self::write_metadata_key(w, 0x013b00);
        Self::klv_encode_ber_length(w, 80);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::Track, self.track_instance_count);

        self.write_local_tag(w, 4, 0x4801);
        w.wb32((st_index + 2) as u32);

        self.write_local_tag(w, 4, 0x4804);
        if package.type_ == MetaSetType::MaterialPackage {
            w.wb32(0);
        } else {
            w.write(&sc.track_essence_element_key[12..16]);
        }

        self.write_local_tag(w, 8, 0x4B01);
        if track == TrackId::Timecode && self.is_opatom() {
            w.wb32(self.tc.rate.num as u32);
            w.wb32(self.tc.rate.den as u32);
        } else {
            w.wb32(self.time_base.den as u32);
            w.wb32(self.time_base.num as u32);
        }

        self.write_local_tag(w, 8, 0x4B02);
        w.wb64(0);

        self.write_local_tag(w, 16, 0x4803);
        Self::write_uuid(w, MetaSetType::Sequence, self.track_instance_count);
    }

    fn write_common_fields(&mut self, w: &mut MxfIo, track: TrackId, st: &AVStream) {
        self.write_local_tag(w, 16, 0x0201);
        if track == TrackId::Timecode {
            w.write(&SMPTE_12M_TIMECODE_TRACK_DATA_UL);
        } else {
            let media_type = if st.codecpar.codec_id == AV_CODEC_ID_EIA_608 {
                AVMEDIA_TYPE_DATA
            } else {
                st.codecpar.codec_type
            };
            let ul = Self::get_codec_ul_by_id(DATA_DEFINITION_ULS, media_type);
            w.write(&ul);
        }

        self.write_local_tag(w, 8, 0x0202);
        match track {
            TrackId::Stream(i)
                if self.is_opatom() && st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO =>
            {
                let _ = i;
                w.wb64(self.body_offset / self.edit_unit_byte_count.max(1) as u64);
            }
            _ => w.wb64(self.duration),
        }
    }

    fn write_sequence(&mut self, w: &mut MxfIo, track: TrackId, st: &AVStream) {
        Self::write_metadata_key(w, 0x010f00);
        Self::klv_encode_ber_length(w, 80);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::Sequence, self.track_instance_count);

        self.write_common_fields(w, track, st);

        self.write_local_tag(w, 24, 0x1001);
        Self::write_refs_count(w, 1);
        let component = if track == TrackId::Timecode {
            MetaSetType::TimecodeComponent
        } else {
            MetaSetType::SourceClip
        };
        Self::write_uuid(w, component, self.track_instance_count);
    }

    fn write_timecode_component(&mut self, w: &mut MxfIo, st: &AVStream) {
        Self::write_metadata_key(w, 0x011400);
        Self::klv_encode_ber_length(w, 75);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::TimecodeComponent, self.track_instance_count);

        self.write_common_fields(w, TrackId::Timecode, st);

        self.write_local_tag(w, 8, 0x1501);
        w.wb64(self.tc.start as u32 as u64);
        self.write_local_tag(w, 2, 0x1502);
        w.wb16(self.timecode_base as u16);
        self.write_local_tag(w, 1, 0x1503);
        w.w8(u8::from(self.tc.flags & AV_TIMECODE_FLAG_DROPFRAME != 0));
    }

    fn write_structural_component(
        &mut self,
        w: &mut MxfIo,
        track: TrackId,
        st: &AVStream,
        package: &MxfPackage,
        packages: &[MxfPackage],
    ) {
        Self::write_metadata_key(w, 0x011100);
        Self::klv_encode_ber_length(w, 108);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::SourceClip, self.track_instance_count);

        self.write_common_fields(w, track, st);

        self.write_local_tag(w, 8, 0x1201);
        w.wb64(0);

        self.write_local_tag(w, 32, 0x1101);
        match package.ref_ {
            None => w.fill(0, 32),
            Some(r) => {
                let instance = packages[r].instance;
                self.write_umid(w, instance);
            }
        }

        self.write_local_tag(w, 4, 0x1102);
        if package.type_ == MetaSetType::SourcePackage && package.ref_.is_none() {
            w.wb32(0);
        } else {
            let idx = match track {
                TrackId::Timecode => -1,
                TrackId::Stream(i) => i as i32,
            };
            w.wb32((idx + 2) as u32);
        }
    }

    fn write_tape_descriptor(&self, w: &mut MxfIo) {
        Self::write_metadata_key(w, 0x012e00);
        Self::klv_encode_ber_length(w, 20);
        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::TapeDescriptor, 0);
    }

    fn write_multi_descriptor(&self, ctx: &AVFormatContext, w: &mut MxfIo) {
        Self::write_metadata_key(w, 0x014400);
        Self::klv_encode_ber_length(w, (64 + 16 * ctx.streams.len()) as u64);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::MultipleDescriptor, 0);

        self.write_local_tag(w, 8, 0x3001);
        w.wb32(self.time_base.den as u32);
        w.wb32(self.time_base.num as u32);

        self.write_local_tag(w, 16, 0x3004);
        if self.essence_container_count > 1 {
            w.write(&MULTIPLE_DESC_UL);
        } else {
            w.write(&self.streams[0].container_ul);
        }

        self.write_local_tag(w, (ctx.streams.len() * 16 + 8) as u16, 0x3F01);
        Self::write_refs_count(w, ctx.streams.len() as i32);
        for i in 0..ctx.streams.len() {
            Self::write_uuid(w, MetaSetType::SubDescriptor, i as i32);
        }
    }

    fn write_generic_desc(
        &self,
        _ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
        key: Uid,
    ) -> i64 {
        let sc = &self.streams[st.index as usize];
        w.write(&key);
        Self::klv_encode_ber4_length(w, 0);
        let pos = w.tell();

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::SubDescriptor, st.index);

        self.write_local_tag(w, 4, 0x3006);
        w.wb32((st.index + 2) as u32);

        self.write_local_tag(w, 8, 0x3001);
        if self.is_d10() {
            w.wb32(self.time_base.den as u32);
            w.wb32(self.time_base.num as u32);
        } else if st.codecpar.codec_id == AV_CODEC_ID_PCM_S16LE
            || st.codecpar.codec_id == AV_CODEC_ID_PCM_S24LE
        {
            w.wb32(st.codecpar.sample_rate as u32);
            w.wb32(1);
        } else {
            w.wb32(self.time_base.den as u32);
            w.wb32(self.time_base.num as u32);
        }

        self.write_local_tag(w, 16, 0x3004);
        w.write(&sc.container_ul);
        pos
    }

    fn write_generic_picture_desc(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
    ) -> i64 {
        let si = st.index as usize;
        let interlaced = self.streams[si].interlaced;
        let aspect_ratio = self.streams[si].aspect_ratio;
        let signal_standard = self.streams[si].signal_standard;
        let field_dominance = self.streams[si].field_dominance;
        let picture_descriptor_key = self.streams[si].picture_descriptor_key;
        let sub_descriptor = self.streams[si].sub_descriptor;
        let codec_ul = self.streams[si].codec_ul;
        let cid = self.streams[si].cid;

        let pix_desc = pix_desc_or_default(st.codecpar.format);
        let mut stored_width = st.codecpar.width;
        let mut stored_height = st.codecpar.height;
        let display_width;
        let display_height;
        let f1;
        let f2;

        let pos = self.write_generic_desc(
            ctx,
            w,
            st,
            *picture_descriptor_key_uid(picture_descriptor_key),
        );
        let component_depth = pix_desc.comp[0].depth;

        if st.codecpar.codec_id == AV_CODEC_ID_DVVIDEO {
            if st.codecpar.height == 1080 {
                stored_width = 1920;
            } else if st.codecpar.height == 720 {
                stored_width = 1280;
            }
        }
        display_width = stored_width;

        match st.codecpar.codec_id {
            AV_CODEC_ID_DNXHD if cid < 1270 => {}
            AV_CODEC_ID_DNXHD | AV_CODEC_ID_MPEG2VIDEO | AV_CODEC_ID_H264 => {
                // Based on 16x16 macroblocks.
                stored_width = (stored_width + 15) / 16 * 16;
                stored_height = (stored_height + 15) / 16 * 16;
            }
            _ => {}
        }

        // Stored width
        self.write_local_tag(w, 4, 0x3203);
        w.wb32(stored_width as u32);
        // Stored height
        self.write_local_tag(w, 4, 0x3202);
        w.wb32((stored_height >> interlaced) as u32);

        if self.is_d10() {
            self.write_local_tag(w, 4, 0x3216);
            w.wb32(0);
            self.write_local_tag(w, 4, 0x3213);
            w.wb32(0);
            self.write_local_tag(w, 4, 0x3214);
            w.wb32(0);
        }

        // Sampled width
        self.write_local_tag(w, 4, 0x3205);
        w.wb32(display_width as u32);
        // Sampled height
        self.write_local_tag(w, 4, 0x3204);
        w.wb32((st.codecpar.height >> interlaced) as u32);
        // Sampled X offset
        self.write_local_tag(w, 4, 0x3206);
        w.wb32(0);
        // Sampled Y offset
        self.write_local_tag(w, 4, 0x3207);
        w.wb32(0);
        // Display width
        self.write_local_tag(w, 4, 0x3209);
        w.wb32(display_width as u32);

        if st.codecpar.height == 608 {
            // PAL + VBI
            display_height = 576;
        } else if st.codecpar.height == 512 {
            // NTSC + VBI
            display_height = 486;
        } else {
            display_height = st.codecpar.height;
        }

        // Display height
        self.write_local_tag(w, 4, 0x3208);
        w.wb32((display_height >> interlaced) as u32);
        // Display X offset
        self.write_local_tag(w, 4, 0x320A);
        w.wb32(0);
        // Display Y offset
        self.write_local_tag(w, 4, 0x320B);
        w.wb32(((st.codecpar.height - display_height) >> interlaced) as u32);

        if interlaced != 0 {
            // Display F2 offset
            self.write_local_tag(w, 4, 0x3217);
            w.wb32((-((st.codecpar.height - display_height) & 1)) as u32);
        }

        if picture_descriptor_key == PictureDescriptorKey::Rgba {
            let rgb_layout: Uid = [
                b'R',
                component_depth as u8,
                b'G',
                component_depth as u8,
                b'B',
                component_depth as u8,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ];
            // Pixel layout
            self.write_local_tag(w, 16, 0x3401);
            w.write(&rgb_layout);
            // Component max ref
            self.write_local_tag(w, 4, 0x3406);
            w.wb32(((1i32 << component_depth) - 1) as u32);
            // Component min ref
            self.write_local_tag(w, 4, 0x3407);
            w.wb32(0);
        } else {
            let h_chroma_sub_sample = 1 << pix_desc.log2_chroma_w;
            let v_chroma_sub_sample = 1 << pix_desc.log2_chroma_h;
            let color_siting;

            // Component depth
            self.write_local_tag(w, 4, 0x3301);
            w.wb32(component_depth as u32);
            // Horizontal subsampling
            self.write_local_tag(w, 4, 0x3302);
            w.wb32(h_chroma_sub_sample as u32);
            // Vertical subsampling
            self.write_local_tag(w, 4, 0x3308);
            w.wb32(v_chroma_sub_sample as u32);

            match choose_chroma_location(st, &pix_desc) {
                color::CHROMA_LOC_TOPLEFT => color_siting = 0,
                color::CHROMA_LOC_LEFT => color_siting = 6,
                color::CHROMA_LOC_TOP => color_siting = 1,
                color::CHROMA_LOC_CENTER => color_siting = 3,
                _ => color_siting = 0xff,
            }
            let color_siting = if self.is_d10() { 0 } else { color_siting };

            // Color siting
            self.write_local_tag(w, 1, 0x3303);
            w.w8(color_siting as u8);
            // Padding bits
            self.write_local_tag(w, 2, 0x3307);
            w.wb16(0);

            if st.codecpar.color_range != 0 {
                let mut black = 0i32;
                let mut white = (1i32 << component_depth) - 1;
                let mut color = 1i32 << component_depth;
                if st.codecpar.color_range == 1 {
                    // AVCOL_RANGE_MPEG
                    black = 1 << (component_depth - 4);
                    white = 235 << (component_depth - 8);
                    color = (14 << (component_depth - 4)) + 1;
                }
                self.write_local_tag(w, 4, 0x3304);
                w.wb32(black as u32);
                self.write_local_tag(w, 4, 0x3305);
                w.wb32(white as u32);
                self.write_local_tag(w, 4, 0x3306);
                w.wb32(color as u32);
            }
        }

        if signal_standard != 0 {
            self.write_local_tag(w, 1, 0x3215);
            w.w8(signal_standard as u8);
        }

        // Frame layout
        self.write_local_tag(w, 1, 0x320C);
        w.w8(interlaced as u8);

        // Video line map
        match st.codecpar.height {
            576 => {
                f1 = 23;
                f2 = if st.codecpar.codec_id == AV_CODEC_ID_DVVIDEO {
                    335
                } else {
                    336
                };
            }
            608 => {
                f1 = 7;
                f2 = 320;
            }
            480 => {
                f1 = 20;
                f2 = if st.codecpar.codec_id == AV_CODEC_ID_DVVIDEO {
                    285
                } else {
                    283
                };
            }
            512 => {
                f1 = 7;
                f2 = 270;
            }
            720 => {
                f1 = 26;
                f2 = 0;
            }
            1080 => {
                f1 = 21;
                f2 = 584;
            }
            _ => {
                f1 = 0;
                f2 = 0;
            }
        }
        let (f1, f2) = if interlaced == 0 && f2 != 0 {
            (f1 * 2, 0)
        } else {
            (f1, f2)
        };

        self.write_local_tag(w, 16, 0x320D);
        w.wb32(2);
        w.wb32(4);
        w.wb32(f1 as u32);
        w.wb32(f2 as u32);

        self.write_local_tag(w, 8, 0x320E);
        w.wb32(aspect_ratio.num as u32);
        w.wb32(aspect_ratio.den as u32);

        let color_primaries_ul =
            Self::get_codec_ul_by_id(COLOR_PRIMARIES_ULS, st.codecpar.color_primaries);
        if color_primaries_ul[0] != 0 {
            self.write_local_tag(w, 16, 0x3219);
            w.write(&color_primaries_ul);
        }
        let color_trc_ul = Self::get_codec_ul_by_id(COLOR_TRC_ULS, st.codecpar.color_trc);
        if color_trc_ul[0] != 0 {
            self.write_local_tag(w, 16, 0x3210);
            w.write(&color_trc_ul);
        }
        let color_space_ul = Self::get_codec_ul_by_id(COLOR_SPACE_ULS, st.codecpar.color_space);
        if color_space_ul[0] != 0 {
            self.write_local_tag(w, 16, 0x321A);
            w.write(&color_space_ul);
        }

        self.write_local_tag(w, 16, 0x3201);
        w.write(&codec_ul);

        // Mastering display metadata has no side-data slot (documented).

        if interlaced != 0 && field_dominance != 0 {
            self.write_local_tag(w, 1, 0x3212);
            w.w8(field_dominance as u8);
        }

        if sub_descriptor != SubDescriptor::None {
            self.write_local_tag(w, 24, 0x8100);
            Self::write_refs_count(w, 1);
            let type_ = match sub_descriptor {
                SubDescriptor::Avc => MetaSetType::AVCSubDescriptor,
                SubDescriptor::Jpeg2000 => MetaSetType::JPEG2000SubDescriptor,
                SubDescriptor::Ffv1 => MetaSetType::FFV1SubDescriptor,
                SubDescriptor::None => unreachable!(),
            };
            Self::write_uuid(w, type_, 0);
        }

        if picture_descriptor_key == PictureDescriptorKey::MpegVideo {
            self.write_mpegvideo_local_tags(w, st);
        }

        pos
    }

    fn update_klv_size(w: &mut MxfIo, pos: i64) {
        let cur_pos = w.tell();
        let size = cur_pos - pos;
        w.seek(pos - 4, 0);
        Self::klv_encode_ber4_length(w, size as i32);
        w.seek(cur_pos, 0);
    }

    fn write_avc_subdesc(&self, w: &mut MxfIo, st: &AVStream) {
        w.write(&MXF_AVC_SUBDESCRIPTOR_KEY);
        Self::klv_encode_ber4_length(w, 0);
        let pos = w.tell();

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::AVCSubDescriptor, 0);

        self.write_local_tag(w, 1, 0x8200);
        w.w8(0xFF); // AVC decoding delay, unknown

        self.write_local_tag(w, 1, 0x8201);
        w.w8(st.codecpar.profile as u8); // AVC profile

        self.write_local_tag(w, 1, 0x8202);
        w.w8(st.codecpar.level as u8); // AVC level

        Self::update_klv_size(w, pos);
    }

    fn write_jpeg2000_subdesc(&mut self, w: &mut MxfIo, st: &AVStream) {
        let si = st.index as usize;
        let j2k_info = self.streams[si].j2k_info;
        let pix_desc = pix_desc_or_default(st.codecpar.format);

        w.write(&MXF_JPEG2000_SUBDESCRIPTOR_KEY);
        Self::klv_encode_ber4_length(w, 0);
        let pos = w.tell();

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::JPEG2000SubDescriptor, 0);

        self.write_local_tag(w, 2, 0x8401);
        w.wb16(j2k_info.j2k_rsiz);
        self.write_local_tag(w, 4, 0x8402);
        w.wb32(st.codecpar.width as u32);
        self.write_local_tag(w, 4, 0x8403);
        w.wb32(st.codecpar.height as u32);
        self.write_local_tag(w, 4, 0x8404);
        w.wb32(j2k_info.j2k_x0siz);
        self.write_local_tag(w, 4, 0x8405);
        w.wb32(j2k_info.j2k_y0siz);
        self.write_local_tag(w, 4, 0x8406);
        w.wb32(j2k_info.j2k_xtsiz);
        self.write_local_tag(w, 4, 0x8407);
        w.wb32(j2k_info.j2k_ytsiz);
        self.write_local_tag(w, 4, 0x8408);
        w.wb32(j2k_info.j2k_xt0siz);
        self.write_local_tag(w, 4, 0x8409);
        w.wb32(j2k_info.j2k_yt0siz);
        self.write_local_tag(w, 2, 0x840A);
        w.wb16(pix_desc.nb_components as u16);
        self.write_local_tag(w, (8 + 3 * pix_desc.nb_components) as u16, 0x840B);
        w.wb32(pix_desc.nb_components as u32);
        w.wb32(3);
        w.write(&j2k_info.j2k_comp_desc[..3 * pix_desc.nb_components as usize]);

        Self::update_klv_size(w, pos);
    }

    fn write_cdci_desc(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
    ) -> Result<(), i32> {
        let sub_descriptor = self.streams[st.index as usize].sub_descriptor;
        let pos = self.write_generic_picture_desc(ctx, w, st);
        Self::update_klv_size(w, pos);
        match sub_descriptor {
            SubDescriptor::Avc => self.write_avc_subdesc(w, st),
            SubDescriptor::Jpeg2000 => self.write_jpeg2000_subdesc(w, st),
            SubDescriptor::Ffv1 => self.write_ffv1_subdesc(w, st),
            SubDescriptor::None => {}
        }
        Ok(())
    }

    fn write_ffv1_subdesc(&mut self, w: &mut MxfIo, st: &AVStream) {
        let si = st.index as usize;
        let version = self.streams[si].version;
        let micro_version = self.streams[si].micro_version;

        w.write(&MXF_FFV1_SUBDESCRIPTOR_KEY);
        Self::klv_encode_ber4_length(w, 0);
        let pos = w.tell();

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::FFV1SubDescriptor, 0);

        if !st.codecpar.extradata.is_empty() {
            self.write_local_tag(w, st.codecpar.extradata.len() as u16, 0xDFDB);
            w.write(&st.codecpar.extradata.clone());
        }

        self.write_local_tag(w, 2, 0xDFDA);
        w.wb16(version as u16);

        if !st.codecpar.extradata.is_empty() {
            self.write_local_tag(w, 2, 0xDFD9);
            w.wb16(micro_version as u16);
        }

        Self::update_klv_size(w, pos);
    }

    fn write_s436m_anc_desc(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
    ) -> Result<(), i32> {
        let pos = self.write_generic_desc(ctx, w, st, MXF_S436M_ANC_DESCRIPTOR_KEY);
        Self::update_klv_size(w, pos);
        Ok(())
    }

    fn write_mpegvideo_local_tags(&mut self, w: &mut MxfIo, st: &AVStream) {
        let si = st.index as usize;
        let video_bit_rate = self.streams[si].video_bit_rate;
        let low_delay = self.streams[si].low_delay;
        let seq_closed_gop = self.streams[si].seq_closed_gop;
        let max_gop = self.streams[si].max_gop;
        let b_picture_count = self.streams[si].b_picture_count;
        let mut profile_and_level = (st.codecpar.profile << 4) | st.codecpar.level;

        // Bit rate
        self.write_local_tag(w, 4, 0x8000);
        w.wb32(video_bit_rate as u32);
        // Profile and level
        self.write_local_tag(w, 1, 0x8007);
        if st.codecpar.profile == 0 {
            profile_and_level |= 0x80; // escape bit
        }
        w.w8(profile_and_level as u8);
        // Low delay
        self.write_local_tag(w, 1, 0x8003);
        w.w8(low_delay as u8);
        // Closed GOP
        self.write_local_tag(w, 1, 0x8004);
        w.w8(seq_closed_gop as u8);
        // Max GOP
        self.write_local_tag(w, 2, 0x8006);
        w.wb16(max_gop as u16);
        // B picture count
        self.write_local_tag(w, 2, 0x8008);
        w.wb16(b_picture_count as u16);
    }

    fn write_generic_sound_common(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
        key: Uid,
    ) -> i64 {
        let pos = self.write_generic_desc(ctx, w, st, key);

        if self.is_opatom() {
            self.write_local_tag(w, 8, 0x3002);
            w.wb64(self.body_offset / self.edit_unit_byte_count.max(1) as u64);
        }

        // Audio locked
        self.write_local_tag(w, 1, 0x3D02);
        w.w8(1);
        // Audio sampling rate
        self.write_local_tag(w, 8, 0x3D03);
        w.wb32(st.codecpar.sample_rate as u32);
        w.wb32(1);

        if self.is_d10() {
            self.write_local_tag(w, 1, 0x3D04);
            w.w8(0);
        }

        self.write_local_tag(w, 4, 0x3D07);
        if self.channel_count == -1 {
            w.wb32(st.codecpar.ch_layout.nb_channels as u32);
        } else if self.is_d10() {
            w.wb32(self.channel_count as u32);
        } else {
            w.wb32(st.codecpar.ch_layout.nb_channels as u32);
        }

        self.write_local_tag(w, 4, 0x3D01);
        w.wb32(av_get_bits_per_sample(st.codecpar.codec_id) as u32);

        pos
    }

    fn write_wav_common(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
        key: Uid,
    ) -> i64 {
        let pos = self.write_generic_sound_common(ctx, w, st, key);

        self.write_local_tag(w, 2, 0x3D0A);
        w.wb16(st.codecpar.block_align as u16);
        // Average bytes per second
        self.write_local_tag(w, 4, 0x3D09);
        w.wb32(
            st.codecpar
                .block_align
                .wrapping_mul(st.codecpar.sample_rate) as u32,
        );

        pos
    }

    fn write_wav_desc(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
    ) -> Result<(), i32> {
        let pos = self.write_wav_common(ctx, w, st, MXF_WAV_DESCRIPTOR_KEY);
        Self::update_klv_size(w, pos);
        Ok(())
    }

    fn write_aes3_desc(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
    ) -> Result<(), i32> {
        let pos = self.write_wav_common(ctx, w, st, MXF_AES3_DESCRIPTOR_KEY);
        Self::update_klv_size(w, pos);
        Ok(())
    }

    fn write_generic_sound_desc(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
    ) -> Result<(), i32> {
        let pos = self.write_generic_sound_common(ctx, w, st, MXF_GENERIC_SOUND_DESCRIPTOR_KEY);
        Self::update_klv_size(w, pos);
        Ok(())
    }

    fn write_tagged_value(&mut self, w: &mut MxfIo, name: &str, value: &str) -> i32 {
        let name_size = mxf_utf16_local_tag_length(Some(name));
        let indirect_value_size = 13 + mxf_utf16_local_tag_length(Some(value));

        if name_size == 0 || indirect_value_size == 13 {
            return 1;
        }

        Self::write_metadata_key(w, 0x013f00);
        Self::klv_encode_ber_length(w, (24 + name_size + indirect_value_size) as u64);

        // Instance UID
        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::TaggedValue, self.tagged_value_count as i32);

        // Name
        self.write_local_tag_utf16(w, 0x5001, name);

        // Indirect value
        self.write_local_tag(w, indirect_value_size as u16, 0x5003);
        w.write(&MXF_INDIRECT_VALUE_UTF16LE);
        put_str16(w, value, false);

        self.tagged_value_count += 1;
        0
    }

    fn write_user_comments(&mut self, w: &mut MxfIo) -> i32 {
        let mut count = 0;
        for (key, value) in comment_entries(&self.metadata) {
            if self.tagged_value_count >= u32::from(u16::MAX) {
                return count;
            }
            if self.write_tagged_value(w, &key[8..], &value) == 0 {
                count += 1;
            }
        }
        count
    }

    fn write_descriptor(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        st: &AVStream,
    ) -> Result<(), i32> {
        let index = self.streams[st.index as usize].index;
        let kind = MXF_ESSENCE_CONTAINER_ULS[index as usize].write_desc;
        match kind {
            DescriptorKind::Cdci => self.write_cdci_desc(ctx, w, st),
            DescriptorKind::Aes3 => self.write_aes3_desc(ctx, w, st),
            DescriptorKind::Wav => self.write_wav_desc(ctx, w, st),
            DescriptorKind::GenericSound => self.write_generic_sound_desc(ctx, w, st),
            DescriptorKind::S436m => self.write_s436m_anc_desc(ctx, w, st),
        }
    }

    fn write_package(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        packages: &[MxfPackage],
        pi: usize,
    ) -> Result<(), i32> {
        let package = packages[pi].clone();
        let track_count = ctx.streams.len() as i32 + 1;
        let name_size = mxf_utf16_local_tag_length(package.name.as_deref());
        let mut user_comment_count = 0;

        if package.type_ == MetaSetType::MaterialPackage {
            if self.store_user_comments {
                user_comment_count = self.write_user_comments(w);
            }
            Self::write_metadata_key(w, 0x013600);
            let len = 92i64
                + i64::from(name_size)
                + 16 * i64::from(track_count)
                + 16 * i64::from(user_comment_count)
                + 12 * i64::from(self.store_user_comments);
            Self::klv_encode_ber_length(w, len as u64);
        } else {
            Self::write_metadata_key(w, 0x013700);
            let len = 112i64
                + i64::from(name_size)
                + 16 * i64::from(track_count)
                + 12 * i64::from(self.store_user_comments);
            Self::klv_encode_ber_length(w, len as u64);
        }

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, package.type_, package.instance);

        self.write_local_tag(w, 32, 0x4401);
        self.write_umid(w, package.instance);

        if name_size > 0 {
            let name = package.name.clone().unwrap_or_default();
            self.write_local_tag_utf16(w, 0x4402, &name);
        }

        self.write_local_tag(w, 8, 0x4405);
        w.wb64(self.timestamp);
        self.write_local_tag(w, 8, 0x4404);
        w.wb64(self.timestamp);

        self.write_local_tag(w, (track_count * 16 + 8) as u16, 0x4403);
        Self::write_refs_count(w, track_count);
        for i in 0..track_count {
            Self::write_uuid(w, MetaSetType::Track, self.track_instance_count + i);
        }

        if self.store_user_comments {
            self.write_local_tag(w, (user_comment_count * 16 + 8) as u16, 0x4406);
            Self::write_refs_count(w, user_comment_count);
            for i in 0..user_comment_count {
                Self::write_uuid(
                    w,
                    MetaSetType::TaggedValue,
                    self.tagged_value_count as i32 - user_comment_count + i,
                );
            }
        }

        if package.type_ == MetaSetType::SourcePackage && package.instance == 1 {
            self.write_local_tag(w, 16, 0x4701);
            if ctx.streams.len() > 1 {
                Self::write_uuid(w, MetaSetType::MultipleDescriptor, 0);
                self.write_multi_descriptor(ctx, w);
            } else {
                Self::write_uuid(w, MetaSetType::SubDescriptor, 0);
            }
        } else if package.type_ == MetaSetType::SourcePackage && package.instance == 2 {
            self.write_local_tag(w, 16, 0x4701);
            Self::write_uuid(w, MetaSetType::TapeDescriptor, 0);
            self.write_tape_descriptor(w);
        }

        // The fake timecode track (`AVStream` with index -1).
        let tc_stream = AVStream::new(-1);
        self.write_track(ctx, w, TrackId::Timecode, &package);
        self.write_sequence(w, TrackId::Timecode, &tc_stream);
        self.write_timecode_component(w, &tc_stream);
        self.track_instance_count += 1;

        for i in 0..ctx.streams.len() {
            let st = &ctx.streams[i];
            self.write_track(ctx, w, TrackId::Stream(i), &package);
            self.write_sequence(w, TrackId::Stream(i), st);
            self.write_structural_component(w, TrackId::Stream(i), st, &package, packages);
            self.track_instance_count += 1;

            if package.type_ == MetaSetType::SourcePackage && package.instance == 1 {
                self.write_descriptor(ctx, w, st)?;
            }
        }
        Ok(())
    }

    fn write_essence_container_data(&self, w: &mut MxfIo) {
        Self::write_metadata_key(w, 0x012300);
        Self::klv_encode_ber_length(w, 72);

        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(w, MetaSetType::EssenceContainerData, 0);

        self.write_local_tag(w, 32, 0x2701);
        self.write_umid(w, 1);

        self.write_local_tag(w, 4, 0x3F07);
        w.wb32(1);

        self.write_local_tag(w, 4, 0x3F06);
        w.wb32(2);
    }

    fn write_header_metadata_sets(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
    ) -> Result<(), i32> {
        let mut packages = [
            MxfPackage {
                name: None,
                type_: MetaSetType::MaterialPackage,
                instance: 0,
                ref_: None,
            },
            MxfPackage {
                name: None,
                type_: MetaSetType::SourcePackage,
                instance: 1,
                ref_: None,
            },
            MxfPackage {
                name: None,
                type_: MetaSetType::SourcePackage,
                instance: 2,
                ref_: None,
            },
        ];
        packages[0].ref_ = Some(1);
        let mut package_count = 2usize;

        if let Some(v) = dict_str(&self.metadata, "material_package_name") {
            packages[0].name = Some(v.to_string());
        }
        if let Some(v) = dict_str(&self.metadata, "file_package_name") {
            packages[1].name = Some(v.to_string());
        } else {
            for st in &ctx.streams {
                if let Some((_, _, v)) = vec_dict_get(&st.metadata, "file_package_name", 0, false) {
                    packages[1].name = Some(v.to_string());
                    break;
                }
            }
        }
        if let Some(v) = dict_str(&self.metadata, "reel_name") {
            packages[2].name = Some(v.to_string());
            packages[1].ref_ = Some(2);
            package_count = 3;
        }

        self.write_preface(w);
        self.write_identification(ctx, w);
        self.write_content_storage(w, &packages[..package_count]);
        self.track_instance_count = 0;
        for i in 0..package_count {
            self.write_package(ctx, w, &packages, i)?;
        }
        self.write_essence_container_data(w);
        Ok(())
    }

    // -- partitions / index -------------------------------------------------

    /// `mxf->index_entries` growth (upstream preallocates chunks of 250).
    fn ensure_index(&mut self, i: usize) {
        if self.index_entries.len() <= i {
            self.index_entries.resize(i + 1, MxfIndexEntry::default());
        }
    }

    fn write_index_table_segment(&mut self, w: &mut MxfIo) -> Result<(), i32> {
        let mut temporal_reordering = 0;
        let mut key_index = self.last_key_index;
        let mut prev_non_b_picture = 0;
        let mut audio_frame_size = 0;

        if self.edit_units_count == 0 && self.edit_unit_byte_count == 0 {
            return Ok(());
        }

        w.write(&INDEX_TABLE_SEGMENT_KEY);
        Self::klv_encode_ber4_length(w, 0);
        let pos = w.tell();

        // Instance id
        self.write_local_tag(w, 16, 0x3C0A);
        Self::write_uuid(
            w,
            MetaSetType::IndexTableSegment,
            self.last_indexed_edit_unit,
        );

        // Index edit rate
        self.write_local_tag(w, 8, 0x3F0B);
        w.wb32(self.time_base.den as u32);
        w.wb32(self.time_base.num as u32);

        // Index start position
        self.write_local_tag(w, 8, 0x3F0C);
        w.wb64(self.last_indexed_edit_unit as u32 as u64);

        // Index duration
        self.write_local_tag(w, 8, 0x3F0D);
        if self.edit_unit_byte_count != 0 {
            w.wb64(0); // index table covers whole container
        } else {
            w.wb64(u64::from(self.edit_units_count));
        }

        // Edit unit byte count
        self.write_local_tag(w, 4, 0x3F05);
        w.wb32(self.edit_unit_byte_count as u32);

        // Index SID
        self.write_local_tag(w, 4, 0x3F06);
        w.wb32(2);

        // Body SID
        self.write_local_tag(w, 4, 0x3F07);
        w.wb32(1);

        // Real slice count - 1
        self.write_local_tag(w, 1, 0x3F08);
        w.w8(u8::from(self.edit_unit_byte_count == 0)); // only one slice for CBR

        // Delta entry array
        let nb_streams = self.streams.len();
        self.write_local_tag(w, (8 + (nb_streams + 1) * 6) as u16, 0x3F09);
        w.wb32((nb_streams + 1) as u32);
        w.wb32(6);
        // System item delta entry
        w.w8(0);
        w.w8(0); // slice entry
        w.wb32(0); // element delta
        // Each stream delta entry
        for i in 0..nb_streams {
            let sc = &self.streams[i];
            let temporal_reordering_sc = sc.temporal_reordering;
            let slice_offset = sc.slice_offset;
            let frame_size = sc.frame_size;
            w.w8(temporal_reordering_sc as u8);
            if temporal_reordering_sc != 0 {
                temporal_reordering = 1;
            }
            if self.edit_unit_byte_count != 0 {
                w.w8(0); // slice number
                w.wb32(slice_offset as u32);
            } else if i == 0 {
                // video track
                w.w8(0); // slice number
                w.wb32(KAG_SIZE); // system item size including klv fill
            } else {
                // audio or data track
                if audio_frame_size == 0 {
                    audio_frame_size = frame_size;
                    audio_frame_size += klv_fill_size(audio_frame_size as u64) as i32;
                }
                w.w8(1);
                w.wb32(((i - 1) as i32 * audio_frame_size) as u32);
            }
        }

        if self.edit_unit_byte_count == 0 {
            self.write_local_tag(w, (8 + self.edit_units_count * 15) as u16, 0x3F0A);
            w.wb32(self.edit_units_count);
            w.wb32(15);

            for i in 0..self.edit_units_count as usize {
                let mut temporal_offset = 0;

                if self.index_entries[i].flags & 0x33 == 0 {
                    // I-frame
                    let max_gop = self.streams[0].max_gop.max(i as i32 - self.last_key_index);
                    self.streams[0].max_gop = max_gop;
                    self.last_key_index = key_index;
                    key_index = i as i32;
                }

                if temporal_reordering != 0 {
                    let pic_num_in_gop = i as i32 - key_index;
                    if pic_num_in_gop != i32::from(self.index_entries[i].temporal_ref) {
                        let mut j = key_index;
                        while j < self.edit_units_count as i32 {
                            if pic_num_in_gop
                                == i32::from(self.index_entries[j as usize].temporal_ref)
                            {
                                break;
                            }
                            j += 1;
                        }
                        temporal_offset = j - key_index - pic_num_in_gop;
                        mxf_check_frame_offset(temporal_offset)?;
                    }
                }
                w.w8(temporal_offset as u8);

                if self.index_entries[i].flags & 0x30 == 0x30 {
                    // back and forward prediction
                    let offset = self.last_key_index - i as i32;
                    mxf_check_frame_offset(offset)?;
                    let b = self.streams[0]
                        .b_picture_count
                        .max(i as i32 - prev_non_b_picture);
                    self.streams[0].b_picture_count = b;
                    w.w8(offset as u8);
                } else {
                    let offset = key_index - i as i32;
                    mxf_check_frame_offset(offset)?;
                    w.w8(offset as u8); // key frame offset
                    if self.index_entries[i].flags & 0x20 == 0x20 {
                        self.last_key_index = key_index;
                    }
                    prev_non_b_picture = i as i32;
                }

                if self.index_entries[i].flags & 0x33 == 0
                    && self.index_entries[i].flags & 0x40 != 0
                    && temporal_offset == 0
                {
                    self.index_entries[i].flags |= 0x80; // random access
                }
                w.w8(self.index_entries[i].flags);
                // stream offset
                w.wb64(self.index_entries[i].offset);
                if nb_streams > 1 {
                    w.wb32(self.index_entries[i].slice_offset);
                } else {
                    w.wb32(0);
                }
            }

            self.last_key_index = key_index - self.edit_units_count as i32;
            self.last_indexed_edit_unit += self.edit_units_count as i32;
            self.edit_units_count = 0;
        }

        Self::update_klv_size(w, pos);
        Ok(())
    }

    fn write_klv_fill(&mut self, w: &mut MxfIo) {
        let pad = klv_fill_size(w.tell() as u64);
        if pad != 0 {
            w.write(&KLV_FILL_KEY);
            let pad = pad - 16 - 4;
            Self::klv_encode_ber4_length(w, pad as i32);
            w.fill(0, i64::from(pad));
            debug_assert_eq!(w.tell() as u64 & u64::from(KAG_SIZE - 1), 0);
        }
    }

    fn write_partition(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        bodysid: i32,
        indexsid: i32,
        key: Option<Uid>,
        write_metadata: bool,
    ) -> Result<(), i32> {
        let mut index_byte_count: u32 = 0;
        let partition_offset = w.tell() as u64;

        if self.edit_unit_byte_count == 0 && self.edit_units_count != 0 {
            index_byte_count =
                85 + 12 + (self.streams.len() as u32 + 1) * 6 + 12 + self.edit_units_count * 15;
        } else if self.edit_unit_byte_count != 0 && indexsid != 0 {
            index_byte_count = 80;
        }

        if index_byte_count != 0 {
            index_byte_count += 16 + 4; // encoded ber4 length
            index_byte_count += klv_fill_size(u64::from(index_byte_count)) as u32;
        }

        let is_body = key == Some(BODY_PARTITION_KEY);
        if is_body {
            self.body_partition_offset.push(partition_offset);
        }

        match key {
            Some(k) => w.write(&k),
            None => w.write(&BODY_PARTITION_KEY),
        }

        Self::klv_encode_ber4_length(
            w,
            (88 + 16 * descriptor_count(self.essence_container_count)) as i32,
        );

        w.wb16(1); // majorVersion
        w.wb16(3); // minorVersion
        w.wb32(KAG_SIZE); // KAGSize
        w.wb64(partition_offset); // ThisPartition

        if is_body && self.body_partition_offset.len() > 1 {
            w.wb64(self.body_partition_offset[self.body_partition_offset.len() - 2]);
        } else if key == Some(FOOTER_PARTITION_KEY) && !self.body_partition_offset.is_empty() {
            w.wb64(self.body_partition_offset[self.body_partition_offset.len() - 1]);
        } else {
            w.wb64(0);
        }

        w.wb64(self.footer_partition_offset as u64); // footerPartition

        let header_byte_count_offset = w.tell();
        w.wb64(0); // headerByteCount, update later

        w.wb64(u64::from(index_byte_count)); // indexByteCount
        w.wb32(if index_byte_count != 0 {
            indexsid as u32
        } else {
            0
        }); // indexSID

        // BodyOffset
        if bodysid != 0
            && self.edit_units_count != 0
            && !self.body_partition_offset.is_empty()
            && !self.is_opatom()
        {
            w.wb64(self.body_offset);
        } else {
            w.wb64(0);
        }

        w.wb32(bodysid as u32); // bodySID

        if self.is_opatom() {
            w.write(&OPATOM_UL);
        } else {
            w.write(&OP1A_UL);
        }

        self.write_essence_container_refs(w);

        if write_metadata {
            self.write_klv_fill(w);
            let start = w.tell();
            self.write_primer_pack(ctx, w);
            self.write_klv_fill(w);
            self.write_header_metadata_sets(ctx, w)?;
            let pos = w.tell();
            let header_byte_count = (pos - start + i64::from(klv_fill_size(pos as u64))) as u64;

            // Update header_byte_count (avio_seek in C).
            w.seek(header_byte_count_offset, 0);
            w.wb64(header_byte_count);
            w.seek(pos, 0);
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Essence frame parsers
// ---------------------------------------------------------------------------

/// `mxf_get_mpeg2_codec_ul`.
fn mxf_get_mpeg2_codec_ul(par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Option<Uid> {
    let long_gop = 1usize;
    if par.profile == 4 {
        // Main
        if par.level == 8 {
            return Some(MXF_MPEG2_CODEC_ULS[0 + long_gop]);
        } else if par.level == 4 {
            return Some(MXF_MPEG2_CODEC_ULS[4 + long_gop]);
        } else if par.level == 6 {
            return Some(MXF_MPEG2_CODEC_ULS[8 + long_gop]);
        }
    } else if par.profile == 0 {
        // 422
        if par.level == 5 {
            return Some(MXF_MPEG2_CODEC_ULS[2 + long_gop]);
        } else if par.level == 2 {
            return Some(MXF_MPEG2_CODEC_ULS[6 + long_gop]);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Small bit reader (H.264 SPS parsing)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    fn u(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.bit / 8;
            let shift = 7 - self.bit % 8;
            let b = self.data.get(byte).copied().unwrap_or(0);
            v = v.wrapping_shl(1) | u32::from((b >> shift) & 1);
            self.bit += 1;
        }
        v
    }

    fn ue(&mut self) -> u32 {
        let mut zeros = 0u32;
        while self.u(1) == 0 {
            zeros += 1;
            if zeros > 31 {
                return 0;
            }
        }
        let suffix = if zeros == 0 { 0 } else { self.u(zeros) };
        ((1u32 << zeros) - 1) + suffix
    }

    fn se(&mut self) -> i32 {
        let v = self.ue();
        if v & 1 != 0 {
            ((v + 1) / 2) as i32
        } else {
            -((v / 2) as i32)
        }
    }

    fn skip_scaling_list(&mut self, size: usize) {
        let mut last_scale = 8i32;
        let mut next_scale = 8i32;
        for _ in 0..size {
            if next_scale != 0 {
                let delta_scale = self.se();
                next_scale = (last_scale + delta_scale + 256) % 256;
            }
            if next_scale != 0 {
                last_scale = next_scale;
            }
        }
    }
}

/// Parsed subset of an H.264 SPS.
#[derive(Debug, Clone, Copy, Default)]
pub struct H264Sps {
    pub profile_idc: u8,
    pub constraint_set_flags: u8,
    pub level_idc: u8,
    pub sar: AVRational,
    pub frame_mbs_only_flag: u8,
}

const H264_HIGH_PROFILES: &[u32] = &[100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135];
const H264_SAR_TABLE: [(u16, u16); 17] = [
    (0, 1),
    (1, 1),
    (12, 11),
    (10, 11),
    (16, 11),
    (40, 33),
    (24, 11),
    (20, 11),
    (32, 11),
    (80, 33),
    (18, 11),
    (15, 11),
    (64, 33),
    (160, 99),
    (4, 3),
    (3, 2),
    (2, 1),
];

/// Minimal `ff_avc_decode_sps` for the fields mxfenc uses.
fn parse_h264_sps(nal: &[u8]) -> Option<H264Sps> {
    if nal.is_empty() {
        return None;
    }
    let mut gb = BitReader::new(&nal[1..]);
    let mut sps = H264Sps {
        profile_idc: gb.u(8) as u8,
        constraint_set_flags: gb.u(8) as u8,
        level_idc: gb.u(8) as u8,
        ..H264Sps::default()
    };
    let _sps_id = gb.ue();
    let _chroma_format_idc = if H264_HIGH_PROFILES.contains(&u32::from(sps.profile_idc)) {
        let chroma_format_idc = gb.ue();
        if chroma_format_idc == 3 {
            let _separate_colour_plane_flag = gb.u(1);
        }
        let _bit_depth_luma_minus8 = gb.ue();
        let _bit_depth_chroma_minus8 = gb.ue();
        let _qpprime_y_zero_transform_bypass_flag = gb.u(1);
        if gb.u(1) != 0 {
            // seq_scaling_matrix_present_flag
            let count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                if gb.u(1) != 0 {
                    gb.skip_scaling_list(if i < 6 { 16 } else { 64 });
                }
            }
        }
        chroma_format_idc
    } else {
        1
    };
    let _log2_max_frame_num_minus4 = gb.ue();
    let pic_order_cnt_type = gb.ue();
    if pic_order_cnt_type == 0 {
        let _log2_max_pic_order_cnt_lsb_minus4 = gb.ue();
    } else if pic_order_cnt_type == 1 {
        let _delta_pic_order_always_zero_flag = gb.u(1);
        let _offset_for_non_ref_pic = gb.se();
        let _offset_for_top_to_bottom_field = gb.se();
        let num_ref_frames_in_pic_order_cnt_cycle = gb.ue();
        for _ in 0..num_ref_frames_in_pic_order_cnt_cycle.min(256) {
            let _offset_for_ref_frame = gb.se();
        }
    }
    let _max_num_ref_frames = gb.ue();
    let _gaps_in_frame_num_value_allowed_flag = gb.u(1);
    let _pic_width_in_mbs_minus1 = gb.ue();
    let _pic_height_in_map_units_minus1 = gb.ue();
    sps.frame_mbs_only_flag = gb.u(1) as u8;
    if sps.frame_mbs_only_flag == 0 {
        let _mb_adaptive_frame_field_flag = gb.u(1);
    }
    let _direct_8x8_inference_flag = gb.u(1);
    if gb.u(1) != 0 {
        // frame_cropping_flag
        let _crop_left = gb.ue();
        let _crop_right = gb.ue();
        let _crop_top = gb.ue();
        let _crop_bottom = gb.ue();
    }
    if gb.u(1) != 0 {
        // vui_parameters_present_flag: only the aspect ratio part is used.
        if gb.u(1) != 0 {
            // aspect_ratio_info_present_flag
            let aspect_ratio_idc = gb.u(8);
            if aspect_ratio_idc == 255 {
                let w = gb.u(16);
                let h = gb.u(16);
                sps.sar = AVRational::new(w as i32, h as i32);
            } else if (aspect_ratio_idc as usize) < H264_SAR_TABLE.len() {
                let (w, h) = H264_SAR_TABLE[aspect_ratio_idc as usize];
                sps.sar = AVRational::new(i32::from(w), i32::from(h));
            }
        }
    }
    Some(sps)
}

/// `ff_nal_find_startcode` (libavformat/nal.c): first 00 00 01 at or after
/// `pos`.
fn nal_find_startcode(buf: &[u8], mut pos: usize) -> usize {
    while pos + 3 <= buf.len() {
        if buf[pos] == 0 && buf[pos + 1] == 0 && buf[pos + 2] == 1 {
            return pos;
        }
        pos += 1;
    }
    buf.len()
}

/// `avpriv_find_start_code` (libavcodec/startcode.c): returns the offset just
/// past the start code and updates `state` with the code.
fn avpriv_find_start_code(buf: &[u8], start: usize, state: &mut u32) -> usize {
    let mut i = start;
    if i >= buf.len() {
        return buf.len();
    }
    if buf.len() - i < 4 {
        while i < buf.len() {
            *state = (*state << 8) | u32::from(buf[i]);
            i += 1;
            if *state == 1 {
                return i;
            }
        }
        return buf.len();
    }
    for _ in 0..3 {
        *state = (*state << 8) | u32::from(buf[i]);
        i += 1;
        if *state == 1 {
            return i;
        }
    }
    while i < buf.len() {
        *state = (*state << 8) | u32::from(buf[i]);
        i += 1;
        if *state == 1 {
            break;
        }
    }
    i
}

// ---------------------------------------------------------------------------
// FFV1 range decoder (libavcodec/rangecoder.c subset)
// ---------------------------------------------------------------------------

struct RangeCoder<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
    low: i32,
    range: i32,
    zero_state: [u8; 256],
    one_state: [u8; 256],
}

impl<'a> RangeCoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut c = Self {
            data,
            pos: 2,
            end: data.len(),
            low: (i32::from(data.first().copied().unwrap_or(0)) << 8)
                | i32::from(data.get(1).copied().unwrap_or(0)),
            range: 0xFF00,
            zero_state: [0; 256],
            one_state: [0; 256],
        };
        if c.low >= 0xFF00 {
            c.low = 0xFF00;
            c.end = c.pos;
        }
        c
    }

    /// `ff_build_rac_states(c, 0.05 * (1LL << 32), 256 - 8)`.
    fn build_states(&mut self) {
        let factor = (0.05f64 * (1u64 << 32) as f64) as i64;
        let max_p = 256 - 8;
        let one: i64 = 1 << 32;
        let mut p: i64 = one / 2;
        let mut last_p8 = 0i32;
        for _ in 0..128 {
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= last_p8 {
                p8 = last_p8 + 1;
            }
            if last_p8 != 0 && last_p8 < 256 && p8 <= max_p {
                self.one_state[last_p8 as usize] = p8 as u8;
            }
            p += ((one - p) * factor + one / 2) >> 32;
            last_p8 = p8;
        }
        for i in (256 - max_p)..=max_p {
            if self.one_state[i as usize] != 0 {
                continue;
            }
            let mut p = (i as i64 * one + 128) >> 8;
            p += ((one - p) * factor + one / 2) >> 32;
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= i {
                p8 = i + 1;
            }
            if p8 > max_p {
                p8 = max_p;
            }
            self.one_state[i as usize] = p8 as u8;
        }
        for i in 1..255 {
            self.zero_state[i] = (256 - i32::from(self.one_state[256 - i])) as u8;
        }
    }

    fn refill(&mut self) {
        self.range <<= 8;
        self.low = self.low.wrapping_shl(8);
        if self.pos < self.end {
            self.low += i32::from(self.data[self.pos]);
            self.pos += 1;
        }
    }

    fn get_rac(&mut self, state: &mut u8) -> i32 {
        let range1 = (self.range * i32::from(*state)) >> 8;
        self.range -= range1;
        if self.low < self.range {
            *state = self.zero_state[*state as usize];
            if self.range < 0x100 {
                self.refill();
            }
            0
        } else {
            self.low -= self.range;
            *state = self.one_state[*state as usize];
            self.range = range1;
            if self.range < 0x100 {
                self.refill();
            }
            1
        }
    }
}

/// `get_ffv1_unsigned_symbol`.
fn get_ffv1_unsigned_symbol(c: &mut RangeCoder, state: &mut [u8; 32]) -> i32 {
    if c.get_rac(&mut state[0]) != 0 {
        return 0;
    }
    let mut e = 0i32;
    while c.get_rac(&mut state[1 + e.min(9) as usize]) != 0 {
        e += 1;
        if e > 31 {
            return rustmpeg_util::AVERROR_INVALIDDATA;
        }
    }
    let mut a = 1i32;
    let mut i = e - 1;
    while i >= 0 {
        a += a + c.get_rac(&mut state[22 + i.min(9) as usize]);
        i -= 1;
    }
    a
}

// ---------------------------------------------------------------------------
// Frame parsers (mxf_parse_*_frame)
// ---------------------------------------------------------------------------

impl MxfMuxer {
    fn parse_mpeg2_frame(
        &mut self,
        st: &mut AVStream,
        pkt: &AVPacket,
        e: &mut MxfIndexEntry,
    ) -> bool {
        let si = st.index as usize;
        let data = pkt.data();
        let size = data.len();
        let d = |k: usize| data.get(k).copied().unwrap_or(0);
        let mut c: u32 = u32::MAX;

        let end = size.saturating_sub(4);
        let mut i = 0usize;
        while i < end {
            c = (c << 8).wrapping_add(u32::from(data[i]));
            if c == 0x1b5 {
                if d(i + 1) & 0xf0 == 0x10 {
                    // sequence extension
                    st.codecpar.profile = i32::from(d(i + 1) & 0x07);
                    st.codecpar.level = i32::from(d(i + 2) >> 4);
                    self.streams[si].low_delay = i32::from(d(i + 6) >> 7);
                } else if i + 5 < size && d(i + 1) & 0xf0 == 0x80 {
                    // picture coding extension
                    let interlaced = i32::from(d(i + 5) & 0x80 == 0);
                    self.streams[si].interlaced = interlaced;
                    if interlaced != 0 {
                        self.streams[si].field_dominance = 1 + i32::from(d(i + 4) & 0x80 == 0);
                    }
                    break;
                }
            } else if c == 0x1b8 {
                // GOP
                if (d(i + 4) >> 6) & 0x01 != 0 {
                    if self.streams[si].seq_closed_gop == -1 {
                        self.streams[si].seq_closed_gop = 1;
                    }
                    self.streams[si].closed_gop = 1;
                    if e.flags & 0x40 != 0 {
                        e.flags |= 0x80; // random access
                    }
                } else {
                    self.streams[si].seq_closed_gop = 0;
                    self.streams[si].closed_gop = 0;
                }
            } else if c == 0x1b3 {
                // sequence header
                e.flags |= 0x40;
                match (d(i + 4) >> 4) & 0xf {
                    2 => self.streams[si].aspect_ratio = AVRational::new(4, 3),
                    3 => self.streams[si].aspect_ratio = AVRational::new(16, 9),
                    4 => self.streams[si].aspect_ratio = AVRational::new(221, 100),
                    _ => {
                        let (num, den, _) = av_reduce(
                            i64::from(st.codecpar.width),
                            i64::from(st.codecpar.height),
                            1024 * 1024,
                        );
                        self.streams[si].aspect_ratio = AVRational::new(num, den);
                    }
                }
            } else if c == 0x100 {
                // picture
                let pict_type = (d(i + 2) >> 3) & 0x07;
                e.temporal_ref = (u16::from(d(i + 1)) << 2) | u16::from(d(i + 2) >> 6);
                if pict_type == 2 {
                    // P-frame
                    e.flags |= 0x22;
                    self.streams[si].closed_gop = 0;
                } else if pict_type == 3 {
                    // B-frame
                    if self.streams[si].closed_gop != 0 {
                        e.flags |= 0x13; // only backward prediction
                    } else {
                        e.flags |= 0x33;
                    }
                    self.streams[si].temporal_reordering = -1;
                } else if pict_type == 0 {
                    return false;
                }
            }
            i += 1;
        }

        if !self.is_d10() {
            let Some(codec_ul) = mxf_get_mpeg2_codec_ul(&st.codecpar) else {
                return false;
            };
            self.streams[si].codec_ul = codec_ul;
            self.streams[si].picture_descriptor_key = PictureDescriptorKey::MpegVideo;
        }
        true
    }

    fn parse_dv_frame(&mut self, st: &AVStream, pkt: &AVPacket) -> i32 {
        if self.header_written {
            return 1;
        }
        let data = pkt.data();
        // Check for minimal frame size.
        if data.len() < 120000 {
            return -1;
        }
        let si = st.index as usize;
        let apt = data[4] & 0x7;
        let vs_off = 80 * 5 + 48;
        let vsc_off = 80 * 5 + 53;
        let stype = data[vs_off + 3] & 0x1f;
        let pal = (data[vs_off + 3] >> 5) & 0x1;

        let aspect_ratio = if data[vsc_off + 2] & 0x07 == 0x02 {
            AVRational::new(16, 9)
        } else {
            AVRational::new(4, 3)
        };
        let mut interlaced = i32::from((data[vsc_off + 3] >> 4) & 0x01);

        let ul_index = match stype {
            0x18 => {
                // DV100 720p
                if interlaced != 0 {
                    interlaced = 0;
                }
                8 + pal
            }
            0x14 => 6 + pal, // DV100 1080i
            0x04 => 4 + pal, // DV50
            _ => {
                // DV25
                if apt == 0 { pal } else { 2 + pal }
            }
        };
        let (container, codec) = MXF_DV_ULS[ul_index as usize];
        let stream = &mut self.streams[si];
        stream.aspect_ratio = aspect_ratio;
        stream.interlaced = interlaced;
        stream.container_ul = container;
        stream.codec_ul = codec;
        stream.frame_size = pkt.size() as i32;
        1
    }
}

impl MxfMuxer {
    fn parse_dnxhd_frame(&mut self, st: &AVStream, pkt: &AVPacket) -> bool {
        if self.header_written {
            return true;
        }
        let data = pkt.data();
        if data.len() < 43 {
            return false;
        }
        let si = st.index as usize;
        let cid = u32::from_be_bytes([data[0x28], data[0x29], data[0x2a], data[0x2b]]) as u16;
        self.streams[si].cid = i32::from(cid);
        let mut found = None;
        for (i, &(entry_cid, interlaced, ref codec_ul)) in MXF_DNXHD_CODEC_ULS.iter().enumerate() {
            if cid == entry_cid {
                found = Some((i, interlaced, *codec_ul));
                break;
            }
        }
        let Some((_, interlaced, codec_ul)) = found else {
            return false;
        };
        self.streams[si].codec_ul = codec_ul;
        self.streams[si].interlaced = i32::from(interlaced);
        let stream = &mut self.streams[si];
        if cid >= 1270 {
            // RI raster
            let (num, den, _) = av_reduce(
                i64::from(st.codecpar.width),
                i64::from(st.codecpar.height),
                i64::from(i32::MAX),
            );
            stream.aspect_ratio = AVRational::new(num, den);
        } else {
            stream.aspect_ratio = AVRational::new(16, 9);
        }
        stream.frame_size = pkt.size() as i32;
        if cid == 1270 || cid == 1256 {
            stream.picture_descriptor_key = PictureDescriptorKey::Rgba;
        }
        true
    }

    fn parse_prores_frame(&mut self, st: &AVStream, pkt: &AVPacket) -> bool {
        if self.header_written {
            return true;
        }
        let si = st.index as usize;
        let profile = st.codecpar.profile;
        let mut found = None;
        for &(p, ref ul) in &MXF_PRORES_CODEC_ULS {
            if profile == p {
                found = Some(*ul);
                break;
            }
        }
        let Some(ul) = found else {
            return false;
        };
        self.streams[si].codec_ul = ul;
        self.streams[si].frame_size = pkt.size() as i32;
        true
    }

    fn parse_h264_frame(
        &mut self,
        st: &mut AVStream,
        pkt: &AVPacket,
        e: &mut MxfIndexEntry,
    ) -> bool {
        let si = st.index as usize;
        let data = pkt.data();
        let mut pos = 0usize;
        let mut state: u32 = u32::MAX;
        let mut codec_ul: Option<Uid> = None;
        let mut extra_size: i32 = 512;
        let mut has_sps = false;
        let mut intra_only = false;
        let mut avc_intra = false;
        let mut sps = H264Sps::default();

        loop {
            pos = avpriv_find_start_code(data, pos, &mut state);
            if pos >= data.len() {
                break;
            }
            match state & 0x1f {
                7 => {
                    // H264_NAL_SPS
                    e.flags |= 0x40;
                    if self.header_written {
                        // C breaks the switch only; the loop rescans.
                        continue;
                    }
                    let nal_end = nal_find_startcode(data, pos);
                    let Some(parsed) = parse_h264_sps(&data[pos..nal_end]) else {
                        return false;
                    };
                    sps = parsed;
                    has_sps = true;
                    intra_only = (sps.constraint_set_flags >> 3) & 1 != 0;
                    self.streams[si].interlaced = i32::from(sps.frame_mbs_only_flag == 0);
                    pos = nal_end;
                }
                8 => {
                    // H264_NAL_PPS
                    if e.flags & 0x40 != 0 {
                        // sequence header present
                        e.flags |= 0x80; // random access
                        extra_size = 0;
                    }
                }
                5 => {
                    // H264_NAL_IDR_SLICE
                    e.flags |= 0x04;
                    pos = data.len();
                }
                1 => {
                    // H264_NAL_SLICE
                    let mut gb = BitReader::new(&data[pos..]);
                    let _first_mb_in_slice = gb.ue();
                    let slice_type = gb.ue();
                    match slice_type % 5 {
                        0 => {
                            e.flags |= 0x20; // P picture
                            e.flags |= 0x06;
                        }
                        1 => {
                            e.flags |= 0x30; // B picture
                            e.flags |= 0x03; // non-referenced B picture
                        }
                        _ => {}
                    }
                    pos = data.len();
                }
                _ => {}
            }
        }

        if self.header_written {
            return true;
        }

        if !has_sps {
            self.streams[si].interlaced =
                i32::from(st.codecpar.field_order != field_order::PROGRESSIVE);
        }
        let frame_size = pkt.size() as i32 + extra_size;

        for entry in &MXF_H264_CODEC_ULS {
            if frame_size == entry.frame_size
                && self.streams[si].interlaced == i32::from(entry.interlaced)
            {
                codec_ul = Some(entry.uid);
                self.streams[si].aspect_ratio = AVRational::new(16, 9); // 16:9 is mandatory for broadcast HD
                st.codecpar.profile = i32::from(entry.profile);
                avc_intra = true;
                self.cbr_index = true;
                self.streams[si].frame_size = pkt.size() as i32;
                if self.streams[si].interlaced != 0 {
                    self.streams[si].field_dominance = 1; // top field first is mandatory for AVC Intra
                }
                break;
            } else if has_sps
                && entry.frame_size == 0
                && i32::from(entry.profile) == i32::from(sps.profile_idc)
                && (entry.intra_only < 0 || i32::from(entry.intra_only) == i32::from(intra_only))
            {
                codec_ul = Some(entry.uid);
                st.codecpar.profile = i32::from(sps.profile_idc);
                st.codecpar.level = i32::from(sps.level_idc);
                // continue to check for avc intra
            }
        }

        let Some(ul) = codec_ul else {
            return false;
        };
        self.streams[si].codec_ul = ul;

        if avc_intra {
            self.streams[si].picture_descriptor_key = PictureDescriptorKey::MpegVideo;
        } else {
            self.streams[si].sub_descriptor = SubDescriptor::Avc;
        }
        true
    }

    fn parse_ffv1_frame(&mut self, st: &AVStream, pkt: &AVPacket) -> bool {
        let si = st.index as usize;
        self.streams[si].frame_size = pkt.size() as i32;

        if self.header_written {
            return true;
        }

        let mut state = [128u8; 32];
        let version;
        if !st.codecpar.extradata.is_empty() {
            let mut c = RangeCoder::new(&st.codecpar.extradata);
            c.build_states();
            let v = get_ffv1_unsigned_symbol(&mut c, &mut state);
            if !(2..=4).contains(&v) {
                return false;
            }
            self.streams[si].micro_version = get_ffv1_unsigned_symbol(&mut c, &mut state);
            version = v;
        } else {
            let mut c = RangeCoder::new(pkt.data());
            c.build_states();
            let mut keystate = 128u8;
            c.get_rac(&mut keystate); // keyframe
            let v = get_ffv1_unsigned_symbol(&mut c, &mut state);
            if v >= 2 {
                return false;
            }
            version = v;
        }
        self.streams[si].version = version;
        self.streams[si].codec_ul = MXF_FFV1_CODEC_ULS[version as usize];
        self.streams[si].sub_descriptor = SubDescriptor::Ffv1;

        if st.codecpar.field_order > field_order::PROGRESSIVE {
            self.streams[si].interlaced = 1;
            self.streams[si].field_dominance = if st.codecpar.field_order
                == (if st.codecpar.field_order == field_order::TT
                    || st.codecpar.field_order == field_order::TB
                {
                    field_order::TT
                } else {
                    field_order::BB
                }) {
                1
            } else {
                2
            };
        }
        let (num, den, _) = av_reduce(
            i64::from(st.codecpar.width) * i64::from(st.codecpar.sample_aspect_ratio.num),
            i64::from(st.codecpar.height) * i64::from(st.codecpar.sample_aspect_ratio.den),
            i64::from(i32::MAX),
        );
        self.streams[si].aspect_ratio = AVRational::new(num, den);

        if let Some(desc) = av_pix_fmt_desc_get(st.codecpar.format) {
            if desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0 {
                self.streams[si].picture_descriptor_key = PictureDescriptorKey::Rgba;
            }
        }
        true
    }

    fn parse_jpeg2000_frame(&mut self, st: &AVStream, pkt: &AVPacket) -> i32 {
        const JPEG2000_SOC: u16 = 0xFF4F;
        const JPEG2000_SIZ: u16 = 0xFF51;
        if self.header_written {
            return 1;
        }
        let si = st.index as usize;
        let pix_desc = pix_desc_or_default(st.codecpar.format);
        let data = pkt.data();
        let get_be16 = |pos: &mut usize| -> u16 {
            let v = u16::from(data.get(*pos).copied().unwrap_or(0)) << 8
                | u16::from(data.get(*pos + 1).copied().unwrap_or(0));
            *pos += 2;
            v
        };
        let get_be32 = |pos: &mut usize| -> u32 {
            let v = u32::from(get_be16(pos)) << 16 | u32::from(get_be16(pos));
            v
        };
        // bytestream2: scan for the SOC marker, then verify it.
        let mut pos = 0usize;
        while data.len().saturating_sub(pos) >= 3 {
            let peek = u16::from(data[pos]) << 8 | u16::from(data[pos + 1]);
            if peek == JPEG2000_SOC {
                break;
            }
            pos += 1;
        }
        if get_be16(&mut pos) != JPEG2000_SOC {
            return rustmpeg_util::AVERROR_INVALIDDATA;
        }
        if get_be16(&mut pos) != JPEG2000_SIZ {
            return rustmpeg_util::AVERROR_INVALIDDATA;
        }
        let _lsiz = get_be16(&mut pos);
        let j2k_info = &mut self.streams[si].j2k_info;
        j2k_info.j2k_cap = get_be16(&mut pos);
        j2k_info.j2k_xsiz = get_be32(&mut pos);
        j2k_info.j2k_ysiz = get_be32(&mut pos);
        j2k_info.j2k_x0siz = get_be32(&mut pos);
        j2k_info.j2k_y0siz = get_be32(&mut pos);
        j2k_info.j2k_xtsiz = get_be32(&mut pos);
        j2k_info.j2k_ytsiz = get_be32(&mut pos);
        j2k_info.j2k_xt0siz = get_be32(&mut pos);
        j2k_info.j2k_yt0siz = get_be32(&mut pos);
        let j2k_ncomponents = get_be16(&mut pos);
        if i32::from(j2k_ncomponents) != pix_desc.nb_components {
            return rustmpeg_util::AVERROR_INVALIDDATA;
        }
        for i in 0..3 * usize::from(j2k_ncomponents) {
            j2k_info.j2k_comp_desc[i] = data.get(pos).copied().unwrap_or(0);
            pos += 1;
        }
        self.streams[si].frame_size = pkt.size() as i32;
        self.streams[si].sub_descriptor = SubDescriptor::Jpeg2000;
        1
    }
}

// ---------------------------------------------------------------------------
// Init (mxf_init)
// ---------------------------------------------------------------------------

impl MxfMuxer {
    fn init_timecode(&mut self, st: &AVStream, tbc: AVRational) -> Result<(), i32> {
        let mut tcr = dict_str(&self.metadata, "timecode").map(str::to_string);

        if ff_mxf_get_content_package_rate(tbc) == 0
            && self.strict_std_compliance > FF_COMPLIANCE_UNOFFICIAL
        {
            return Err(-22);
        }

        self.timecode_base = (tbc.den + tbc.num / 2) / tbc.num;
        if tcr.is_none() {
            tcr = vec_dict_get(&st.metadata, "timecode", 0, false).map(|(_, _, v)| v.to_string());
        }

        let rate = av_inv_q(tbc);
        match tcr {
            Some(s) => self.tc = av_timecode_init_from_string(rate, &s)?,
            None => self.tc = crate::timecode::av_timecode_init(rate, 0, 0)?,
        }
        Ok(())
    }

    fn gen_umid(&mut self) {
        // av_get_random_seed has no counterpart here; xorshift64* seeded
        // from the clock stands in for it (documented).
        let mut x = self.random_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.random_state = x;
        let seed = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32;
        let umid = u64::from(seed).wrapping_add(0x5294_7134_0000_0000);
        self.umid[..8].copy_from_slice(&umid.to_be_bytes());
        self.umid[8..].copy_from_slice(&(umid >> 8).to_be_bytes());
        self.instance_number = seed & 0xFF_FFFF;
    }

    fn init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        if self.is_opatom() && ctx.streams.len() != 1 {
            return Err(-1);
        }
        if av_dict_get(
            self.metadata.as_ref(),
            "comment_",
            None,
            AV_DICT_IGNORE_SUFFIX,
        )
        .is_none()
        {
            self.store_user_comments = false;
        }

        let nb_streams = ctx.streams.len();
        self.streams = (0..nb_streams).map(|_| MxfStreamContext::new()).collect();
        let mut present = [0i32; 12];

        for i in 0..nb_streams {
            let mut sc = self.streams[i].clone();
            sc.index = -1;
            let st = &mut ctx.streams[i];
            let is_video = st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO;

            if ((i == 0) != is_video) && !self.is_opatom() {
                return Err(-1);
            }

            if is_video {
                if av_pix_fmt_desc_get(st.codecpar.format).is_none() {
                    return Err(-1);
                }
                let mut tbc = AVRational::new(0, 1);
                if st.avg_frame_rate.num > 0 && st.avg_frame_rate.den > 0 {
                    tbc = av_inv_q(st.avg_frame_rate);
                } else if st.r_frame_rate.num > 0 && st.r_frame_rate.den > 0 {
                    tbc = av_inv_q(st.r_frame_rate);
                }
                if st.codecpar.sample_aspect_ratio.num != 0
                    && st.codecpar.sample_aspect_ratio.den != 0
                {
                    sc.aspect_ratio = av_mul_q(
                        st.codecpar.sample_aspect_ratio,
                        AVRational::new(st.codecpar.width, st.codecpar.height),
                    );
                }
                self.content_package_rate = ff_mxf_get_content_package_rate(tbc);
                self.time_base = tbc;
                avpriv_set_pts_info(st, tbc.num, tbc.den);
                self.init_timecode(st, tbc)?;

                if st.codecpar.codec_id == AV_CODEC_ID_MPEG2VIDEO {
                    sc.seq_closed_gop = -1; // unknown yet
                }
                sc.picture_descriptor_key = PictureDescriptorKey::Cdci;
                sc.video_bit_rate = st.codecpar.bit_rate as i32;

                if self.is_d10()
                    || st.codecpar.codec_id == AV_CODEC_ID_DNXHD
                    || st.codecpar.codec_id == AV_CODEC_ID_DVVIDEO
                {
                    self.cbr_index = true;
                }

                if self.is_d10() {
                    let ntsc = i32::from(self.time_base.den != 25);
                    if st.codecpar.codec_id != AV_CODEC_ID_MPEG2VIDEO {
                        return Err(-22);
                    }
                    let ul_index = if sc.video_bit_rate == 50_000_000 && self.time_base.den == 25 {
                        0
                    } else if (sc.video_bit_rate == 49_999_840 || sc.video_bit_rate == 50_000_000)
                        && ntsc != 0
                    {
                        1
                    } else if sc.video_bit_rate == 40_000_000 {
                        2 + ntsc
                    } else if sc.video_bit_rate == 30_000_000 {
                        4 + ntsc
                    } else {
                        return Err(-1);
                    };
                    sc.codec_ul = MXF_D10_CODEC_ULS[ul_index as usize];
                    sc.container_ul = MXF_D10_CONTAINER_ULS[ul_index as usize];
                    sc.index = EssenceIndex::D10Video as i32;
                    sc.signal_standard = 1;
                    sc.frame_size = (i64::from(sc.video_bit_rate) * i64::from(self.time_base.num)
                        / (8 * i64::from(self.time_base.den)))
                        as i32;
                }
                if self.signal_standard >= 0 {
                    sc.signal_standard = self.signal_standard;
                }
            } else if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                if st.codecpar.sample_rate != 48000 {
                    return Err(-1);
                }
                avpriv_set_pts_info(st, 1, st.codecpar.sample_rate);
                if self.is_d10() {
                    if st.index != 1 {
                        return Err(-1);
                    }
                    if st.codecpar.codec_id != AV_CODEC_ID_PCM_S16LE
                        && st.codecpar.codec_id != AV_CODEC_ID_PCM_S24LE
                    {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    }
                    if st.codecpar.ch_layout.nb_channels > 8 {
                        return Err(-22);
                    }
                    sc.index = EssenceIndex::D10Audio as i32;
                    sc.container_ul = self.streams[0].container_ul;
                    sc.frame_size = (4 + 8
                        * av_rescale_rnd(
                            i64::from(st.codecpar.sample_rate),
                            i64::from(self.time_base.num),
                            i64::from(self.time_base.den),
                            AvRounding::Up,
                        )
                        * 4) as i32;
                } else if self.is_opatom() {
                    let tbc = av_inv_q(self.audio_edit_rate);
                    if st.codecpar.codec_id != AV_CODEC_ID_PCM_S16LE
                        && st.codecpar.codec_id != AV_CODEC_ID_PCM_S24LE
                    {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    }
                    if st.codecpar.ch_layout.nb_channels != 1 {
                        return Err(-22);
                    }
                    self.time_base = st.time_base;
                    self.init_timecode(st, tbc)?;
                    self.edit_unit_byte_count = (av_get_bits_per_sample(st.codecpar.codec_id)
                        * st.codecpar.ch_layout.nb_channels)
                        >> 3;
                    sc.index = EssenceIndex::Wav as i32;
                } else {
                    self.slice_count = 1;
                    sc.frame_size = (st.codecpar.ch_layout.nb_channels
                        * av_rescale_rnd(
                            i64::from(st.codecpar.sample_rate),
                            i64::from(self.time_base.num),
                            i64::from(self.time_base.den),
                            AvRounding::Up,
                        ) as i32
                        * av_get_bits_per_sample(st.codecpar.codec_id)
                        / 8) as i32;
                }
            } else if st.codecpar.codec_type == AVMEDIA_TYPE_DATA
                || st.codecpar.codec_id == AV_CODEC_ID_EIA_608
            {
                let data_type =
                    vec_dict_get(&st.metadata, "data_type", 0, false).map(|(_, _, v)| v);
                if data_type == Some("vbi_vanc_smpte_436M")
                    || st.codecpar.codec_id == AV_CODEC_ID_SMPTE_436M_ANC
                    || st.codecpar.codec_id == AV_CODEC_ID_EIA_608
                {
                    sc.index = EssenceIndex::S436m as i32;
                } else {
                    return Err(-1);
                }
                if st.index != nb_streams as i32 - 1 {
                    return Err(-1);
                }
            }

            if sc.index == -1 {
                sc.index = Self::get_essence_container_ul_index(st.codecpar.codec_id);
                if sc.index == -1 {
                    return Err(-1);
                }
            }

            let entry = MXF_ESSENCE_CONTAINER_ULS[sc.index as usize];
            if sc.codec_ul[0] == 0 {
                sc.codec_ul = entry.codec_ul;
            }
            if sc.container_ul[0] == 0 {
                sc.container_ul = entry.container_ul;
            }
            sc.track_essence_element_key[..15].copy_from_slice(&entry.element_ul[..15]);
            sc.track_essence_element_key[15] = present[sc.index as usize] as u8;
            if self.is_opatom() && st.codecpar.codec_id == AV_CODEC_ID_DNXHD {
                // Clip-wrapping requires 0x0D per ST2019-4:2009 or 0x06 per
                // the previous version; 0x06 keeps Avid compatibility.
                sc.track_essence_element_key[14] = 0x06;
            }
            if present[sc.index as usize] == 0 {
                self.essence_container_count += 1;
            }
            present[sc.index as usize] += 1;
            self.streams[i] = sc;
        }

        if self.is_d10() || self.is_opatom() {
            self.essence_container_count = 1;
        }

        if !(ctx.flags & flags::BITEXACT != 0) {
            self.gen_umid();
        }

        let dv_element_ul = MXF_ESSENCE_CONTAINER_ULS[EssenceIndex::Dv as usize].element_ul;
        for i in 0..nb_streams {
            let sc = &mut self.streams[i];
            sc.track_essence_element_key[13] = present[sc.index as usize] as u8;
            if sc.track_essence_element_key[..13] == dv_element_ul[..13] {
                // DV: the C code reads AV_RB32(key+13), i.e. the last three
                // key bytes plus the first byte of the following `index`
                // field (little-endian). Reproduce that observable layout.
                let k = &sc.track_essence_element_key;
                sc.order = (0x15 << 24)
                    | i32::from_be_bytes([k[13], k[14], k[15], (sc.index & 0xff) as u8]);
            } else {
                let k = &sc.track_essence_element_key;
                sc.order = i32::from_be_bytes([k[12], k[13], k[14], k[15]]);
            }
        }

        if let Some(ts) = parse_creation_time_metadata(&self.metadata) {
            self.timestamp = mxf_parse_timestamp(ts);
        }
        self.duration = u64::MAX; // -1

        Ok(())
    }

    // -- essence / system items ------------------------------------------

    fn write_system_item(&mut self, ctx: &AVFormatContext, w: &mut MxfIo) {
        let frame = (self.last_indexed_edit_unit + self.edit_units_count as i32) as u32;
        let mut system_item_bitmap = 0x58u8; // UL, user date/time stamp, picture present

        for st in &ctx.streams {
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                system_item_bitmap |= 0x4;
            } else if st.codecpar.codec_type == AVMEDIA_TYPE_DATA
                || st.codecpar.codec_id == AV_CODEC_ID_EIA_608
            {
                system_item_bitmap |= 0x2;
            }
        }

        w.write(&SYSTEM_METADATA_PACK_KEY);
        Self::klv_encode_ber4_length(w, 57);
        w.w8(system_item_bitmap);
        w.w8(self.content_package_rate as u8);
        w.w8(0x00); // content package type
        w.wb16(0x00); // channel handle
        w.wb16((frame & 0xFFFF) as u16); // continuity count, supposed to overflow
        if self.essence_container_count > 1 {
            w.write(&MULTIPLE_DESC_UL);
        } else {
            w.write(&self.streams[0].container_ul);
        }
        w.w8(0);
        w.wb64(0);
        w.wb64(0); // creation date/time stamp

        w.w8(0x81); // SMPTE 12M time code
        let time_code = av_timecode_get_smpte_from_framenum(&self.tc, frame as i32);
        w.wb32(time_code);
        w.wb32(0); // binary group data
        w.wb64(0);

        w.write(&SYSTEM_METADATA_PACKAGE_SET_KEY);
        Self::klv_encode_ber4_length(w, 35);
        w.w8(0x83); // UMID
        w.wb16(0x20);
        self.write_umid(w, 1);
    }

    fn write_d10_audio_packet(&mut self, w: &mut MxfIo, st: &AVStream, pkt: &AVPacket) {
        let data = pkt.data();
        let block_align = st.codecpar.block_align.max(1) as usize;
        let frame_size = data.len() / block_align;
        let channels = st.codecpar.ch_layout.nb_channels.max(0) as usize;

        Self::klv_encode_ber4_length(w, (4 + frame_size * 4 * 8) as i32);
        w.w8(if frame_size == 1920 {
            0
        } else {
            ((self.edit_units_count.wrapping_sub(1)) % 5 + 1) as u8
        });
        w.wl16(frame_size as u16);
        w.w8(((1u32 << channels) - 1) as u8);

        let mut samples = 0usize;
        let end = data.len();
        while samples < end {
            let mut i = 0usize;
            while i < channels {
                let sample = if st.codecpar.codec_id == AV_CODEC_ID_PCM_S24LE {
                    let v = if samples + 2 < end {
                        u32::from(data[samples])
                            | (u32::from(data[samples + 1]) << 8)
                            | (u32::from(data[samples + 2]) << 16)
                    } else {
                        0
                    };
                    samples += 3;
                    v << 4
                } else {
                    let v = if samples + 1 < end {
                        u32::from(data[samples]) | (u32::from(data[samples + 1]) << 8)
                    } else {
                        0
                    };
                    samples += 2;
                    v << 12
                };
                w.wl32(sample | i as u32);
                i += 1;
            }
            while i < 8 {
                w.wl32(i as u32);
                i += 1;
            }
        }
    }

    fn write_opatom_body_partition(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
    ) -> Result<(), i32> {
        let key = if !self.header_written {
            Some(BODY_PARTITION_KEY)
        } else {
            None
        };
        self.write_partition(ctx, w, 1, 0, key, false)?;
        self.write_klv_fill(w);
        w.write(&self.streams[0].track_essence_element_key);
        Self::klv_encode_ber9_length(w, self.body_offset);
        Ok(())
    }

    fn write_opatom_packet(
        &mut self,
        ctx: &AVFormatContext,
        w: &mut MxfIo,
        pkt: &AVPacket,
        ie: &MxfIndexEntry,
    ) -> Result<(), i32> {
        if !self.header_written {
            self.write_partition(ctx, w, 0, 0, Some(HEADER_OPEN_PARTITION_KEY), true)?;
            self.write_klv_fill(w);
            self.write_opatom_body_partition(ctx, w)?;
            self.header_written = true;
        }

        if self.edit_unit_byte_count == 0 {
            let i = self.edit_units_count as usize;
            self.ensure_index(i);
            self.index_entries[i].offset = self.body_offset;
            self.index_entries[i].flags = ie.flags;
            self.index_entries[i].temporal_ref = ie.temporal_ref;
        }
        self.edit_units_count += 1;
        w.write(pkt.data());
        self.body_offset += pkt.size() as u64;
        Ok(())
    }

    fn compute_edit_unit_byte_count(&mut self) {
        if self.is_opatom() {
            self.edit_unit_byte_count = self.streams[0].frame_size;
            return;
        }
        self.edit_unit_byte_count = KAG_SIZE as i32; // system element
        for i in 0..self.streams.len() {
            self.streams[i].slice_offset = self.edit_unit_byte_count;
            self.edit_unit_byte_count += 16 + 4 + self.streams[i].frame_size;
            self.edit_unit_byte_count += klv_fill_size(self.edit_unit_byte_count as u64) as i32;
        }
    }
}

// ---------------------------------------------------------------------------
// Packet writing / footer
// ---------------------------------------------------------------------------

impl MxfMuxer {
    fn write_packet_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        w: &mut MxfIo,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let si = pkt.stream_index as usize;
        let mut ie = MxfIndexEntry::default();

        if !self.header_written && pkt.stream_index != 0 && !self.is_opatom() {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }

        if !self.cbr_index
            && self.edit_unit_byte_count == 0
            && self.edit_units_count % EDIT_UNITS_PER_BODY == 0
        {
            // Upstream reallocates the index entry array in chunks of
            // EDIT_UNITS_PER_BODY; the Vec grows on demand instead.
            self.ensure_index((self.edit_units_count + EDIT_UNITS_PER_BODY) as usize);
        }

        let codec_id = ctx.streams[si].codecpar.codec_id;
        let st = &mut ctx.streams[si];
        match codec_id {
            AV_CODEC_ID_MPEG2VIDEO => {
                if !self.parse_mpeg2_frame(st, pkt, &mut ie) {
                    return Err(-1);
                }
            }
            AV_CODEC_ID_DNXHD => {
                if !self.parse_dnxhd_frame(st, pkt) {
                    return Err(-1);
                }
            }
            AV_CODEC_ID_PRORES => {
                if !self.parse_prores_frame(st, pkt) {
                    return Err(-1);
                }
            }
            AV_CODEC_ID_DVVIDEO => {
                if self.parse_dv_frame(st, pkt) == 0 {
                    return Err(-1);
                }
            }
            AV_CODEC_ID_H264 => {
                if !self.parse_h264_frame(st, pkt, &mut ie) {
                    return Err(-1);
                }
            }
            AV_CODEC_ID_FFV1 => {
                if !self.parse_ffv1_frame(st, pkt) {
                    return Err(-1);
                }
            }
            AV_CODEC_ID_JPEG2000 => {
                if self.parse_jpeg2000_frame(st, pkt) == 0 {
                    return Err(-1);
                }
            }
            _ => {}
        }

        if self.cbr_index {
            if pkt.size() as i32 != self.streams[si].frame_size
                && ctx.streams[si].codecpar.codec_type == AVMEDIA_TYPE_VIDEO
            {
                return Err(-1);
            }
            if !self.header_written {
                self.compute_edit_unit_byte_count();
            }
        }

        if self.is_opatom() {
            return self.write_opatom_packet(ctx, w, pkt, &ie);
        }

        if !self.header_written {
            if self.edit_unit_byte_count != 0 {
                self.write_partition(ctx, w, 1, 2, Some(HEADER_OPEN_PARTITION_KEY), true)?;
                self.write_klv_fill(w);
                self.write_index_table_segment(w)?;
            } else {
                self.write_partition(ctx, w, 0, 0, Some(HEADER_OPEN_PARTITION_KEY), true)?;
            }
            self.header_written = true;
        }

        if ctx.streams[si].index == 0 {
            if self.edit_unit_byte_count == 0
                && (self.edit_units_count == 0 || self.edit_units_count > EDIT_UNITS_PER_BODY)
                && ie.flags & 0x33 == 0
            {
                // I-frame, GOP start
                self.write_klv_fill(w);
                self.write_partition(ctx, w, 1, 2, Some(BODY_PARTITION_KEY), false)?;
                self.write_klv_fill(w);
                self.write_index_table_segment(w)?;
            }

            self.write_klv_fill(w);
            self.write_system_item(ctx, w);

            if self.edit_unit_byte_count == 0 {
                let i = self.edit_units_count as usize;
                self.ensure_index(i);
                self.index_entries[i].offset = self.body_offset;
                self.index_entries[i].flags = ie.flags;
                self.index_entries[i].temporal_ref = ie.temporal_ref;
                self.body_offset += u64::from(KAG_SIZE); // size of system element
            }
            self.edit_units_count += 1;
        } else if self.edit_unit_byte_count == 0 && ctx.streams[si].index == 1 {
            if self.edit_units_count == 0 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            let i = self.edit_units_count as usize - 1;
            self.index_entries[i].slice_offset =
                (self.body_offset - self.index_entries[i].offset) as u32;
        }

        self.write_klv_fill(w);
        w.write(&self.streams[si].track_essence_element_key); // write key
        if self.is_d10() && ctx.streams[si].codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
            self.write_d10_audio_packet(w, &ctx.streams[si], pkt);
        } else {
            Self::klv_encode_ber4_length(w, pkt.size() as i32); // write length
            w.write(pkt.data());
            self.body_offset +=
                16 + 4 + pkt.size() as u64 + u64::from(klv_fill_size(16 + 4 + pkt.size() as u64));
        }
        Ok(())
    }

    fn write_random_index_pack(&mut self, w: &mut MxfIo) {
        let pos = w.tell();

        w.write(&FF_MXF_RANDOM_INDEX_PACK_KEY);
        Self::klv_encode_ber_length(
            w,
            (28 + 12 * self.body_partition_offset.len() as i64) as u64,
        );

        if self.edit_unit_byte_count != 0 && !self.is_opatom() {
            w.wb32(1); // BodySID of header partition
        } else {
            w.wb32(0);
        }
        w.wb64(0); // offset of header partition

        for i in 0..self.body_partition_offset.len() {
            w.wb32(1); // BodySID
            w.wb64(self.body_partition_offset[i]);
        }

        w.wb32(0); // BodySID of footer partition
        w.wb64(self.footer_partition_offset as u64);

        let rip_len = (w.tell() - pos + 4) as u32;
        w.wb32(rip_len);
    }

    fn write_footer(&mut self, ctx: &AVFormatContext, w: &mut MxfIo) -> Result<(), i32> {
        if !self.header_written || (self.is_opatom() && self.body_partition_offset.is_empty()) {
            // Reason could be invalid options / unsupported codec / out of memory.
            return Err(rustmpeg_util::error::AVERROR_UNKNOWN);
        }

        self.duration =
            (self.last_indexed_edit_unit as u64).wrapping_add(u64::from(self.edit_units_count));

        self.write_klv_fill(w);
        self.footer_partition_offset = w.tell();
        if self.edit_unit_byte_count != 0 && !self.is_opatom() {
            // No need to repeat the index.
            self.write_partition(ctx, w, 0, 0, Some(FOOTER_PARTITION_KEY), false)?;
        } else {
            self.write_partition(ctx, w, 0, 2, Some(FOOTER_PARTITION_KEY), false)?;
            self.write_klv_fill(w);
            self.write_index_table_segment(w)?;
        }

        self.write_klv_fill(w);
        self.write_random_index_pack(w);

        // The seekable rewrite (`s->pb->seekable & AVIO_SEEKABLE_NORMAL`),
        // recorded as patches for patch_header.
        if self.is_opatom() {
            // Rewrite body partition to update lengths.
            w.seek(self.body_partition_offset[0] as i64, 0);
            self.write_opatom_body_partition(ctx, w)?;
        }

        w.seek(0, 0);
        if self.edit_unit_byte_count != 0 && !self.is_opatom() {
            self.write_partition(ctx, w, 1, 2, Some(HEADER_CLOSED_PARTITION_KEY), true)?;
            self.write_klv_fill(w);
            self.write_index_table_segment(w)?;
        } else {
            self.write_partition(ctx, w, 0, 0, Some(HEADER_CLOSED_PARTITION_KEY), true)?;
        }
        // Update footer partition offset in every body partition.
        for i in 0..self.body_partition_offset.len() {
            w.seek(self.body_partition_offset[i] as i64 + 44, 0);
            w.wb64(self.footer_partition_offset as u64);
        }
        Ok(())
    }

    // -- IO plumbing -----------------------------------------------------

    fn with_io<T>(
        &mut self,
        io: &mut dyn AvioWrite,
        f: impl FnOnce(&mut Self, &mut MxfIo) -> Result<T, i32>,
    ) -> Result<T, i32> {
        let mut mio = MxfIo::new(io, std::mem::take(&mut self.patches));
        let r = f(self, &mut mio);
        self.patches = std::mem::take(&mut mio.patches);
        match r {
            Ok(v) if mio.error == 0 => Ok(v),
            Ok(_) => Err(mio.error),
            Err(e) => Err(e),
        }
    }

    // -- public entry points --------------------------------------------

    /// `mxf_init` (the muxer's `.init` callback, run by
    /// `avformat_write_header`). Upstream has no `write_header` callback, so
    /// no bytes are written here.
    pub fn write_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.signal_standard = self.options.signal_standard;
        self.store_user_comments = self.options.store_user_comments;
        self.channel_count = if self.is_d10() {
            self.options.d10_channel_count
        } else {
            0
        };
        self.audio_edit_rate = self.options.mxf_audio_edit_rate;
        self.interleaver.init(ctx.streams.len());
        self.init(ctx)
    }

    /// `av_interleaved_write_frame` + `mxf_write_packet` for one packet.
    pub fn write_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let mut pkt = pkt.clone();
        {
            let sc = &mut self.streams[pkt.stream_index as usize];
            pkt.pts = sc.pkt_cnt;
            pkt.dts = sc.pkt_cnt;
            sc.pkt_cnt += 1;
        }
        let orders: Vec<i32> = self.streams.iter().map(|s| s.order).collect();
        self.interleaver.add(pkt, &orders)?;

        let nb_streams = ctx.streams.len();
        self.with_io(io, |this, w| {
            while let Some(out) = this.interleaver.get(nb_streams, false) {
                this.write_packet_inner(ctx, w, &out)?;
            }
            Ok(())
        })
    }

    /// `av_write_trailer` interleaver flush + `mxf_write_footer`.
    pub fn write_trailer_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let nb_streams = ctx.streams.len();
        self.with_io(io, |this, w| {
            while let Some(out) = this.interleaver.get(nb_streams, true) {
                this.write_packet_inner(ctx, w, &out)?;
            }
            Ok(())
        })?;
        self.with_io(io, |this, w| this.write_footer(ctx, w))
    }

    /// Replay the recorded seek-back writes on the finished output buffer.
    /// This is the write-only-IO replacement for the `avio_seek` calls in
    /// `mxf_write_footer` / `mxf_update_klv_size` / `mxf_write_partition`.
    pub fn patch_header(&mut self, _ctx: &mut AVFormatContext, buf: &mut [u8]) -> Result<(), i32> {
        for p in &self.patches {
            let off = usize::try_from(p.offset).map_err(|_| -22)?;
            let end = off.checked_add(p.data.len()).ok_or(-22)?;
            if end > buf.len() {
                return Err(-22);
            }
            buf[off..end].copy_from_slice(&p.data);
        }
        Ok(())
    }
}

impl OutputFormat for MxfMuxer {
    fn name(&self) -> &'static str {
        MxfMuxer::name(self)
    }

    fn long_name(&self) -> &'static str {
        match self.variant {
            MxfVariant::Mxf => "MXF (Material eXchange Format)",
            MxfVariant::OpAtom => "MXF (Material eXchange Format) Operational Pattern Atom",
            MxfVariant::D10 => "MXF (Material eXchange Format) D-10 Mapping",
        }
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_header_impl(ctx, io)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.write_packet_impl(ctx, io, pkt)
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_trailer_impl(ctx, io)
    }
}

// ---------------------------------------------------------------------------
// Remaining constants and helpers
// ---------------------------------------------------------------------------

const SYSTEM_METADATA_PACK_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x04, 0x01, 0x01, 0x00,
];
const SYSTEM_METADATA_PACKAGE_SET_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x43, 0x01, 0x01, 0x0D, 0x01, 0x03, 0x01, 0x04, 0x01, 0x02, 0x01,
];
const SMPTE_12M_TIMECODE_TRACK_DATA_UL: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00,
];
const MXF_S436M_ANC_DESCRIPTOR_KEY: Uid = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, 0x5c, 0x00,
];
const MXF_MPEGVIDEO_DESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, 0x51, 0x00,
];
const MXF_WAV_DESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, 0x48, 0x00,
];
const MXF_AES3_DESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, 0x47, 0x00,
];
const MXF_CDCI_DESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x28, 0x00,
];
const MXF_GENERIC_SOUND_DESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x42, 0x00,
];
const MXF_AVC_SUBDESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, 0x6E, 0x00,
];
const MXF_FFV1_SUBDESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, 0x81, 0x03,
];
const MXF_JPEG2000_SUBDESCRIPTOR_KEY: Uid = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x5A, 0x00,
];

/// `DESCRIPTOR_COUNT`.
fn descriptor_count(essence_container_count: i32) -> i32 {
    if essence_container_count > 1 {
        essence_container_count + 1
    } else {
        essence_container_count
    }
}

/// `klv_fill_size`.
#[must_use]
pub fn klv_fill_size(size: u64) -> u32 {
    let pad = KAG_SIZE - (size & u64::from(KAG_SIZE - 1)) as u32;
    if pad < 20 {
        // smallest fill item possible
        pad + KAG_SIZE
    } else {
        pad & (KAG_SIZE - 1)
    }
}

/// `mxf_check_frame_offset`.
fn mxf_check_frame_offset(offset: i32) -> Result<(), i32> {
    if (-128..=127).contains(&offset) {
        return Ok(());
    }
    Err(rustmpeg_util::AVERROR_PATCHWELCOME)
}

fn picture_descriptor_key_uid(key: PictureDescriptorKey) -> &'static Uid {
    match key {
        PictureDescriptorKey::Cdci => &MXF_CDCI_DESCRIPTOR_KEY,
        PictureDescriptorKey::MpegVideo => &MXF_MPEGVIDEO_DESCRIPTOR_KEY,
        PictureDescriptorKey::Rgba => &MXF_RGBA_DESCRIPTOR_KEY,
    }
}

fn pix_desc_or_default(fmt: i32) -> rustmpeg_util::PixDesc {
    use rustmpeg_util::pixdesc_data::CompDesc;
    av_pix_fmt_desc_get(fmt)
        .copied()
        .unwrap_or(rustmpeg_util::PixDesc {
            fmt,
            name: "none",
            log2_chroma_w: 0,
            log2_chroma_h: 0,
            flags: 0,
            max_step: [0; 4],
            max_step_comp: [0; 4],
            nb_components: 0,
            comp: [CompDesc {
                plane: 0,
                step: 0,
                offset: 0,
                shift: 0,
                depth: 8,
            }; 4],
        })
}

/// `choose_chroma_location`.
fn choose_chroma_location(st: &AVStream, pix_desc: &rustmpeg_util::PixDesc) -> i32 {
    use rustmpeg_codec_core::codec_par::color::*;
    let par = &st.codecpar;
    if par.chroma_location != CHROMA_LOC_UNSPECIFIED {
        return par.chroma_location;
    }
    if pix_desc.log2_chroma_h == 0 {
        return CHROMA_LOC_TOPLEFT;
    } else if pix_desc.log2_chroma_w == 1 && pix_desc.log2_chroma_h == 1 {
        if par.field_order == field_order::UNKNOWN || par.field_order == field_order::PROGRESSIVE {
            match par.codec_id {
                AV_CODEC_ID_MJPEG | AV_CODEC_ID_MPEG1VIDEO => return CHROMA_LOC_CENTER,
                _ => {}
            }
        }
        if par.field_order == field_order::UNKNOWN || par.field_order != field_order::PROGRESSIVE {
            match par.codec_id {
                AV_CODEC_ID_MPEG2VIDEO => return CHROMA_LOC_LEFT,
                _ => {}
            }
        }
    }
    CHROMA_LOC_UNSPECIFIED
}

/// `avpriv_set_pts_info` (libavformat/utils.c).
fn avpriv_set_pts_info(st: &mut AVStream, pts_num: i32, pts_den: i32) {
    if pts_num <= 0 || pts_den <= 0 {
        return;
    }
    let (num, den, _) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational::new(num, den);
}

/// `av_timecode_init_from_string` (libavutil/timecode.c).
fn av_timecode_init_from_string(rate: AVRational, s: &str) -> Result<AVTimecode, i32> {
    // sscanf(str, "%d:%d:%d%c%d", &hh, &mm, &ss, &c, &ff) == 5
    let mut parts = s.splitn(3, ':');
    let hh: i32 = parts
        .next()
        .and_then(|p| p.parse().ok())
        .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
    let mm: i32 = parts
        .next()
        .and_then(|p| p.parse().ok())
        .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
    let rest = parts.next().ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
    // rest = "ss<sep>ff" where sep is ':' ';' or '.'
    let sep_pos = rest
        .find(|c: char| !c.is_ascii_digit())
        .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
    let ss: i32 = rest[..sep_pos]
        .parse()
        .map_err(|_| rustmpeg_util::AVERROR_INVALIDDATA)?;
    let sep = rest.as_bytes()[sep_pos];
    let ff: i32 = rest[sep_pos + 1..]
        .parse()
        .map_err(|_| rustmpeg_util::AVERROR_INVALIDDATA)?;
    let flags = if sep != b':' {
        AV_TIMECODE_FLAG_DROPFRAME
    } else {
        0
    };
    av_timecode_init_from_components(rate, flags, hh, mm, ss, ff)
}

/// `av_timecode_init_from_components` (libavutil/timecode.c).
fn av_timecode_init_from_components(
    rate: AVRational,
    flags: i32,
    hh: i32,
    mm: i32,
    ss: i32,
    ff: i32,
) -> Result<AVTimecode, i32> {
    let tc = crate::timecode::av_timecode_init(rate, flags, 0)?;
    let fps = tc.fps as i64;
    let s = i64::from(hh) * 3600 + i64::from(mm) * 60 + i64::from(ss);
    let s = s.checked_mul(fps).ok_or(-22)?;
    let s = s.checked_add(i64::from(ff)).ok_or(-22)?;
    let mut start = s as i32;
    if flags & AV_TIMECODE_FLAG_DROPFRAME != 0 {
        let tmins = 60 * hh + mm;
        start -= (tc.fps as i32 / 30 * 2) * (tmins - tmins / 10);
    }
    Ok(AVTimecode { start, ..tc })
}

/// `av_timecode_get_smpte_from_framenum` + `av_timecode_get_smpte`.
fn av_timecode_get_smpte_from_framenum(tc: &AVTimecode, framenum: i32) -> u32 {
    let fps = tc.fps;
    let drop = i32::from(tc.flags & AV_TIMECODE_FLAG_DROPFRAME != 0);
    let mut framenum = framenum.wrapping_add(tc.start);
    if drop != 0 {
        framenum = av_timecode_adjust_ntsc_framenum2(framenum, fps as i32);
    }
    let ff = framenum % fps as i32;
    let ss = framenum / fps as i32 % 60;
    let mm = (i64::from(framenum) / (i64::from(fps) * 60)) % 60;
    let hh = (i64::from(framenum) / (i64::from(fps) * 3600)) % 24;
    av_timecode_get_smpte(tc.rate, drop, hh as i32, mm as i32, ss, ff)
}

/// `av_timecode_get_smpte`.
fn av_timecode_get_smpte(rate: AVRational, drop: i32, hh: i32, mm: i32, ss: i32, ff: i32) -> u32 {
    let mut tc: u32 = 0;
    let mut ff = ff;
    // For SMPTE 12-M timecodes, frame count is a special case if > 30 FPS.
    let cmp = (i64::from(rate.num) * 1).cmp(&(i64::from(rate.den) * 30));
    if rate.den != 0 && cmp == std::cmp::Ordering::Greater {
        if ff % 2 == 1 {
            if rate.num * 1 == 50 * rate.den {
                tc |= 1 << 7;
            } else {
                tc |= 1 << 23;
            }
        }
        ff /= 2;
    }
    let hh = hh % 24;
    let mm = av_clip(mm, 0, 59);
    let ss = av_clip(ss, 0, 59);
    let ff = ff % 40;

    tc |= (drop as u32) << 30;
    tc |= ((ff / 10) as u32) << 28;
    tc |= ((ff % 10) as u32) << 24;
    tc |= ((ss / 10) as u32) << 20;
    tc |= ((ss % 10) as u32) << 16;
    tc |= ((mm / 10) as u32) << 12;
    tc |= ((mm % 10) as u32) << 8;
    tc |= ((hh / 10) as u32) << 4;
    tc |= (hh % 10) as u32;
    tc
}

/// `ff_parse_creation_time_metadata`: the `creation_time` metadata value in
/// microseconds since the epoch.
fn parse_creation_time_metadata(d: &Option<AVDictionary>) -> Option<i64> {
    let v = dict_str(d, "creation_time")?;
    parse_iso8601_time(v)
}

/// Minimal `av_parse_time` for ISO 8601 timestamps
/// (`YYYY-MM-DD[ T]HH:MM[:SS[.frac]][Z|+HH:MM]`), in microseconds.
fn parse_iso8601_time(s: &str) -> Option<i64> {
    let s = s.trim();
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let number = |pos: &mut usize| -> Option<i64> {
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == start {
            return None;
        }
        s[start..*pos].parse().ok()
    };
    let year = number(&mut pos)?;
    if bytes.get(pos) != Some(&b'-') {
        return None;
    }
    pos += 1;
    let month = number(&mut pos)?;
    if bytes.get(pos) != Some(&b'-') {
        return None;
    }
    pos += 1;
    let day = number(&mut pos)?;
    let mut hour = 0i64;
    let mut minute = 0i64;
    let mut sec = 0i64;
    let mut micro = 0i64;
    if pos < bytes.len() && (bytes[pos] == b'T' || bytes[pos] == b' ') {
        pos += 1;
        hour = number(&mut pos)?;
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        minute = number(&mut pos)?;
        if bytes.get(pos) == Some(&b':') {
            pos += 1;
            sec = number(&mut pos)?;
            if bytes.get(pos) == Some(&b'.') {
                pos += 1;
                let start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let frac = &s[start..pos];
                let mut v = 0i64;
                for i in 0..6 {
                    v = v * 10 + frac.as_bytes().get(i).map_or(0, |b| i64::from(b - b'0'));
                }
                micro = v;
            }
        }
    }
    let mut tz_offset = 0i64;
    if pos < bytes.len() && (bytes[pos] == b'Z' || bytes[pos] == b'z') {
        pos += 1;
    } else if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
        let sign = if bytes[pos] == b'-' { -1 } else { 1 };
        pos += 1;
        let tz_h = number(&mut pos)?;
        if bytes.get(pos) == Some(&b':') {
            pos += 1;
        }
        let tz_m = number(&mut pos)?;
        tz_offset = sign * (tz_h * 3600 + tz_m * 60);
    }
    if pos != bytes.len() {
        return None;
    }
    let secs = crate::utils::av_timegm(
        (year - 1900) as i32,
        (month - 1) as i32,
        day as i32,
        hour as i32,
        minute as i32,
        sec as i32,
    );
    Some((secs - tz_offset) * 1_000_000 + micro)
}

/// `mxf_parse_timestamp`: year(16),month(8),day(8),hour(8),minutes(8),
/// msec/4(8) in a big-endian 64-bit word.
fn mxf_parse_timestamp(timestamp64: i64) -> u64 {
    let seconds = timestamp64.div_euclid(1_000_000);
    let days = seconds.div_euclid(86_400);
    let secs_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = days_to_civil(days);
    let hour = secs_of_day / 3600;
    let min = secs_of_day / 60 % 60;
    let sec = secs_of_day % 60;
    ((year as u64) << 48)
        | ((month as u64) << 40)
        | ((day as u64) << 32)
        | ((hour as u64) << 24)
        | ((min as u64) << 16)
        | ((sec as u64) << 8)
        | ((timestamp64.rem_euclid(1_000_000) / 4000) as u64)
}

/// `days_from_civil` inverse (proleptic Gregorian), as in libavutil/time_internal
/// / gmtime: days since 1970-01-01 -> (year, month, day).
fn days_to_civil(z_in: i64) -> (i64, i64, i64) {
    let z = z_in + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso8601_parsing() {
        let expected = crate::utils::av_timegm(120, 0, 2, 3, 4, 5); // 2020-01-02 03:04:05 UTC
        assert_eq!(
            parse_iso8601_time("2020-01-02T03:04:05Z"),
            Some(expected * 1_000_000)
        );
        assert_eq!(
            parse_iso8601_time("2020-01-02 03:04:05"),
            Some(expected * 1_000_000)
        );
        assert_eq!(
            parse_iso8601_time("2020-01-02T03:04:05.500Z"),
            Some(expected * 1_000_000 + 500_000)
        );
        // +02:00 is two hours before UTC.
        assert_eq!(
            parse_iso8601_time("2020-01-02T03:04:05+02:00"),
            Some((expected - 7200) * 1_000_000)
        );
        assert_eq!(parse_iso8601_time("not a date"), None);
        assert_eq!(parse_iso8601_time("2020-01-02T03:04:05Z junk"), None);
    }

    #[test]
    fn timestamp_packing() {
        // 1970-01-01 00:00:00, msec/4 = 0
        assert_eq!(mxf_parse_timestamp(0), (1970 << 48) | (1 << 40) | (1 << 32));
        // one second later
        assert_eq!(
            mxf_parse_timestamp(1_000_000),
            (1970 << 48) | (1 << 40) | (1 << 32) | (1 << 8)
        );
        // 2020-01-02 03:04:05.999 -> msec/4 = 249
        let us = crate::utils::av_timegm(120, 0, 2, 3, 4, 5) * 1_000_000 + 999_000;
        let v = mxf_parse_timestamp(us);
        assert_eq!(v >> 48, 2020);
        assert_eq!((v >> 40) & 0xff, 1);
        assert_eq!((v >> 32) & 0xff, 2);
        assert_eq!((v >> 24) & 0xff, 3);
        assert_eq!((v >> 16) & 0xff, 4);
        assert_eq!((v >> 8) & 0xff, 5);
        assert_eq!(v & 0xff, 249);
    }

    #[test]
    fn smpte_timecode_encoding() {
        let tc = crate::timecode::av_timecode_init(AVRational::new(25, 1), 0, 0).unwrap();
        assert_eq!(av_timecode_get_smpte_from_framenum(&tc, 0), 0);
        // frame 1: ff%10 = 1 in the units-of-frames nibble
        assert_eq!(av_timecode_get_smpte_from_framenum(&tc, 1), 1 << 24);
        // 25 frames = 1 second
        assert_eq!(av_timecode_get_smpte_from_framenum(&tc, 25), 1 << 16);
        // 1 minute
        assert_eq!(av_timecode_get_smpte_from_framenum(&tc, 25 * 60), 1 << 8);
        // 1 hour: the hours units nibble
        assert_eq!(av_timecode_get_smpte_from_framenum(&tc, 25 * 3600), 1);
        // 10 hours: the hours tens nibble
        assert_eq!(
            av_timecode_get_smpte_from_framenum(&tc, 25 * 3600 * 10),
            1 << 4
        );
    }

    #[test]
    fn timecode_from_string() {
        let tc = av_timecode_init_from_string(AVRational::new(25, 1), "01:00:00:00").unwrap();
        assert_eq!(tc.start, 25 * 3600);
        assert_eq!(tc.rate, AVRational::new(25, 1));
        let tc = av_timecode_init_from_string(AVRational::new(30000, 1001), "00:01:00;02").unwrap();
        assert_eq!(
            tc.flags & AV_TIMECODE_FLAG_DROPFRAME,
            AV_TIMECODE_FLAG_DROPFRAME
        );
        assert!(av_timecode_init_from_string(AVRational::new(25, 1), "garbage").is_err());
    }

    #[test]
    fn interleaver_round_robin() {
        let mut il = Interleaver::default();
        il.init(2);
        let orders = [0x1501_0500, 0x1601_0300];
        let mk = |stream: i32, cnt: i64| {
            let mut p = AVPacket::new(&[stream as u8]);
            p.stream_index = stream;
            p.dts = cnt;
            p
        };
        // Feed V A V A; stream 0 has the lower order so it stays first on ties.
        il.add(mk(0, 0), &orders).unwrap();
        il.add(mk(1, 0), &orders).unwrap();
        il.add(mk(0, 1), &orders).unwrap();
        il.add(mk(1, 1), &orders).unwrap();
        let mut out = Vec::new();
        while let Some(p) = il.get(2, false) {
            out.push((p.stream_index, p.dts));
        }
        // Without flush the last incomplete edit unit stays queued.
        assert_eq!(out, vec![(0, 0), (1, 0), (0, 1)]);
        while let Some(p) = il.get(2, true) {
            out.push((p.stream_index, p.dts));
        }
        assert_eq!(out, vec![(0, 0), (1, 0), (0, 1), (1, 1)]);
    }

    #[test]
    fn interleaver_flush_purges_incomplete_edit_unit() {
        let mut il = Interleaver::default();
        il.init(2);
        let orders = [1, 2];
        let mk = |stream: i32, cnt: i64| {
            let mut p = AVPacket::new(&[0]);
            p.stream_index = stream;
            p.dts = cnt;
            p
        };
        il.add(mk(0, 0), &orders).unwrap();
        il.add(mk(0, 1), &orders).unwrap();
        // Not all streams present: nothing comes out without flush.
        assert!(il.get(2, false).is_none());
        // On flush mxf_interleave_get_packet purges the queue from the first
        // video packet onwards, so the trailing video unit is dropped.
        assert!(il.get(2, true).is_none());
        // A dangling audio packet, on the other hand, is emitted.
        let mut il = Interleaver::default();
        il.init(2);
        il.add(mk(1, 0), &orders).unwrap();
        assert_eq!(il.get(2, true).unwrap().stream_index, 1);
    }
}
