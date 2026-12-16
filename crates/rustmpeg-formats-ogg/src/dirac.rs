//! Dirac-in-Ogg mapping (`libavformat/oggparsedirac.c`) and the Dirac
//! sequence-header parser it calls (`libavcodec/dirac.c`,
//! `av_dirac_parse_sequence_header`).
//!
//! Two codecs share the mapping:
//! - `BBCD` (5-byte magic, `ff_dirac_codec`): the Ogg Dirac mapping prefixes
//!   the Dirac sequence header with 13 bytes of framing; the header parser
//!   fills width/height/pixel format/colour description/profile/level and the
//!   stream time base is `framerate.den / (2 * framerate.num)` (Dirac in Ogg
//!   always stores timestamps as if the video were interlaced, hence the
//!   factor 2).
//! - `KW-DIRAC` (8-byte magic, `ff_old_dirac_codec`): the pre-standard
//!   mapping whose header simply stores two big-endian 32-bit values as the
//!   stream time base.
//!
//! Both are `granule_is_start` codecs with a granule→timestamp callback:
//! the new granule packs `dts << 31 | pts_delta << 9 | distance` (distance
//! split across two bit ranges), the old one packs
//! `iframe << 30 | pframe`. A zero distance marks a key frame.
//!
//! The sequence-header parser is a literal port including the interleaved
//! exp-Golomb reader (`get_interleaved_ue_golomb` from `golomb.h`). The three
//! 256-entry VLC tables are the upstream `golomb_tables.c` values; they are
//! duplicated here (identical to `rustmpeg-bitstream`'s copies) so this crate
//! does not gain a dependency on the bitstream crate.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC};
use rustmpeg_codec_core::codec_par::color;
use rustmpeg_format_core::context::{AVFormatContext, AVStream};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{
    av_log2, av_reduce, av_rescale_rnd, pkt_flag, AvRounding, AVRational, AVERROR_INVALIDDATA,
};

use crate::demux::OggDemuxer;

/// `AVERROR(EINVAL)` (libavutil/error.h), returned by `init_get_bits8` for a
/// negative size and by `av_image_check_sar` for an invalid ratio.
const AVERROR_EINVAL: i32 = -22;

/// 12-bit planar YUV formats (`AV_PIX_FMT_YUV420P12` etc., native-endian
/// aliases on a little-endian host; the repo's `pixfmt` module only exports
/// the 10-bit ones).
const AV_PIX_FMT_YUV420P12: i32 = 123;
const AV_PIX_FMT_YUV422P12: i32 = 127;
const AV_PIX_FMT_YUV444P12: i32 = 131;

/// `ff_mpeg12_frame_rate_tab` (mpeg12data.c), used by the frame-rate presets
/// 1..8 of the Dirac sequence header.
const MPEG12_FRAME_RATE_TAB: [(i32, i32); 16] = [
    (0, 0),
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
];

/// `dirac_frame_rate[]` ([DIRAC_STD] Table 10.3 values 9-10).
const DIRAC_FRAME_RATE: [AVRational; 2] = [AVRational { num: 15000, den: 1001 }, AVRational { num: 25, den: 2 }];

/// `dirac_preset_aspect_ratios[]` ([DIRAC_STD] Table 10.4).
const DIRAC_PRESET_ASPECT_RATIOS: [AVRational; 6] = [
    AVRational { num: 1, den: 1 },
    AVRational { num: 10, den: 11 },
    AVRational { num: 12, den: 11 },
    AVRational { num: 40, den: 33 },
    AVRational { num: 16, den: 11 },
    AVRational { num: 4, den: 3 },
];

/// `pixel_range_presets[]` ([DIRAC_STD] Table 10.5): (bit depth, range).
const PIXEL_RANGE_PRESETS: [(u8, i32); 4] = [
    (8, color::RANGE_JPEG),
    (8, color::RANGE_MPEG),
    (10, color::RANGE_MPEG),
    (12, color::RANGE_MPEG),
];

/// `dirac_primaries[]`.
const DIRAC_PRIMARIES: [i32; 3] = [
    color::PRIM_BT709,
    color::PRIM_SMPTE170M,
    color::PRIM_BT470BG,
];

/// `dirac_color_presets[]`: (primaries, colorspace, transfer).
const DIRAC_COLOR_PRESETS: [(i32, i32, i32); 5] = [
    (color::PRIM_BT709, color::SPC_BT709, color::TRC_BT709),
    (color::PRIM_SMPTE170M, color::SPC_BT470BG, color::TRC_BT709),
    (color::PRIM_BT470BG, color::SPC_BT470BG, color::TRC_BT709),
    (color::PRIM_BT709, color::SPC_BT709, color::TRC_BT709),
    (color::PRIM_BT709, color::SPC_BT709, color::TRC_UNSPECIFIED), // DCinema
];

/// `dirac_pix_fmt[][3]` ([DIRAC_STD] Table 10.2): indexed by
/// `[chroma_format][pixel_range_index - 2]`.
const DIRAC_PIX_FMT: [[i32; 3]; 3] = [
    [AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV444P12],
    [AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV422P12],
    [AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P12],
];

/// `dirac_source_params` defaults per base video format (Table 10.1).
struct DiracSourceParams {
    width: u32,
    height: u32,
    chroma_format: u8,
    interlaced: u8,
    top_field_first: u8,
    frame_rate_index: u8,
    aspect_ratio_index: u8,
    clean_width: u16,
    clean_height: u16,
    clean_left_offset: u16,
    clean_right_offset: u16,
    pixel_range_index: u8,
    color_spec_index: u8,
}

const fn dsp(
    width: u32,
    height: u32,
    chroma_format: u8,
    interlaced: u8,
    top_field_first: u8,
    frame_rate_index: u8,
    aspect_ratio_index: u8,
    clean_width: u16,
    clean_height: u16,
    clean_left_offset: u16,
    clean_right_offset: u16,
    pixel_range_index: u8,
    color_spec_index: u8,
) -> DiracSourceParams {
    DiracSourceParams {
        width,
        height,
        chroma_format,
        interlaced,
        top_field_first,
        frame_rate_index,
        aspect_ratio_index,
        clean_width,
        clean_height,
        clean_left_offset,
        clean_right_offset,
        pixel_range_index,
        color_spec_index,
    }
}

/// `dirac_source_parameters_defaults[]` (21 entries, in upstream order).
const DIRAC_SOURCE_PARAMETERS_DEFAULTS: [DiracSourceParams; 21] = [
    dsp(640, 480, 2, 0, 0, 1, 1, 640, 480, 0, 0, 1, 0),
    dsp(176, 120, 2, 0, 0, 9, 2, 176, 120, 0, 0, 1, 1),
    dsp(176, 144, 2, 0, 1, 10, 3, 176, 144, 0, 0, 1, 2),
    dsp(352, 240, 2, 0, 0, 9, 2, 352, 240, 0, 0, 1, 1),
    dsp(352, 288, 2, 0, 1, 10, 3, 352, 288, 0, 0, 1, 2),
    dsp(704, 480, 2, 0, 0, 9, 2, 704, 480, 0, 0, 1, 1),
    dsp(704, 576, 2, 0, 1, 10, 3, 704, 576, 0, 0, 1, 2),
    dsp(720, 480, 1, 1, 0, 4, 2, 704, 480, 8, 0, 3, 1),
    dsp(720, 576, 1, 1, 1, 3, 3, 704, 576, 8, 0, 3, 2),
    dsp(1280, 720, 1, 0, 1, 7, 1, 1280, 720, 0, 0, 3, 3),
    dsp(1280, 720, 1, 0, 1, 6, 1, 1280, 720, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 1, 1, 4, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 1, 1, 3, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 0, 1, 7, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(1920, 1080, 1, 0, 1, 6, 1, 1920, 1080, 0, 0, 3, 3),
    dsp(2048, 1080, 0, 0, 1, 2, 1, 2048, 1080, 0, 0, 4, 4),
    dsp(4096, 2160, 0, 0, 1, 2, 1, 4096, 2160, 0, 0, 4, 4),
    dsp(3840, 2160, 1, 0, 1, 7, 1, 3840, 2160, 0, 0, 3, 3),
    dsp(3840, 2160, 1, 0, 1, 6, 1, 3840, 2160, 0, 0, 3, 3),
    dsp(7680, 4320, 1, 0, 1, 7, 1, 3840, 2160, 0, 0, 3, 3),
    dsp(7680, 4320, 1, 0, 1, 6, 1, 3840, 2160, 0, 0, 3, 3),
];

/// `AVDiracSeqHeader` (fields this port observes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiracSeqHeader {
    pub width: u32,
    pub height: u32,
    pub chroma_format: u8,
    pub interlaced: u8,
    pub top_field_first: u8,
    pub frame_rate_index: u8,
    pub aspect_ratio_index: u8,
    pub clean_width: u16,
    pub clean_height: u16,
    pub clean_left_offset: u16,
    pub clean_right_offset: u16,
    pub pixel_range_index: u8,
    pub color_spec_index: u8,
    pub profile: i32,
    pub level: i32,
    pub framerate: AVRational,
    pub sample_aspect_ratio: AVRational,
    pub pix_fmt: i32,
    pub color_range: i32,
    pub color_primaries: i32,
    pub color_trc: i32,
    pub colorspace: i32,
    pub version_major: i32,
    pub version_minor: i32,
    pub bit_depth: i32,
}

impl Default for DiracSeqHeader {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            chroma_format: 0,
            interlaced: 0,
            top_field_first: 0,
            frame_rate_index: 0,
            aspect_ratio_index: 0,
            clean_width: 0,
            clean_height: 0,
            clean_left_offset: 0,
            clean_right_offset: 0,
            pixel_range_index: 0,
            color_spec_index: 0,
            profile: 0,
            level: 0,
            framerate: AVRational { num: 0, den: 0 },
            sample_aspect_ratio: AVRational { num: 0, den: 0 },
            pix_fmt: -1,
            color_range: color::RANGE_UNSPECIFIED,
            color_primaries: color::PRIM_UNSPECIFIED,
            color_trc: color::TRC_UNSPECIFIED,
            colorspace: color::SPC_UNSPECIFIED,
            version_major: 0,
            version_minor: 0,
            bit_depth: 0,
        }
    }
}

/// Big-endian bit reader with `GetBitContext` (checked mode) semantics:
/// reads past the end yield zero bits and the index clamps at
/// `size_in_bits + 8` on skip, exactly like the C reader this port follows.
struct GetBits<'a> {
    buffer: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> GetBits<'a> {
    fn new(buffer: &'a [u8]) -> Self {
        let size_in_bits = (buffer.len() as i64 * 8) as i32;
        Self {
            buffer,
            index: 0,
            size_in_bits,
            size_in_bits_plus8: size_in_bits.wrapping_add(8),
        }
    }

    fn buffer_at(&self, i: usize) -> u8 {
        self.buffer.get(i).copied().unwrap_or(0)
    }

    /// The BE 32-bit cache window at `index` (get_bits.h
    /// `UPDATE_CACHE_BE_EXT`): a 64-bit load shifted down to 32 bits.
    fn cache_be(&self) -> u32 {
        let byte_pos = (self.index >> 3) as usize;
        let shift = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= u64::from(self.buffer_at(byte_pos + k)) << (56 - 8 * k);
        }
        (v << shift >> 32) as u32
    }

    fn show_bits(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        if n == 32 {
            self.cache_be()
        } else {
            self.cache_be() >> (32 - n as u32)
        }
    }

    fn skip_bits_long(&mut self, n: i32) {
        let lo = -self.index;
        let hi = self.size_in_bits_plus8 - self.index;
        let clamped = if n < lo {
            lo
        } else if n > hi {
            hi
        } else {
            n
        };
        self.index = self.index.wrapping_add(clamped);
    }

    fn bits_left(&self) -> i32 {
        self.size_in_bits.wrapping_sub(self.index)
    }

    fn get_bits1(&mut self) -> u32 {
        let v = self.show_bits(1);
        self.skip_bits_long(1);
        v
    }
}

/// `ff_interleaved_golomb_vlc_len[]` (golomb_tables.c).
const INTERLEAVED_GOLOMB_VLC_LEN: [u8; 256] = [
    9, 9, 7, 7, 9, 9, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5,
    9, 9, 7, 7, 9, 9, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    9, 9, 7, 7, 9, 9, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5,
    9, 9, 7, 7, 9, 9, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// `ff_interleaved_ue_golomb_vlc_code[]` (golomb_tables.c).
const INTERLEAVED_UE_GOLOMB_VLC_CODE: [u8; 256] = [
    15, 16, 7, 7, 17, 18, 8, 8, 3, 3, 3, 3, 3, 3, 3, 3,
    19, 20, 9, 9, 21, 22, 10, 10, 4, 4, 4, 4, 4, 4, 4, 4,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    23, 24, 11, 11, 25, 26, 12, 12, 5, 5, 5, 5, 5, 5, 5, 5,
    27, 28, 13, 13, 29, 30, 14, 14, 6, 6, 6, 6, 6, 6, 6, 6,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `ff_interleaved_dirac_golomb_vlc_code[]` (golomb_tables.c).
const INTERLEAVED_DIRAC_GOLOMB_VLC_CODE: [i8; 256] = [
    0, 1, 0, 0, 2, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    4, 5, 2, 2, 6, 7, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    8, 9, 4, 4, 10, 11, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2,
    12, 13, 6, 6, 14, 15, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `get_interleaved_ue_golomb(gb)` (golomb.h, cached-reader branch).
fn get_interleaved_ue_golomb(gb: &mut GetBits<'_>) -> u32 {
    let mut buf = gb.show_bits(32);
    if buf & 0xAA80_0000 != 0 {
        let idx = (buf >> 24) as usize;
        gb.skip_bits_long(i32::from(INTERLEAVED_GOLOMB_VLC_LEN[idx]));
        return u32::from(INTERLEAVED_UE_GOLOMB_VLC_CODE[idx]);
    }
    let mut ret: u32 = 1;
    loop {
        let idx = (buf >> 24) as usize;
        let glen = i32::from(INTERLEAVED_GOLOMB_VLC_LEN[idx]);
        gb.skip_bits_long(glen.min(8));
        if glen != 9 {
            ret = ret.wrapping_shl(((glen - 1) >> 1) as u32);
            ret |= u32::from(INTERLEAVED_DIRAC_GOLOMB_VLC_CODE[idx] as u8);
            break;
        }
        ret = (ret << 4) | u32::from(INTERLEAVED_DIRAC_GOLOMB_VLC_CODE[idx] as u8);
        buf = gb.show_bits(32);
        if gb.bits_left() <= 0 {
            break;
        }
    }
    ret.wrapping_sub(1)
}

/// `parse_source_parameters` (dirac.c).
fn parse_source_parameters(dsh: &mut DiracSeqHeader, gb: &mut GetBits<'_>) -> Result<(), i32> {
    let mut frame_rate = AVRational { num: 0, den: 0 };
    let mut luma_depth: u32 = 8;

    if gb.get_bits1() != 0 {
        dsh.width = get_interleaved_ue_golomb(gb);
        dsh.height = get_interleaved_ue_golomb(gb);
    }

    if gb.get_bits1() != 0 {
        dsh.chroma_format = get_interleaved_ue_golomb(gb) as u8;
    }
    if u32::from(dsh.chroma_format) > 2 {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits1() != 0 {
        dsh.interlaced = get_interleaved_ue_golomb(gb) as u8;
    }
    if u32::from(dsh.interlaced) > 1 {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits1() != 0 {
        dsh.frame_rate_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.frame_rate_index) > 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dsh.frame_rate_index == 0 {
            frame_rate.num = get_interleaved_ue_golomb(gb) as i32;
            frame_rate.den = get_interleaved_ue_golomb(gb) as i32;
        }
    }
    if dsh.frame_rate_index > 0 {
        if dsh.frame_rate_index <= 8 {
            let (num, den) = MPEG12_FRAME_RATE_TAB[dsh.frame_rate_index as usize];
            frame_rate = AVRational { num, den };
        } else {
            frame_rate = DIRAC_FRAME_RATE[(dsh.frame_rate_index - 9) as usize];
        }
    }
    dsh.framerate = frame_rate;

    if gb.get_bits1() != 0 {
        dsh.aspect_ratio_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.aspect_ratio_index) > 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dsh.aspect_ratio_index == 0 {
            dsh.sample_aspect_ratio.num = get_interleaved_ue_golomb(gb) as i32;
            dsh.sample_aspect_ratio.den = get_interleaved_ue_golomb(gb) as i32;
        }
    }
    if dsh.aspect_ratio_index > 0 {
        dsh.sample_aspect_ratio = DIRAC_PRESET_ASPECT_RATIOS[(dsh.aspect_ratio_index - 1) as usize];
    }

    if gb.get_bits1() != 0 {
        dsh.clean_width = get_interleaved_ue_golomb(gb) as u16;
        dsh.clean_height = get_interleaved_ue_golomb(gb) as u16;
        dsh.clean_left_offset = get_interleaved_ue_golomb(gb) as u16;
        dsh.clean_right_offset = get_interleaved_ue_golomb(gb) as u16;
    }

    if gb.get_bits1() != 0 {
        dsh.pixel_range_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.pixel_range_index) > 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dsh.pixel_range_index == 0 {
            let luma_offset = get_interleaved_ue_golomb(gb);
            luma_depth = (av_log2(get_interleaved_ue_golomb(gb)) + 1) as u32;
            let _chroma_offset = get_interleaved_ue_golomb(gb);
            let _chroma_excursion = get_interleaved_ue_golomb(gb);
            dsh.color_range = if luma_offset != 0 {
                color::RANGE_MPEG
            } else {
                color::RANGE_JPEG
            };
        }
    }
    if dsh.pixel_range_index > 0 {
        let idx = (dsh.pixel_range_index - 1) as usize;
        luma_depth = u32::from(PIXEL_RANGE_PRESETS[idx].0);
        dsh.color_range = PIXEL_RANGE_PRESETS[idx].1;
    }

    dsh.bit_depth = luma_depth as i32;

    // Full range 8 bits uses the same pix_fmts as limited range 8 bits.
    if dsh.pixel_range_index == 1 {
        dsh.pixel_range_index += 1;
    }

    if u32::from(dsh.pixel_range_index) < 2 {
        return Err(AVERROR_INVALIDDATA);
    }

    dsh.pix_fmt = DIRAC_PIX_FMT[dsh.chroma_format as usize][(dsh.pixel_range_index - 2) as usize];
    // Chroma subsampling (1 << shift) per plane for the format's chroma
    // sampling: 4:2:0 -> (1,1), 4:2:2 -> (1,0), 4:4:4 -> (0,0).
    let chroma_subsampling = match dsh.chroma_format {
        2 => (1u32, 1u32),
        1 => (1, 0),
        _ => (0, 0),
    };
    if dsh.width % (1 << chroma_subsampling.0) != 0
        || dsh.height % (1 << chroma_subsampling.1) != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits1() != 0 {
        dsh.color_spec_index = get_interleaved_ue_golomb(gb) as u8;
        if u32::from(dsh.color_spec_index) > 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let idx = dsh.color_spec_index as usize;
        dsh.color_primaries = DIRAC_COLOR_PRESETS[idx].0;
        dsh.colorspace = DIRAC_COLOR_PRESETS[idx].1;
        dsh.color_trc = DIRAC_COLOR_PRESETS[idx].2;

        if dsh.color_spec_index == 0 {
            if gb.get_bits1() != 0 {
                let i = get_interleaved_ue_golomb(gb) as usize;
                if i < 3 {
                    dsh.color_primaries = DIRAC_PRIMARIES[i];
                }
            }
            if gb.get_bits1() != 0 {
                let i = get_interleaved_ue_golomb(gb);
                if i == 0 {
                    dsh.colorspace = color::SPC_BT709;
                } else if i == 1 {
                    dsh.colorspace = color::SPC_BT470BG;
                }
            }
            if gb.get_bits1() != 0 && get_interleaved_ue_golomb(gb) == 0 {
                dsh.color_trc = color::TRC_BT709;
            }
        }
    } else {
        let idx = dsh.color_spec_index as usize;
        dsh.color_primaries = DIRAC_COLOR_PRESETS[idx].0;
        dsh.colorspace = DIRAC_COLOR_PRESETS[idx].1;
        dsh.color_trc = DIRAC_COLOR_PRESETS[idx].2;
    }

    Ok(())
}

/// `av_dirac_parse_sequence_header` (libavcodec/dirac.c).
///
/// # Errors
///
/// `AVERROR(EINVAL)` for an over-long buffer, `AVERROR_INVALIDDATA` for an
/// unsupported base video format, chroma format, scan format, frame rate,
/// aspect ratio, pixel range, colour specification, non-square-pixel
/// chroma-subsampled dimensions or a non-zero picture coding mode.
pub fn parse_sequence_header(buf: &[u8]) -> Result<DiracSeqHeader, i32> {
    // init_get_bits8 rejects byte_size < 0 or > INT_MAX / 8.
    if buf.len() > (i32::MAX / 8) as usize {
        return Err(AVERROR_EINVAL);
    }
    let mut gb = GetBits::new(buf);
    let mut dsh = DiracSeqHeader::default();

    dsh.version_major = get_interleaved_ue_golomb(&mut gb) as i32;
    dsh.version_minor = get_interleaved_ue_golomb(&mut gb) as i32;
    dsh.profile = get_interleaved_ue_golomb(&mut gb) as i32;
    dsh.level = get_interleaved_ue_golomb(&mut gb) as i32;
    let video_format = get_interleaved_ue_golomb(&mut gb);
    if video_format > 20 {
        return Err(AVERROR_INVALIDDATA);
    }

    {
        let def = &DIRAC_SOURCE_PARAMETERS_DEFAULTS[video_format as usize];
        dsh.width = def.width;
        dsh.height = def.height;
        dsh.chroma_format = def.chroma_format;
        dsh.interlaced = def.interlaced;
        dsh.top_field_first = def.top_field_first;
        dsh.frame_rate_index = def.frame_rate_index;
        dsh.aspect_ratio_index = def.aspect_ratio_index;
        dsh.clean_width = def.clean_width;
        dsh.clean_height = def.clean_height;
        dsh.clean_left_offset = def.clean_left_offset;
        dsh.clean_right_offset = def.clean_right_offset;
        dsh.pixel_range_index = def.pixel_range_index;
        dsh.color_spec_index = def.color_spec_index;
    }

    parse_source_parameters(&mut dsh, &mut gb)?;

    // picture_coding_mode: 0 for fields, 1 for frames (only fields supported).
    let picture_coding_mode = get_interleaved_ue_golomb(&mut gb);
    if picture_coding_mode != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(dsh)
}

/// `avpriv_set_pts_info(st, 64, pts_num, pts_den)`.
fn set_pts_info(st: &mut AVStream, pts_num: u32, pts_den: u32) {
    let (num, den, _exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational { num, den };
}

/// `av_image_check_sar(w, h, sar)` (libavutil/imgutils.c).
fn av_image_check_sar(w: u32, h: u32, sar: AVRational) -> i32 {
    if sar.den <= 0 || sar.num < 0 {
        return AVERROR_EINVAL;
    }
    if sar.num == 0 || sar.num == sar.den {
        return 0;
    }
    let scaled_dim = if sar.num < sar.den {
        av_rescale_rnd(i64::from(w), i64::from(sar.num), i64::from(sar.den), AvRounding::Zero)
    } else {
        av_rescale_rnd(i64::from(h), i64::from(sar.den), i64::from(sar.num), AvRounding::Zero)
    };
    if scaled_dim > 0 {
        0
    } else {
        AVERROR_EINVAL
    }
}

/// `dirac_header` (`ogg_codec.header` for `BBCD`).
pub fn dirac_header(d: &mut OggDemuxer, ctx: &mut AVFormatContext, idx: usize) -> Result<i32, i32> {
    // Already parsed the header.
    if ctx.streams[idx].codecpar.codec_id == AV_CODEC_ID_DIRAC {
        return Ok(0);
    }
    let os = &d.streams[idx];
    // (os->psize - 13) is passed as size_t; a short packet becomes a huge
    // size and init_get_bits8 fails with AVERROR(EINVAL).
    if os.psize < 13 {
        return Err(AVERROR_EINVAL);
    }
    let buf = &os.buf[os.pstart + 13..os.pstart + os.psize];
    let dsh = parse_sequence_header(buf)?;

    let st = &mut ctx.streams[idx];
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_DIRAC;
    st.codecpar.width = dsh.width as i32;
    st.codecpar.height = dsh.height as i32;
    st.codecpar.format = dsh.pix_fmt;
    st.codecpar.color_range = dsh.color_range;
    st.codecpar.color_trc = dsh.color_trc;
    st.codecpar.color_primaries = dsh.color_primaries;
    st.codecpar.color_space = dsh.colorspace;
    st.codecpar.profile = dsh.profile;
    st.codecpar.level = dsh.level;
    if av_image_check_sar(dsh.width, dsh.height, dsh.sample_aspect_ratio) >= 0 {
        st.sample_aspect_ratio = dsh.sample_aspect_ratio;
    }
    // Dirac in Ogg always stores timestamps as though the video were
    // interlaced: tb = framerate.den / (2 * framerate.num).
    set_pts_info(
        st,
        dsh.framerate.den as u32,
        (2i32.wrapping_mul(dsh.framerate.num)) as u32,
    );
    Ok(1)
}

/// `dirac_gptopts` (`ogg_codec.gptopts` for `BBCD`).
///
/// The granule is signed here (only for Dirac): `dist` is split across two
/// bit ranges, `dts` is the top 33 bits and `pts = dts + pts_delta`.
pub fn dirac_gptopts(
    d: &mut OggDemuxer,
    _ctx: &mut AVFormatContext,
    idx: usize,
    granule: u64,
    dts_out: Option<&mut i64>,
) -> u64 {
    let gp = granule as i64;
    let dist = (((gp >> 14) & 0xff00) | (gp & 0xff)) as u32;
    let dts = gp >> 31;
    let pts = dts.wrapping_add((gp >> 9) & 0x1fff);

    if dist == 0 {
        d.streams[idx].pflags |= pkt_flag::KEY;
    }
    if let Some(out) = dts_out {
        *out = dts;
    }
    pts as u64
}

/// `old_dirac_header` (`ogg_codec.header` for `KW-DIRAC`).
pub fn old_dirac_header(d: &mut OggDemuxer, ctx: &mut AVFormatContext, idx: usize) -> Result<i32, i32> {
    let os = &d.streams[idx];
    let first = os.buf.get(os.pstart).copied().unwrap_or(0);
    if first != b'K' {
        return Ok(0);
    }
    let read_be32 = |off: usize| -> u32 {
        let at = |i: usize| os.buf.get(i).copied().unwrap_or(0);
        let b = os.pstart + off;
        u32::from_be_bytes([at(b), at(b + 1), at(b + 2), at(b + 3)])
    };
    let st = &mut ctx.streams[idx];
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_DIRAC;
    set_pts_info(st, read_be32(12), read_be32(8));
    Ok(1)
}

/// `old_dirac_gptopts` (`ogg_codec.gptopts` for `KW-DIRAC`).
pub fn old_dirac_gptopts(
    d: &mut OggDemuxer,
    _ctx: &mut AVFormatContext,
    idx: usize,
    gp: u64,
    _dts_out: Option<&mut i64>,
) -> u64 {
    let iframe = gp >> 30;
    let pframe = gp & 0x3fff_ffff;

    if pframe == 0 {
        d.streams[idx].pflags |= pkt_flag::KEY;
    }
    iframe.wrapping_add(pframe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::OggStream;

    /// Minimal MSB-first bit writer used to build sequence headers.
    struct BitWriter {
        bits: Vec<u8>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn put_bit(&mut self, bit: u32) {
            self.bits.push(bit as u8);
        }

        fn put_bits(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                self.put_bit((value >> i) & 1);
            }
        }

        /// Interleaved exp-Golomb, the inverse of the decoder above:
        /// binary digits of value+1, each preceded by a continuation 0,
        /// closed by a terminating 1 (MSB first).
        fn put_interleaved_ue(&mut self, value: u32) {
            let code = value + 1;
            let bits = 32 - code.leading_zeros();
            for i in (0..bits - 1).rev() {
                self.put_bit(0);
                self.put_bit((code >> i) & 1);
            }
            self.put_bit(1);
        }

        fn put_bits1(&mut self, bit: u32) {
            self.put_bit(bit);
        }

        fn bytes(&self) -> Vec<u8> {
            let mut out = vec![0u8; self.bits.len().div_ceil(8)];
            for (i, &b) in self.bits.iter().enumerate() {
                out[i >> 3] |= b << (7 - (i & 7));
            }
            out
        }
    }

    fn demux_with_packet(pkt: &[u8]) -> (OggDemuxer, AVFormatContext) {
        let mut d = OggDemuxer::new();
        let mut os = OggStream::new(0);
        os.buf = pkt.to_vec();
        os.buf.resize(pkt.len() + 64, 0);
        os.pstart = 0;
        os.psize = pkt.len();
        d.streams.push(os);
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        (d, ctx)
    }

    /// A complete sequence header with custom dimensions 640x480, 4:2:0,
    /// progressive, 25 fps, 1:1 sar, default range/colour, frames.
    fn sequence_header_bits() -> BitWriter {
        let mut w = BitWriter::new();
        w.put_interleaved_ue(2); // version major
        w.put_interleaved_ue(0); // version minor
        w.put_interleaved_ue(0); // profile
        w.put_interleaved_ue(0); // level
        w.put_interleaved_ue(0); // base video format 0 = 640x480
        w.put_bits1(1); // custom dimensions
        w.put_interleaved_ue(640);
        w.put_interleaved_ue(480);
        w.put_bits1(1); // custom chroma
        w.put_interleaved_ue(2); // 4:2:0
        w.put_bits1(1); // custom scan
        w.put_interleaved_ue(0); // progressive
        w.put_bits1(1); // custom frame rate
        w.put_interleaved_ue(1); // index 1 -> 24000/1001
        w.put_bits1(1); // custom aspect
        w.put_interleaved_ue(1); // preset 1 = 1/1
        w.put_bits1(0); // no custom clean area
        w.put_bits1(1); // custom signal range
        w.put_interleaved_ue(3); // preset index 2 (10-bit MPEG)
        w.put_bits1(1); // custom colour spec
        w.put_interleaved_ue(0); // index 0: custom fields follow
        w.put_bits1(0); // no custom primaries
        w.put_bits1(0); // no custom matrix
        w.put_bits1(0); // no custom transfer
        w.put_interleaved_ue(0); // picture coding mode: frames
        w
    }

    #[test]
    fn real_vc2_sequence_header() {
        // Sequence header payload of a VC-2 stream produced by FFmpeg 9.1's
        // vc2 encoder (testsrc2 176x144 at 25 fps, -strict -2): the 11 bytes
        // after the 13-byte parse-info header. ffprobe reports
        // 176x144 yuv420p at 25 fps for the same stream.
        let payload = [
            0x70, 0x87, 0x14, 0x06, 0x08, 0x0e, 0xfd, 0x12, 0x72, 0x57, 0xff,
        ];
        let h = parse_sequence_header(&payload).unwrap();
        assert_eq!(h.version_major, 2);
        assert_eq!(h.version_minor, 0);
        assert_eq!(h.profile, 3);
        assert_eq!(h.level, 3);
        assert_eq!(h.width, 176);
        assert_eq!(h.height, 144);
        assert_eq!(h.chroma_format, 2);
        assert_eq!(h.interlaced, 0);
        assert_eq!(h.framerate, AVRational { num: 25, den: 1 });
        // The vc2 encoder writes the context's default 1:1 SAR.
        assert_eq!(h.sample_aspect_ratio, AVRational { num: 1, den: 1 });
        assert_eq!(h.pix_fmt, AV_PIX_FMT_YUV420P);
        assert_eq!(h.color_range, color::RANGE_MPEG);
        assert_eq!(h.bit_depth, 8);
    }

    #[test]
    fn sequence_header_parses_custom_fields() {
        let bytes = sequence_header_bits().bytes();
        let h = parse_sequence_header(&bytes).unwrap();
        assert_eq!(h.version_major, 2);
        assert_eq!(h.width, 640);
        assert_eq!(h.height, 480);
        assert_eq!(h.chroma_format, 2);
        assert_eq!(h.interlaced, 0);
        assert_eq!(h.framerate, AVRational { num: 24000, den: 1001 });
        assert_eq!(h.sample_aspect_ratio, AVRational { num: 1, den: 1 });
        assert_eq!(h.pix_fmt, AV_PIX_FMT_YUV420P10LE);
        assert_eq!(h.color_range, color::RANGE_MPEG);
        assert_eq!(h.bit_depth, 10);
        assert_eq!(h.profile, 0);
    }

    #[test]
    fn sequence_header_rejects_bad_video_format() {
        let mut w = BitWriter::new();
        w.put_interleaved_ue(2);
        w.put_interleaved_ue(0);
        w.put_interleaved_ue(0);
        w.put_interleaved_ue(0);
        w.put_interleaved_ue(21); // > 20
        assert_eq!(parse_sequence_header(&w.bytes()), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn sequence_header_rejects_field_coding() {
        let mut m = BitWriter::new();
        m.put_interleaved_ue(2);
        m.put_interleaved_ue(0);
        m.put_interleaved_ue(0);
        m.put_interleaved_ue(0);
        m.put_interleaved_ue(0);
        m.put_bits1(0); // no custom dimensions
        m.put_bits1(0); // no custom chroma
        m.put_bits1(0); // no custom scan
        m.put_bits1(0); // no custom frame rate
        m.put_bits1(0); // no custom aspect
        m.put_bits1(0); // no custom clean area
        m.put_bits1(0); // no custom signal range
        m.put_bits1(0); // no custom colour spec
        m.put_interleaved_ue(1); // picture coding mode 1 -> fields
        assert_eq!(parse_sequence_header(&m.bytes()), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn header_sets_codecpar_from_sequence_header() {
        let mut pkt = vec![0u8; 13];
        pkt[..5].copy_from_slice(b"BBCD\0");
        pkt.extend_from_slice(&sequence_header_bits().bytes());
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(dirac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_DIRAC);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.width, 640);
        assert_eq!(st.codecpar.height, 480);
        assert_eq!(st.codecpar.format, AV_PIX_FMT_YUV420P10LE);
        assert_eq!(st.sample_aspect_ratio, AVRational { num: 1, den: 1 });
        // tb = 1001 / (2 * 24000)
        assert_eq!(st.time_base, AVRational { num: 1001, den: 48000 });
    }

    #[test]
    fn header_is_idempotent() {
        let mut pkt = vec![0u8; 13];
        pkt[..5].copy_from_slice(b"BBCD\0");
        pkt.extend_from_slice(&sequence_header_bits().bytes());
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(dirac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        // Second call: codec_id already DIRAC -> 0 (packet becomes data).
        assert_eq!(dirac_header(&mut d, &mut ctx, 0).unwrap(), 0);
    }

    #[test]
    fn header_rejects_short_packet() {
        let pkt = b"BBCD\0short".to_vec();
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(dirac_header(&mut d, &mut ctx, 0), Err(AVERROR_EINVAL));
    }

    #[test]
    fn gptopts_unpacks_signed_granule() {
        let mut d = OggDemuxer::new();
        d.streams.push(OggStream::new(0));
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        // dts=5, pts_delta=3, dist=0 -> key frame, pts=8.
        let gp: u64 = (5i64 << 31 | 3 << 9) as u64;
        let mut dts = 0i64;
        assert_eq!(dirac_gptopts(&mut d, &mut ctx, 0, gp, Some(&mut dts)), 8);
        assert_eq!(dts, 5);
        assert_ne!(d.streams[0].pflags & pkt_flag::KEY, 0);
        // Non-zero distance: not a key frame.
        d.streams[0].pflags = 0;
        let gp: u64 = (5i64 << 31 | 3 << 9 | 4) as u64;
        assert_eq!(dirac_gptopts(&mut d, &mut ctx, 0, gp, None), 8);
        assert_eq!(d.streams[0].pflags & pkt_flag::KEY, 0);
    }

    #[test]
    fn old_dirac_header_reads_time_base() {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(b"KW-DIRAC");
        pkt.extend_from_slice(&25u32.to_be_bytes()); // pts_den at offset 8
        pkt.extend_from_slice(&1u32.to_be_bytes()); // pts_num at offset 12
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(old_dirac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(ctx.streams[0].time_base, AVRational { num: 1, den: 25 });
    }

    #[test]
    fn old_gptopts_splits_iframe_and_pframe() {
        let mut d = OggDemuxer::new();
        d.streams.push(OggStream::new(0));
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        assert_eq!(old_dirac_gptopts(&mut d, &mut ctx, 0, 3 << 30, None), 3);
        assert_ne!(d.streams[0].pflags & pkt_flag::KEY, 0);
        d.streams[0].pflags = 0;
        assert_eq!(old_dirac_gptopts(&mut d, &mut ctx, 0, (3 << 30) | 7, None), 10);
        assert_eq!(d.streams[0].pflags & pkt_flag::KEY, 0);
    }
}
