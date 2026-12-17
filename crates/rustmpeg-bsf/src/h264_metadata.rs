//! `h264_metadata` bitstream filter
//! (`libavcodec/bsf/h264_metadata.c`, release/9.1).
//!
//! Edits metadata in H.264 streams through the Coded Bitstream layer:
//!
//! * `aud` – insert (with the `primary_pic_type` derived from the slice
//!   types) or remove Access Unit Delimiter NAL units;
//! * SPS VUI fields – `sample_aspect_ratio`, `overscan_appropriate_flag`,
//!   `video_format`, `video_full_range_flag`, `colour_primaries`,
//!   `transfer_characteristics`, `matrix_coefficients`,
//!   `chroma_sample_loc_type`, `tick_rate`, `fixed_frame_rate_flag`;
//! * `zero_new_constraint_set_flags`, `crop_left/right/top/bottom`, `level`
//!   (including `auto`, which guesses with `ff_h264_guess_level`);
//! * `sei_user_data` – insert a user data unregistered SEI message at seek
//!   points (first packet, packets with an SPS, key frames);
//! * `delete_filler` – delete filler NAL units and filler payload SEI
//!   messages;
//! * `display_orientation` – pass/insert/remove/extract the display
//!   orientation SEI message, with `rotate` and `flip` for insertion; an
//!   extracted orientation is attached to the packet as
//!   `AV_PKT_DATA_DISPLAYMATRIX` side data (9 native-endian `int32_t`).
//!
//! Private options (`AVOption` in C) are constructor/builder arguments with
//! the same defaults and value ranges as upstream.
//!
//! The CBS subset lives in [`crate::h264_cbs`].  Documented limits:
//! * PPS, SPS extension, slice headers and end-of-sequence/end-of-stream
//!   units are carried as raw RBSP data instead of being decomposed and
//!   re-serialised.  For valid streams CBS is a byte-identical round trip,
//!   so the filtered output is unchanged; malformed slice/PPS input that C
//!   would reject may pass through here.  Slice units are parsed enough to
//!   read `slice_type` for AUD insertion.
//! * Only the H.264 codec is supported (the C filter is H.264-only too).
//! * Display matrix side data is stored in native byte order, like C; the
//!   embedded fixtures are little-endian (x86-64).

use std::f64::consts::PI;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::{AVPacket, AVRational};

use crate::h264_cbs::{
    H264_MAX_DPB_FRAMES, H264_NAL_AUD, H264_NAL_FILLER_DATA, H264_NAL_IDR_SLICE, H264_NAL_SEI,
    H264_NAL_SLICE, H264_NAL_SPS, H264Cbs, H264Fragment, H264RawAud, H264RawNalUnitHeader,
    H264RawSei, H264RawSeiDisplayOrientation, SEI_TYPE_DISPLAY_ORIENTATION,
    SEI_TYPE_FILLER_PAYLOAD, SEI_TYPE_USER_DATA_UNREGISTERED, SeiMessage, SeiPayload, UnitContent,
    einval,
};

/// `BSF_ELEMENT_*` (`libavcodec/cbs_bsf.h`).
pub mod bsf_element {
    pub const PASS: i32 = 0;
    pub const INSERT: i32 = 1;
    pub const REMOVE: i32 = 2;
    pub const EXTRACT: i32 = 3;
}

/// `FLIP_HORIZONTAL` / `FLIP_VERTICAL` (`h264_metadata.c`).
pub mod flip {
    pub const HORIZONTAL: i32 = 1;
    pub const VERTICAL: i32 = 2;
}

/// Named `level` option values (`h264_metadata.c`).
pub mod level {
    pub const UNSET: i32 = -2;
    pub const AUTO: i32 = -1;
}

/// `AV_PKT_DATA_DISPLAYMATRIX` (`libavcodec/packet.h`, enum value 5).
pub const AV_PKT_DATA_DISPLAYMATRIX: i32 = 5;

/// `AV_PKT_FLAG_KEY` (`libavcodec/packet.h`).
const AV_PKT_FLAG_KEY: i32 = 1;

/// `ff_h2645_pixel_aspect` (`libavcodec/h2645data.c`).
const H2645_PIXEL_ASPECT: [AVRational; 17] = [
    AVRational { num: 0, den: 1 },
    AVRational { num: 1, den: 1 },
    AVRational { num: 12, den: 11 },
    AVRational { num: 10, den: 11 },
    AVRational { num: 16, den: 11 },
    AVRational { num: 40, den: 33 },
    AVRational { num: 24, den: 11 },
    AVRational { num: 20, den: 11 },
    AVRational { num: 32, den: 11 },
    AVRational { num: 80, den: 33 },
    AVRational { num: 18, den: 11 },
    AVRational { num: 15, den: 11 },
    AVRational { num: 64, den: 33 },
    AVRational { num: 160, den: 99 },
    AVRational { num: 4, den: 3 },
    AVRational { num: 3, den: 2 },
    AVRational { num: 2, den: 1 },
];

/// One entry of H.264 table A-1 (`h264_levels.c`); only the fields the level
// guessing uses are kept.
struct H264LevelDescriptor {
    level_idc: u8,
    constraint_set3_flag: u8,
    max_mbps: u32,
    max_fs: u32,
    max_dpb_mbs: u32,
    max_br: u32,
}

/// H.264 table A-1 (`h264_levels.c`).
const H264_LEVELS: [H264LevelDescriptor; 21] = [
    H264LevelDescriptor {
        level_idc: 10,
        constraint_set3_flag: 0,
        max_mbps: 1485,
        max_fs: 99,
        max_dpb_mbs: 396,
        max_br: 64,
    },
    H264LevelDescriptor {
        level_idc: 11,
        constraint_set3_flag: 1,
        max_mbps: 1485,
        max_fs: 99,
        max_dpb_mbs: 396,
        max_br: 128,
    },
    H264LevelDescriptor {
        level_idc: 9,
        constraint_set3_flag: 0,
        max_mbps: 1485,
        max_fs: 99,
        max_dpb_mbs: 396,
        max_br: 128,
    },
    H264LevelDescriptor {
        level_idc: 11,
        constraint_set3_flag: 0,
        max_mbps: 3000,
        max_fs: 396,
        max_dpb_mbs: 900,
        max_br: 192,
    },
    H264LevelDescriptor {
        level_idc: 12,
        constraint_set3_flag: 0,
        max_mbps: 6000,
        max_fs: 396,
        max_dpb_mbs: 2376,
        max_br: 384,
    },
    H264LevelDescriptor {
        level_idc: 13,
        constraint_set3_flag: 0,
        max_mbps: 11880,
        max_fs: 396,
        max_dpb_mbs: 2376,
        max_br: 768,
    },
    H264LevelDescriptor {
        level_idc: 20,
        constraint_set3_flag: 0,
        max_mbps: 11880,
        max_fs: 396,
        max_dpb_mbs: 2376,
        max_br: 2000,
    },
    H264LevelDescriptor {
        level_idc: 21,
        constraint_set3_flag: 0,
        max_mbps: 19800,
        max_fs: 792,
        max_dpb_mbs: 4752,
        max_br: 4000,
    },
    H264LevelDescriptor {
        level_idc: 22,
        constraint_set3_flag: 0,
        max_mbps: 20250,
        max_fs: 1620,
        max_dpb_mbs: 8100,
        max_br: 4000,
    },
    H264LevelDescriptor {
        level_idc: 30,
        constraint_set3_flag: 0,
        max_mbps: 40500,
        max_fs: 1620,
        max_dpb_mbs: 8100,
        max_br: 10000,
    },
    H264LevelDescriptor {
        level_idc: 31,
        constraint_set3_flag: 0,
        max_mbps: 108000,
        max_fs: 3600,
        max_dpb_mbs: 18000,
        max_br: 14000,
    },
    H264LevelDescriptor {
        level_idc: 32,
        constraint_set3_flag: 0,
        max_mbps: 216000,
        max_fs: 5120,
        max_dpb_mbs: 20480,
        max_br: 20000,
    },
    H264LevelDescriptor {
        level_idc: 40,
        constraint_set3_flag: 0,
        max_mbps: 245760,
        max_fs: 8192,
        max_dpb_mbs: 32768,
        max_br: 20000,
    },
    H264LevelDescriptor {
        level_idc: 41,
        constraint_set3_flag: 0,
        max_mbps: 245760,
        max_fs: 8192,
        max_dpb_mbs: 32768,
        max_br: 50000,
    },
    H264LevelDescriptor {
        level_idc: 42,
        constraint_set3_flag: 0,
        max_mbps: 522240,
        max_fs: 8704,
        max_dpb_mbs: 34816,
        max_br: 50000,
    },
    H264LevelDescriptor {
        level_idc: 50,
        constraint_set3_flag: 0,
        max_mbps: 589824,
        max_fs: 22080,
        max_dpb_mbs: 110400,
        max_br: 135000,
    },
    H264LevelDescriptor {
        level_idc: 51,
        constraint_set3_flag: 0,
        max_mbps: 983040,
        max_fs: 36864,
        max_dpb_mbs: 184320,
        max_br: 240000,
    },
    H264LevelDescriptor {
        level_idc: 52,
        constraint_set3_flag: 0,
        max_mbps: 2073600,
        max_fs: 36864,
        max_dpb_mbs: 184320,
        max_br: 240000,
    },
    H264LevelDescriptor {
        level_idc: 60,
        constraint_set3_flag: 0,
        max_mbps: 4177920,
        max_fs: 139264,
        max_dpb_mbs: 696320,
        max_br: 240000,
    },
    H264LevelDescriptor {
        level_idc: 61,
        constraint_set3_flag: 0,
        max_mbps: 8355840,
        max_fs: 139264,
        max_dpb_mbs: 696320,
        max_br: 480000,
    },
    H264LevelDescriptor {
        level_idc: 62,
        constraint_set3_flag: 0,
        max_mbps: 16711680,
        max_fs: 139264,
        max_dpb_mbs: 696320,
        max_br: 800000,
    },
];

/// `h264_br_factors` (`h264_levels.c`), NAL factor only.
const H264_BR_FACTORS: [(i32, i32); 8] = [
    (66, 1200),
    (77, 1200),
    (88, 1200),
    (100, 1500),
    (110, 3600),
    (122, 4800),
    (244, 4800),
    (44, 4800),
];

fn h264_get_br_factor(profile_idc: i32) -> i32 {
    for (profile, factor) in H264_BR_FACTORS {
        if profile == profile_idc {
            return factor;
        }
    }
    1200
}

/// `ff_h264_guess_level` (`h264_levels.c`).
fn h264_guess_level(
    profile_idc: i32,
    bitrate: i64,
    framerate: i32,
    width: i32,
    height: i32,
    max_dec_frame_buffering: i32,
) -> Option<&'static H264LevelDescriptor> {
    let width_mbs = (width + 15) / 16;
    let height_mbs = (height + 15) / 16;
    let no_cs3f = i32::from(!(profile_idc == 66 || profile_idc == 77 || profile_idc == 88));

    for level in &H264_LEVELS {
        if level.constraint_set3_flag != 0 && no_cs3f != 0 {
            continue;
        }
        if bitrate > i64::from(level.max_br) * i64::from(h264_get_br_factor(profile_idc)) {
            continue;
        }
        if width_mbs * height_mbs > level.max_fs as i32 {
            continue;
        }
        if width_mbs * width_mbs > 8 * level.max_fs as i32 {
            continue;
        }
        if height_mbs * height_mbs > 8 * level.max_fs as i32 {
            continue;
        }
        if width_mbs != 0 && height_mbs != 0 {
            let max_dpb_frames = ((level.max_dpb_mbs as i32) / (width_mbs * height_mbs)).min(16);
            if max_dec_frame_buffering > max_dpb_frames {
                continue;
            }
            if framerate > level.max_mbps as i32 / (width_mbs * height_mbs) {
                continue;
            }
        }
        return Some(level);
    }
    None
}

/// `av_display_rotation_set` (`libavutil/display.c`), `CONV_DB` truncation.
fn display_rotation_set(matrix: &mut [i32; 9], angle: f64) {
    let radians = -angle * PI / 180.0;
    let c = radians.cos();
    let s = radians.sin();

    *matrix = [0; 9];
    matrix[0] = conv_db(c);
    matrix[1] = conv_db(-s);
    matrix[3] = conv_db(s);
    matrix[4] = conv_db(c);
    matrix[8] = 1 << 30;
}

/// `CONV_DB(x) = (int32_t)(x * (1 << 16))`.
fn conv_db(x: f64) -> i32 {
    (x * f64::from(1 << 16)) as i32
}

/// `av_display_matrix_flip` (`libavutil/display.c`).
fn display_matrix_flip(matrix: &mut [i32; 9], hflip: bool, vflip: bool) {
    let flip = [1 - 2 * i32::from(hflip), 1 - 2 * i32::from(vflip), 1];
    if hflip || vflip {
        for i in 0..9 {
            matrix[i] *= flip[i % 3];
        }
    }
}

/// `(uint16_t)rint(x)`: C rounds to nearest-even, then the cast truncates
/// toward zero and wraps modulo 2^16; Rust float casts saturate, so wrap
/// explicitly.
fn c_uint16(x: f64) -> u16 {
    (x.round_ties_even() as i64) as u16
}

/// `SEIRawUserDataUnregistered` payload of the `sei_user_data` option.
#[derive(Clone, Debug, Default)]
struct UserDataUnregistered {
    uuid: [u8; 16],
    data: Vec<u8>,
}

/// The `h264_metadata` bitstream filter.
#[derive(Clone, Debug)]
pub struct H264MetadataBsf {
    // Options (AVOption defaults).
    aud: i32,
    sample_aspect_ratio: AVRational,
    overscan_appropriate_flag: i32,
    video_format: i32,
    video_full_range_flag: i32,
    colour_primaries: i32,
    transfer_characteristics: i32,
    matrix_coefficients: i32,
    chroma_sample_loc_type: i32,
    tick_rate: AVRational,
    fixed_frame_rate_flag: i32,
    zero_new_constraint_set_flags: i32,
    crop_left: i32,
    crop_right: i32,
    crop_top: i32,
    crop_bottom: i32,
    sei_user_data: Option<String>,
    delete_filler: i32,
    display_orientation: i32,
    rotate: f64,
    flip: i32,
    level: i32,

    // Runtime state.
    done_first_au: bool,
    aud_nal: H264RawAud,
    user_data: UserDataUnregistered,
    display_orientation_payload: H264RawSeiDisplayOrientation,
    cbs: H264Cbs,
    extradata_out: Vec<u8>,
}

impl Default for H264MetadataBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl H264MetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            aud: bsf_element::PASS,
            sample_aspect_ratio: AVRational::new(0, 1),
            overscan_appropriate_flag: -1,
            video_format: -1,
            video_full_range_flag: -1,
            colour_primaries: -1,
            transfer_characteristics: -1,
            matrix_coefficients: -1,
            chroma_sample_loc_type: -1,
            tick_rate: AVRational::new(0, 1),
            fixed_frame_rate_flag: -1,
            zero_new_constraint_set_flags: 0,
            crop_left: -1,
            crop_right: -1,
            crop_top: -1,
            crop_bottom: -1,
            sei_user_data: None,
            delete_filler: 0,
            display_orientation: bsf_element::PASS,
            rotate: f64::NAN,
            flip: 0,
            level: level::UNSET,

            done_first_au: false,
            aud_nal: H264RawAud::default(),
            user_data: UserDataUnregistered::default(),
            display_orientation_payload: H264RawSeiDisplayOrientation::default(),
            cbs: H264Cbs::default(),
            extradata_out: Vec::new(),
        }
    }

    /// `aud` option (`BSF_ELEMENT_*`).
    #[must_use]
    pub fn aud(mut self, value: i32) -> Self {
        self.aud = value;
        self
    }

    /// `sample_aspect_ratio` option.
    #[must_use]
    pub fn sample_aspect_ratio(mut self, value: AVRational) -> Self {
        self.sample_aspect_ratio = value;
        self
    }

    /// `overscan_appropriate_flag` option.
    #[must_use]
    pub fn overscan_appropriate_flag(mut self, value: i32) -> Self {
        self.overscan_appropriate_flag = value;
        self
    }

    /// `video_format` option.
    #[must_use]
    pub fn video_format(mut self, value: i32) -> Self {
        self.video_format = value;
        self
    }

    /// `video_full_range_flag` option.
    #[must_use]
    pub fn video_full_range_flag(mut self, value: i32) -> Self {
        self.video_full_range_flag = value;
        self
    }

    /// `colour_primaries` option.
    #[must_use]
    pub fn colour_primaries(mut self, value: i32) -> Self {
        self.colour_primaries = value;
        self
    }

    /// `transfer_characteristics` option.
    #[must_use]
    pub fn transfer_characteristics(mut self, value: i32) -> Self {
        self.transfer_characteristics = value;
        self
    }

    /// `matrix_coefficients` option.
    #[must_use]
    pub fn matrix_coefficients(mut self, value: i32) -> Self {
        self.matrix_coefficients = value;
        self
    }

    /// `chroma_sample_loc_type` option.
    #[must_use]
    pub fn chroma_sample_loc_type(mut self, value: i32) -> Self {
        self.chroma_sample_loc_type = value;
        self
    }

    /// `tick_rate` option.
    #[must_use]
    pub fn tick_rate(mut self, value: AVRational) -> Self {
        self.tick_rate = value;
        self
    }

    /// `fixed_frame_rate_flag` option.
    #[must_use]
    pub fn fixed_frame_rate_flag(mut self, value: i32) -> Self {
        self.fixed_frame_rate_flag = value;
        self
    }

    /// `zero_new_constraint_set_flags` option.
    #[must_use]
    pub fn zero_new_constraint_set_flags(mut self, value: i32) -> Self {
        self.zero_new_constraint_set_flags = value;
        self
    }

    /// `crop_left` option.
    #[must_use]
    pub fn crop_left(mut self, value: i32) -> Self {
        self.crop_left = value;
        self
    }

    /// `crop_right` option.
    #[must_use]
    pub fn crop_right(mut self, value: i32) -> Self {
        self.crop_right = value;
        self
    }

    /// `crop_top` option.
    #[must_use]
    pub fn crop_top(mut self, value: i32) -> Self {
        self.crop_top = value;
        self
    }

    /// `crop_bottom` option.
    #[must_use]
    pub fn crop_bottom(mut self, value: i32) -> Self {
        self.crop_bottom = value;
        self
    }

    /// `sei_user_data` option (`UUID+string`).
    #[must_use]
    pub fn sei_user_data(mut self, value: &str) -> Self {
        self.sei_user_data = Some(value.to_owned());
        self
    }

    /// `delete_filler` option.
    #[must_use]
    pub fn delete_filler(mut self, value: i32) -> Self {
        self.delete_filler = value;
        self
    }

    /// `display_orientation` option (`BSF_ELEMENT_*`).
    #[must_use]
    pub fn display_orientation(mut self, value: i32) -> Self {
        self.display_orientation = value;
        self
    }

    /// `rotate` option (anticlockwise angle in degrees).
    #[must_use]
    pub fn rotate(mut self, value: f64) -> Self {
        self.rotate = value;
        self
    }

    /// `flip` option (`flip::*` flags).
    #[must_use]
    pub fn flip(mut self, value: i32) -> Self {
        self.flip = value;
        self
    }

    /// `level` option (`level::*` or a numeric level_idc).
    #[must_use]
    pub fn level(mut self, value: i32) -> Self {
        self.level = value;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `h264_metadata_init`'s user data parsing.
    fn parse_user_data(&mut self) -> Result<(), i32> {
        let Some(option) = &self.sei_user_data else {
            return Ok(());
        };
        // C string: stops at the first NUL.
        let bytes: &[u8] = match option.as_bytes().iter().position(|&b| b == 0) {
            Some(pos) => &option.as_bytes()[..pos],
            None => option.as_bytes(),
        };
        let mut uuid = [0u8; 16];
        let mut i = 0usize;
        let mut j = 0usize;
        while j < 32 && i < 64 && i < bytes.len() {
            let c = bytes[i];
            if c == b'-' {
                i += 1;
                continue;
            } else if c.is_ascii_hexdigit() {
                let v = match c {
                    b'0'..=b'9' => c - b'0',
                    b'a'..=b'f' => c - b'a' + 10,
                    _ => c - b'A' + 10,
                };
                if j & 1 != 0 {
                    uuid[j / 2] |= v;
                } else {
                    uuid[j / 2] = v << 4;
                }
            } else {
                break;
            }
            j += 1;
            i += 1;
        }
        if j == 32 && bytes.get(i) == Some(&b'+') {
            self.user_data.uuid = uuid;
            self.user_data.data = bytes[i + 1..].to_vec();
            self.user_data.data.push(0); // data_length = strlen(data) + 1
            Ok(())
        } else {
            Err(einval())
        }
    }

    /// `h264_metadata_insert_aud`.
    fn insert_aud(&mut self, frag: &mut H264Fragment) -> Result<(), i32> {
        let mut primary_pic_type_mask: i32 = 0xff;
        const PRIMARY_PIC_TYPE_TABLE: [i32; 8] = [
            0x084, // 2, 7
            0x0a5, // 0, 2, 5, 7
            0x0e7, // 0, 1, 2, 5, 6, 7
            0x210, // 4, 9
            0x318, // 3, 4, 8, 9
            0x294, // 2, 4, 7, 9
            0x3bd, // 0, 2, 3, 4, 5, 7, 8, 9
            0x3ff, // 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
        ];

        for unit in &frag.units {
            if unit.type_ == H264_NAL_SLICE || unit.type_ == H264_NAL_IDR_SLICE {
                let UnitContent::Slice { slice_type } = unit.content else {
                    return Err(AVERROR_INVALIDDATA);
                };
                for (j, entry) in PRIMARY_PIC_TYPE_TABLE.iter().enumerate() {
                    if entry & (1 << slice_type) == 0 {
                        primary_pic_type_mask &= !(1 << j);
                    }
                }
            }
        }
        let mut j = 0usize;
        while j < PRIMARY_PIC_TYPE_TABLE.len() {
            if primary_pic_type_mask & (1 << j) != 0 {
                break;
            }
            j += 1;
        }
        if j >= PRIMARY_PIC_TYPE_TABLE.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.aud_nal = H264RawAud {
            nal_unit_header: H264RawNalUnitHeader {
                nal_unit_type: H264_NAL_AUD as u8,
                ..Default::default()
            },
            primary_pic_type: j as u8,
        };

        frag.units.insert(
            0,
            crate::h264_cbs::CbsUnit {
                type_: H264_NAL_AUD,
                data: Vec::new(),
                content: UnitContent::Aud(self.aud_nal),
            },
        );
        Ok(())
    }

    /// `h264_metadata_update_sps`.
    fn update_sps(&self, sps: &mut crate::h264_cbs::H264RawSps) -> Result<(), i32> {
        let mut need_vui = false;
        let crop_unit_x: i32;
        let crop_unit_y: i32;

        if self.sample_aspect_ratio.num != 0 && self.sample_aspect_ratio.den != 0 {
            let (num, den, _) = rustmpeg_util::av_reduce(
                i64::from(self.sample_aspect_ratio.num),
                i64::from(self.sample_aspect_ratio.den),
                65535,
            );

            let mut i = 1usize;
            while i < H2645_PIXEL_ASPECT.len() {
                if num == H2645_PIXEL_ASPECT[i].num && den == H2645_PIXEL_ASPECT[i].den {
                    break;
                }
                i += 1;
            }
            if i == H2645_PIXEL_ASPECT.len() {
                sps.vui.aspect_ratio_idc = 255;
                sps.vui.sar_width = num as u16;
                sps.vui.sar_height = den as u16;
            } else {
                sps.vui.aspect_ratio_idc = i as u8;
            }
            sps.vui.aspect_ratio_info_present_flag = 1;
            need_vui = true;
        }

        // SET_VUI_FIELD(field)
        macro_rules! set_vui_field {
            ($field:ident, $value:expr) => {{
                if $value >= 0 {
                    sps.vui.$field = $value as u8;
                    need_vui = true;
                }
            }};
        }

        if self.overscan_appropriate_flag >= 0 {
            set_vui_field!(overscan_appropriate_flag, self.overscan_appropriate_flag);
            sps.vui.overscan_info_present_flag = 1;
        }

        if self.video_format >= 0
            || self.video_full_range_flag >= 0
            || self.colour_primaries >= 0
            || self.transfer_characteristics >= 0
            || self.matrix_coefficients >= 0
        {
            if self.video_format >= 0 {
                sps.vui.video_format = self.video_format as u8;
            }
            if self.video_full_range_flag >= 0 {
                sps.vui.video_full_range_flag = self.video_full_range_flag as u8;
            }

            if self.colour_primaries >= 0
                || self.transfer_characteristics >= 0
                || self.matrix_coefficients >= 0
            {
                if self.colour_primaries >= 0 {
                    sps.vui.colour_primaries = self.colour_primaries as u8;
                }
                if self.transfer_characteristics >= 0 {
                    sps.vui.transfer_characteristics = self.transfer_characteristics as u8;
                }
                if self.matrix_coefficients >= 0 {
                    sps.vui.matrix_coefficients = self.matrix_coefficients as u8;
                }
                sps.vui.colour_description_present_flag = 1;
            }
            sps.vui.video_signal_type_present_flag = 1;
        }

        if self.chroma_sample_loc_type >= 0 {
            sps.vui.chroma_sample_loc_type_top_field = self.chroma_sample_loc_type as u8;
            sps.vui.chroma_sample_loc_type_bottom_field = self.chroma_sample_loc_type as u8;
            sps.vui.chroma_loc_info_present_flag = 1;
            need_vui = true;
        }

        if self.tick_rate.num != 0 && self.tick_rate.den != 0 {
            let max = if u32::MAX > i32::MAX as u32 {
                u32::MAX as i64
            } else {
                i64::from(i32::MAX)
            };
            let (num, den, _) = rustmpeg_util::av_reduce(
                i64::from(self.tick_rate.num),
                i64::from(self.tick_rate.den),
                max,
            );
            sps.vui.time_scale = num as u32;
            sps.vui.num_units_in_tick = den as u32;
            sps.vui.timing_info_present_flag = 1;
            need_vui = true;
        }
        set_vui_field!(fixed_frame_rate_flag, self.fixed_frame_rate_flag);
        if self.zero_new_constraint_set_flags != 0 {
            sps.constraint_set4_flag = 0;
            sps.constraint_set5_flag = 0;
        }

        if sps.separate_colour_plane_flag != 0 || sps.chroma_format_idc == 0 {
            crop_unit_x = 1;
            crop_unit_y = 2 - i32::from(sps.frame_mbs_only_flag);
        } else {
            crop_unit_x = 1 + i32::from(sps.chroma_format_idc < 3);
            crop_unit_y = (1 + i32::from(sps.chroma_format_idc < 2))
                * (2 - i32::from(sps.frame_mbs_only_flag));
        }

        // CROP(border, unit)
        macro_rules! crop {
            ($border:ident, $value:expr, $unit:expr) => {{
                if $value >= 0 {
                    if $value % $unit != 0 {
                        return Err(einval());
                    }
                    sps.$border = ($value / $unit) as u16;
                    sps.frame_cropping_flag = 1;
                }
            }};
        }
        crop!(frame_crop_left_offset, self.crop_left, crop_unit_x);
        crop!(frame_crop_right_offset, self.crop_right, crop_unit_x);
        crop!(frame_crop_top_offset, self.crop_top, crop_unit_y);
        crop!(frame_crop_bottom_offset, self.crop_bottom, crop_unit_y);

        if self.level != level::UNSET {
            let level_idc: i32;
            if self.level == level::AUTO {
                let bit_rate: i64;
                if sps.vui.nal_hrd_parameters_present_flag != 0 {
                    bit_rate = i64::from(sps.vui.nal_hrd_parameters.bit_rate_value_minus1[0] + 1)
                        * (1i64 << (sps.vui.nal_hrd_parameters.bit_rate_scale + 6));
                } else if sps.vui.vcl_hrd_parameters_present_flag != 0 {
                    bit_rate = i64::from(sps.vui.vcl_hrd_parameters.bit_rate_value_minus1[0] + 1)
                        * (1i64 << (sps.vui.vcl_hrd_parameters.bit_rate_scale + 6))
                        * 6
                        / 5;
                } else {
                    bit_rate = 0;
                }

                let dpb_frames = if sps.vui.bitstream_restriction_flag != 0 {
                    sps.vui.max_dec_frame_buffering
                } else {
                    H264_MAX_DPB_FRAMES as u8
                };

                let width = 16 * (i32::from(sps.pic_width_in_mbs_minus1) + 1);
                let height = 16
                    * (i32::from(sps.pic_height_in_map_units_minus1) + 1)
                    * (2 - i32::from(sps.frame_mbs_only_flag));

                let framerate = if sps.vui.timing_info_present_flag != 0 {
                    (sps.vui.time_scale / sps.vui.num_units_in_tick / 2) as i32
                } else {
                    0
                };

                if let Some(desc) = h264_guess_level(
                    i32::from(sps.profile_idc),
                    bit_rate,
                    framerate,
                    width,
                    height,
                    i32::from(dpb_frames),
                ) {
                    level_idc = i32::from(desc.level_idc);
                } else {
                    level_idc = 62;
                }
            } else {
                level_idc = self.level;
            }

            if level_idc == 9 {
                if sps.profile_idc == 66 || sps.profile_idc == 77 || sps.profile_idc == 88 {
                    sps.level_idc = 11;
                    sps.constraint_set3_flag = 1;
                } else {
                    sps.level_idc = 9;
                }
            } else {
                sps.level_idc = level_idc as u8;
            }
        }

        if need_vui {
            sps.vui_parameters_present_flag = 1;
        }
        Ok(())
    }

    /// `h264_metadata_handle_display_orientation`.
    fn handle_display_orientation(
        &mut self,
        pkt: &mut AVPacket,
        frag: &mut H264Fragment,
        seek_point: bool,
    ) -> Result<(), i32> {
        // while (ff_cbs_sei_find_message(..., &message) == 0)
        for unit in &frag.units {
            let UnitContent::Sei(sei) = &unit.content else {
                continue;
            };
            for message in &sei.messages {
                if message.payload_type != SEI_TYPE_DISPLAY_ORIENTATION {
                    continue;
                }
                let SeiPayload::DisplayOrientation(disp) = &message.payload else {
                    continue;
                };
                let mut angle = f64::from(disp.anticlockwise_rotation) * 180.0 / 65536.0;
                angle = -angle;
                angle *= f64::from(1 - 2 * i32::from(disp.hor_flip != 0));
                angle *= f64::from(1 - 2 * i32::from(disp.ver_flip != 0));

                let mut matrix = [0i32; 9];
                display_rotation_set(&mut matrix, angle);
                display_matrix_flip(&mut matrix, disp.hor_flip != 0, disp.ver_flip != 0);

                let mut bytes = Vec::with_capacity(36);
                for v in matrix {
                    bytes.extend_from_slice(&v.to_ne_bytes());
                }
                add_side_data(pkt, AV_PKT_DATA_DISPLAYMATRIX, bytes);
            }
        }

        if self.display_orientation == bsf_element::REMOVE
            || self.display_orientation == bsf_element::INSERT
        {
            delete_sei_message_type(frag, SEI_TYPE_DISPLAY_ORIENTATION);
        }

        if self.display_orientation == bsf_element::INSERT {
            let mut write = false;

            if let Some(data) = get_side_data(pkt, AV_PKT_DATA_DISPLAYMATRIX) {
                if data.len() >= 9 * 4 {
                    let mut matrix = [0i32; 9];
                    for (i, m) in matrix.iter_mut().enumerate() {
                        *m = i32::from_ne_bytes([
                            data[4 * i],
                            data[4 * i + 1],
                            data[4 * i + 2],
                            data[4 * i + 3],
                        ]);
                    }
                    let mut dmatrix = [0f64; 9];
                    for i in 0..9 {
                        dmatrix[i] = f64::from(matrix[i]) / 65536.0;
                    }

                    let mut scale_x = dmatrix[0].hypot(dmatrix[3]);
                    let mut scale_y = dmatrix[1].hypot(dmatrix[4]);

                    let hflip = dmatrix[0] < 0.0;
                    let vflip = dmatrix[4] < 0.0;
                    if hflip {
                        scale_x = -scale_x;
                    }
                    if vflip {
                        scale_y = -scale_y;
                    }

                    let mut i = 0;
                    while i < 9 {
                        dmatrix[i] /= scale_x;
                        dmatrix[i + 1] /= scale_y;
                        i += 3;
                    }

                    let angle = dmatrix[3].atan2(dmatrix[0]);

                    if !(angle >= -PI && angle <= PI)
                        || matrix[2] != 0
                        || matrix[5] != 0
                        || matrix[6] != 0
                        || matrix[7] != 0
                    {
                        // "Input display matrix is not representable in
                        // H.264 parameters."
                    } else {
                        self.display_orientation_payload.hor_flip = u8::from(hflip);
                        self.display_orientation_payload.ver_flip = u8::from(vflip);
                        self.display_orientation_payload.anticlockwise_rotation = c_uint16(
                            (if angle >= 0.0 {
                                angle
                            } else {
                                angle + 2.0 * PI
                            }) * 32768.0
                                / PI,
                        );
                        write = true;
                    }
                }
            }

            if seek_point {
                if !self.rotate.is_nan() {
                    self.display_orientation_payload.anticlockwise_rotation = c_uint16(
                        (if self.rotate >= 0.0 {
                            self.rotate
                        } else {
                            self.rotate + 360.0
                        }) * 65536.0
                            / 360.0,
                    );
                    write = true;
                }
                if self.flip != 0 {
                    self.display_orientation_payload.hor_flip =
                        u8::from(self.flip & flip::HORIZONTAL != 0);
                    self.display_orientation_payload.ver_flip =
                        u8::from(self.flip & flip::VERTICAL != 0);
                    write = true;
                }
            }

            if write {
                self.display_orientation_payload
                    .display_orientation_repetition_period = 1;
                add_sei_message(
                    frag,
                    true,
                    SEI_TYPE_DISPLAY_ORIENTATION,
                    SeiPayload::DisplayOrientation(self.display_orientation_payload.clone()),
                )?;
            }
        }
        Ok(())
    }

    /// `h264_metadata_update_fragment` (`pkt == None` for extradata).
    fn update_fragment(
        &mut self,
        frag: &mut H264Fragment,
        mut pkt: Option<&mut AVPacket>,
    ) -> Result<(), i32> {
        if self.aud == bsf_element::REMOVE {
            for i in (0..frag.units.len()).rev() {
                if frag.units[i].type_ == H264_NAL_AUD {
                    frag.units.remove(i);
                }
            }
        } else if self.aud == bsf_element::INSERT {
            if pkt.is_some() {
                self.insert_aud(frag)?;
            }
        }

        let mut has_sps = false;
        for unit in &mut frag.units {
            if unit.type_ == H264_NAL_SPS {
                let UnitContent::Sps(sps) = &mut unit.content else {
                    return Err(AVERROR_INVALIDDATA);
                };
                self.update_sps(sps)?;
                has_sps = true;
            }
        }

        let seek_point = if let Some(pkt) = &pkt {
            !self.done_first_au || has_sps || (pkt.flags & AV_PKT_FLAG_KEY != 0)
        } else {
            false
        };

        if self.sei_user_data.is_some() && seek_point {
            add_sei_message(
                frag,
                true,
                SEI_TYPE_USER_DATA_UNREGISTERED,
                SeiPayload::UserDataUnregistered {
                    uuid: self.user_data.uuid,
                    data: self.user_data.data.clone(),
                },
            )?;
        }

        if self.delete_filler != 0 {
            for i in (0..frag.units.len()).rev() {
                if frag.units[i].type_ == H264_NAL_FILLER_DATA {
                    frag.units.remove(i);
                }
            }
            delete_sei_message_type(frag, SEI_TYPE_FILLER_PAYLOAD);
        }

        if let Some(pkt) = &mut pkt {
            if self.display_orientation != bsf_element::PASS {
                self.handle_display_orientation(pkt, frag, seek_point)?;
            }
        }

        if pkt.is_some() {
            self.done_first_au = true;
        }
        Ok(())
    }
}

/// `av_packet_get_side_data`: first entry of `ty`.
fn get_side_data<'a>(pkt: &'a AVPacket, ty: i32) -> Option<&'a [u8]> {
    pkt.side_data
        .iter()
        .find(|(t, _)| *t == ty)
        .map(|(_, d)| d.as_slice())
}

/// `av_packet_add_side_data` / `av_packet_new_side_data`: replaces the first
/// entry of `ty` in place, or appends.
fn add_side_data(pkt: &mut AVPacket, ty: i32, data: Vec<u8>) {
    for (t, d) in &mut pkt.side_data {
        if *t == ty {
            *d = data;
            return;
        }
    }
    pkt.side_data.push((ty, data));
}

/// `ff_cbs_sei_add_message` for the H.264 prefix SEI NAL units.
fn add_sei_message(
    frag: &mut H264Fragment,
    prefix: bool,
    payload_type: u32,
    payload: SeiPayload,
) -> Result<(), i32> {
    // cbs_sei_get_unit.
    let mut unit_idx = None;
    for (i, unit) in frag.units.iter().enumerate() {
        if unit.type_ == H264_NAL_SEI {
            unit_idx = Some(i);
            break;
        }
    }
    let idx = if let Some(i) = unit_idx {
        i
    } else {
        if !prefix {
            return Err(einval());
        }
        // Insert before the first VCL NAL unit (C: first unit with
        // type < H264_NAL_IDR_SLICE).
        let mut position = frag.units.len();
        for (i, unit) in frag.units.iter().enumerate() {
            if unit.type_ < H264_NAL_IDR_SLICE {
                position = i;
                break;
            }
        }
        frag.units.insert(
            position,
            crate::h264_cbs::CbsUnit {
                type_: H264_NAL_SEI,
                data: Vec::new(),
                content: UnitContent::Sei(Box::new(H264RawSei {
                    nal_unit_header: H264RawNalUnitHeader {
                        nal_ref_idc: 0,
                        nal_unit_type: H264_NAL_SEI as u8,
                        ..Default::default()
                    },
                    messages: Vec::new(),
                })),
            },
        );
        position
    };

    let UnitContent::Sei(sei) = &mut frag.units[idx].content else {
        return Err(einval());
    };
    sei.messages.push(SeiMessage {
        payload_type,
        payload_size: 0,
        payload,
        extension_bit_length: 0,
        extension_data: Vec::new(),
    });
    Ok(())
}

/// `ff_cbs_sei_delete_message_type`.
fn delete_sei_message_type(frag: &mut H264Fragment, payload_type: u32) {
    for unit in &mut frag.units {
        let UnitContent::Sei(sei) = &mut unit.content else {
            continue;
        };
        let mut j = sei.messages.len();
        while j > 0 {
            j -= 1;
            if sei.messages[j].payload_type == payload_type {
                sei.messages.remove(j);
            }
        }
    }
}

impl BitstreamFilter for H264MetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_H264 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        self.parse_user_data()?;

        // Fresh CBS contexts, like ff_cbs_init() in C.
        self.cbs = H264Cbs::default();
        self.done_first_au = false;
        self.aud_nal = H264RawAud::default();
        self.display_orientation_payload = H264RawSeiDisplayOrientation::default();
        // AVBSFContext.par_out starts as a copy of par_in.
        self.extradata_out = par.extradata.clone();

        if !par.extradata.is_empty() {
            let mut frag = self.cbs.read_extradata(&par.extradata)?;
            self.update_fragment(&mut frag, None)?;
            self.extradata_out = self.cbs.write_fragment(&mut frag)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data.
        if let Some(extradata) =
            get_side_data(&pkt, crate::AV_PKT_DATA_NEW_EXTRADATA).map(<[u8]>::to_vec)
        {
            let mut frag = self.cbs.read_extradata(&extradata)?;
            self.update_fragment(&mut frag, None)?;
            let new_extradata = self.cbs.write_fragment(&mut frag)?;
            add_side_data(&mut pkt, crate::AV_PKT_DATA_NEW_EXTRADATA, new_extradata);
        }

        let mut frag = self.cbs.read_packet(pkt.data())?;
        if frag.units.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.update_fragment(&mut frag, Some(&mut pkt))?;

        let out = self.cbs.write_fragment(&mut frag)?;
        Ok(Some(crate::packet_with_data(&pkt, out)))
    }

    fn name(&self) -> &'static str {
        "h264_metadata"
    }
}
