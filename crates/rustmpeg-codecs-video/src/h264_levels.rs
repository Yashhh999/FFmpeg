#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::doc_markdown)]
//! H.264 level descriptors and level guessing.
//!
//! Literal port of `libavcodec/h264_levels.c` (FFmpeg release/9.1). The C
//! table stores `char name[4]`; here it is a `&'static str`.
//!
//! # Integer-conversion traps
//!
//! `ff_h264_guess_level()` mixes `int` and `uint32_t` operands. In C the `int`
//! side is converted to unsigned for the comparisons against `max_fs`,
//! `max_dpb_mbs` and `max_mbps`, and the `int` products can overflow (UB in C,
//! two's complement in practice) - both are reproduced here with
//! `wrapping_mul` and explicit `as u32` casts.


/// One entry of the H.264 level table (`H264LevelDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264LevelDescriptor {
    /// Level name, e.g. `"4.1"` (C: `char name[4]`).
    pub name: &'static str,
    /// `level_idc`.
    pub level_idc: u8,
    /// `constraint_set3_flag`.
    pub constraint_set3_flag: u8,
    /// Maximum macroblocks per second.
    pub max_mbps: u32,
    /// Maximum frame size in macroblocks.
    pub max_fs: u32,
    /// Maximum decoded picture buffer size in macroblocks.
    pub max_dpb_mbs: u32,
    /// Maximum bitrate.
    pub max_br: u32,
    /// Maximum coded picture buffer size.
    pub max_cpb: u32,
    /// Maximum vertical motion vector range.
    pub max_v_mv_r: u16,
    /// Minimum compression ratio.
    pub min_cr: u8,
    /// Maximum motion vectors per two macroblocks.
    pub max_mvs_per_2mb: u8,
}

/// H.264 table A-1 (`h264_levels[]`).
///
/// Order matters: [`ff_h264_guess_level`] returns the first entry that fits.
pub static H264_LEVELS: [H264LevelDescriptor; 21] = [
    H264LevelDescriptor {
        name: "1",
        level_idc: 10,
        constraint_set3_flag: 0,
        max_mbps: 1485,
        max_fs: 99,
        max_dpb_mbs: 396,
        max_br: 64,
        max_cpb: 175,
        max_v_mv_r: 64,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "1b",
        level_idc: 11,
        constraint_set3_flag: 1,
        max_mbps: 1485,
        max_fs: 99,
        max_dpb_mbs: 396,
        max_br: 128,
        max_cpb: 350,
        max_v_mv_r: 64,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "1b",
        level_idc: 9,
        constraint_set3_flag: 0,
        max_mbps: 1485,
        max_fs: 99,
        max_dpb_mbs: 396,
        max_br: 128,
        max_cpb: 350,
        max_v_mv_r: 64,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "1.1",
        level_idc: 11,
        constraint_set3_flag: 0,
        max_mbps: 3000,
        max_fs: 396,
        max_dpb_mbs: 900,
        max_br: 192,
        max_cpb: 500,
        max_v_mv_r: 128,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "1.2",
        level_idc: 12,
        constraint_set3_flag: 0,
        max_mbps: 6000,
        max_fs: 396,
        max_dpb_mbs: 2376,
        max_br: 384,
        max_cpb: 1000,
        max_v_mv_r: 128,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "1.3",
        level_idc: 13,
        constraint_set3_flag: 0,
        max_mbps: 11880,
        max_fs: 396,
        max_dpb_mbs: 2376,
        max_br: 768,
        max_cpb: 2000,
        max_v_mv_r: 128,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "2",
        level_idc: 20,
        constraint_set3_flag: 0,
        max_mbps: 11880,
        max_fs: 396,
        max_dpb_mbs: 2376,
        max_br: 2000,
        max_cpb: 2000,
        max_v_mv_r: 128,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "2.1",
        level_idc: 21,
        constraint_set3_flag: 0,
        max_mbps: 19800,
        max_fs: 792,
        max_dpb_mbs: 4752,
        max_br: 4000,
        max_cpb: 4000,
        max_v_mv_r: 256,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "2.2",
        level_idc: 22,
        constraint_set3_flag: 0,
        max_mbps: 20250,
        max_fs: 1620,
        max_dpb_mbs: 8100,
        max_br: 4000,
        max_cpb: 4000,
        max_v_mv_r: 256,
        min_cr: 2,
        max_mvs_per_2mb: 0,
    },
    H264LevelDescriptor {
        name: "3",
        level_idc: 30,
        constraint_set3_flag: 0,
        max_mbps: 40500,
        max_fs: 1620,
        max_dpb_mbs: 8100,
        max_br: 10000,
        max_cpb: 10000,
        max_v_mv_r: 256,
        min_cr: 2,
        max_mvs_per_2mb: 32,
    },
    H264LevelDescriptor {
        name: "3.1",
        level_idc: 31,
        constraint_set3_flag: 0,
        max_mbps: 108000,
        max_fs: 3600,
        max_dpb_mbs: 18000,
        max_br: 14000,
        max_cpb: 14000,
        max_v_mv_r: 512,
        min_cr: 4,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "3.2",
        level_idc: 32,
        constraint_set3_flag: 0,
        max_mbps: 216000,
        max_fs: 5120,
        max_dpb_mbs: 20480,
        max_br: 20000,
        max_cpb: 20000,
        max_v_mv_r: 512,
        min_cr: 4,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "4",
        level_idc: 40,
        constraint_set3_flag: 0,
        max_mbps: 245760,
        max_fs: 8192,
        max_dpb_mbs: 32768,
        max_br: 20000,
        max_cpb: 25000,
        max_v_mv_r: 512,
        min_cr: 4,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "4.1",
        level_idc: 41,
        constraint_set3_flag: 0,
        max_mbps: 245760,
        max_fs: 8192,
        max_dpb_mbs: 32768,
        max_br: 50000,
        max_cpb: 62500,
        max_v_mv_r: 512,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "4.2",
        level_idc: 42,
        constraint_set3_flag: 0,
        max_mbps: 522240,
        max_fs: 8704,
        max_dpb_mbs: 34816,
        max_br: 50000,
        max_cpb: 62500,
        max_v_mv_r: 512,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "5",
        level_idc: 50,
        constraint_set3_flag: 0,
        max_mbps: 589824,
        max_fs: 22080,
        max_dpb_mbs: 110400,
        max_br: 135000,
        max_cpb: 135000,
        max_v_mv_r: 512,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "5.1",
        level_idc: 51,
        constraint_set3_flag: 0,
        max_mbps: 983040,
        max_fs: 36864,
        max_dpb_mbs: 184320,
        max_br: 240000,
        max_cpb: 240000,
        max_v_mv_r: 512,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "5.2",
        level_idc: 52,
        constraint_set3_flag: 0,
        max_mbps: 2073600,
        max_fs: 36864,
        max_dpb_mbs: 184320,
        max_br: 240000,
        max_cpb: 240000,
        max_v_mv_r: 512,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "6",
        level_idc: 60,
        constraint_set3_flag: 0,
        max_mbps: 4177920,
        max_fs: 139264,
        max_dpb_mbs: 696320,
        max_br: 240000,
        max_cpb: 240000,
        max_v_mv_r: 8192,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "6.1",
        level_idc: 61,
        constraint_set3_flag: 0,
        max_mbps: 8355840,
        max_fs: 139264,
        max_dpb_mbs: 696320,
        max_br: 480000,
        max_cpb: 480000,
        max_v_mv_r: 8192,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
    H264LevelDescriptor {
        name: "6.2",
        level_idc: 62,
        constraint_set3_flag: 0,
        max_mbps: 16711680,
        max_fs: 139264,
        max_dpb_mbs: 696320,
        max_br: 800000,
        max_cpb: 800000,
        max_v_mv_r: 8192,
        min_cr: 2,
        max_mvs_per_2mb: 16,
    },
];

/// H.264 table A-2 plus values from A-1 (`h264_br_factors[]`).
static H264_BR_FACTORS: [(i32, i32, i32); 8] = [
    (66, 1000, 1200),
    (77, 1000, 1200),
    (88, 1000, 1200),
    (100, 1250, 1500),
    (110, 3000, 3600),
    (122, 4000, 4800),
    (244, 4000, 4800),
    (44, 4000, 4800),
];

/// `h264_get_br_factor()`: we are only ever interested in the NAL bitrate
/// factor.
fn h264_get_br_factor(profile_idc: i32) -> i32 {
    for &(p, _cpb_br_vcl, cpb_br_nal) in &H264_BR_FACTORS {
        if p == profile_idc {
            return cpb_br_nal;
        }
    }
    // Default to the non-high profile value if not specified.
    1200
}

/// `ff_h264_guess_level()`: guess the level of a stream from some
/// parameters. Unknown parameters may be zero, in which case they are
/// ignored.
#[must_use]
pub fn ff_h264_guess_level(
    profile_idc: i32,
    bitrate: i64,
    framerate: i32,
    width: i32,
    height: i32,
    max_dec_frame_buffering: i32,
) -> Option<&'static H264LevelDescriptor> {
    let width_mbs = (width.wrapping_add(15)) / 16;
    let height_mbs = (height.wrapping_add(15)) / 16;
    let no_cs3f = !(profile_idc == 66 || profile_idc == 77 || profile_idc == 88);

    for level in &H264_LEVELS {
        if level.constraint_set3_flag != 0 && no_cs3f {
            continue;
        }

        if bitrate > i64::from(level.max_br) * i64::from(h264_get_br_factor(profile_idc)) {
            continue;
        }

        // C: int * int compared against uint32_t -> unsigned comparison.
        let mbs = width_mbs.wrapping_mul(height_mbs);
        if mbs as u32 > level.max_fs {
            continue;
        }
        if (width_mbs.wrapping_mul(width_mbs)) as u32 > 8u32.wrapping_mul(level.max_fs) {
            continue;
        }
        if (height_mbs.wrapping_mul(height_mbs)) as u32 > 8u32.wrapping_mul(level.max_fs) {
            continue;
        }

        if width_mbs != 0 && height_mbs != 0 {
            // C: unsigned division, FFMIN with 16, result stored in an int.
            // The int product can wrap to zero for absurd dimensions; C would
            // divide by zero there, the port skips the level instead.
            let Some(dpb_div) = level.max_dpb_mbs.checked_div(mbs as u32) else {
                continue;
            };
            let max_dpb_frames = dpb_div.min(16) as i32;
            if max_dec_frame_buffering > max_dpb_frames {
                continue;
            }

            if framerate as u32 > level.max_mbps / (mbs as u32) {
                continue;
            }
        }

        return Some(level);
    }

    // No usable levels found - frame is too big or bitrate is too high.
    None
}


