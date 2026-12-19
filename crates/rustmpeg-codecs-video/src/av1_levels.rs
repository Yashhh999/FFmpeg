//! AV1 level descriptors and level guessing.
//!
//! Literal port of `libavcodec/av1_levels.c` (FFmpeg release/9.1). The C
//! table stores `char name[4]`; here it is a `&'static str`. The C code mixes
//! `int` and `uint32_t` operands in the size comparisons (`int` converts to
//! unsigned), so those comparisons are reproduced with explicit `as u32`
//! casts, and `display_rate` keeps C's single-precision multiply
//! (`(uint64_t)pic_size * fps` promotes the integer to `float`).

// Numeric literals mirror the C source verbatim (literal port).
#![allow(clippy::unreadable_literal)]
// The C implementation intentionally mixes signed/unsigned and float/int
// conversions; every cast below reproduces those exact semantics.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::doc_markdown)]

/// One entry of the AV1 level table (`AV1LevelDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AV1LevelDescriptor {
    /// Level name, e.g. `"4.0"` (C: `char name[4]`).
    pub name: &'static str,
    /// AV1 level index (`seq_level_idx` value).
    pub level_idx: u8,
    /// Maximum picture size in samples.
    pub max_pic_size: u32,
    /// Maximum horizontal size in samples.
    pub max_h_size: u32,
    /// Maximum vertical size in samples.
    pub max_v_size: u32,
    /// Maximum display rate (samples per second).
    pub max_display_rate: u64,
    /// Maximum decode rate (samples per second).
    pub max_decode_rate: u64,
    /// Maximum header rate (headers per second).
    pub max_header_rate: u32,
    /// Maximum bitrate for the main tier, in megabits per second.
    pub main_mbps: f32,
    /// Maximum bitrate for the high tier, in megabits per second.
    pub high_mbps: f32,
    /// Maximum compression ratio for the main tier.
    pub main_cr: u32,
    /// Maximum compression ratio for the high tier.
    pub high_cr: u32,
    /// Maximum number of tiles.
    pub max_tiles: u32,
    /// Maximum number of tile columns.
    pub max_tile_cols: u32,
}

/// The AV1 level table (`av1_levels[]` in `av1_levels.c`).
///
/// Order matters: `ff_av1_guess_level` returns the first entry that fits.
pub static AV1_LEVELS: [AV1LevelDescriptor; 14] = [
    AV1LevelDescriptor {
        name: "2.0",
        level_idx: 0,
        max_pic_size: 147456,
        max_h_size: 2048,
        max_v_size: 1152,
        max_display_rate: 4423680,
        max_decode_rate: 5529600,
        max_header_rate: 150,
        main_mbps: 1.5,
        high_mbps: 0.0,
        main_cr: 2,
        high_cr: 0,
        max_tiles: 8,
        max_tile_cols: 4,
    },
    AV1LevelDescriptor {
        name: "2.1",
        level_idx: 1,
        max_pic_size: 278784,
        max_h_size: 2816,
        max_v_size: 1584,
        max_display_rate: 8363520,
        max_decode_rate: 10454400,
        max_header_rate: 150,
        main_mbps: 3.0,
        high_mbps: 0.0,
        main_cr: 2,
        high_cr: 0,
        max_tiles: 8,
        max_tile_cols: 4,
    },
    AV1LevelDescriptor {
        name: "3.0",
        level_idx: 4,
        max_pic_size: 665856,
        max_h_size: 4352,
        max_v_size: 2448,
        max_display_rate: 19975680,
        max_decode_rate: 24969600,
        max_header_rate: 150,
        main_mbps: 6.0,
        high_mbps: 0.0,
        main_cr: 2,
        high_cr: 0,
        max_tiles: 16,
        max_tile_cols: 6,
    },
    AV1LevelDescriptor {
        name: "3.1",
        level_idx: 5,
        max_pic_size: 1065024,
        max_h_size: 5504,
        max_v_size: 3096,
        max_display_rate: 31950720,
        max_decode_rate: 39938400,
        max_header_rate: 150,
        main_mbps: 10.0,
        high_mbps: 0.0,
        main_cr: 2,
        high_cr: 0,
        max_tiles: 16,
        max_tile_cols: 6,
    },
    AV1LevelDescriptor {
        name: "4.0",
        level_idx: 8,
        max_pic_size: 2359296,
        max_h_size: 6144,
        max_v_size: 3456,
        max_display_rate: 70778880,
        max_decode_rate: 77856768,
        max_header_rate: 300,
        main_mbps: 12.0,
        high_mbps: 30.0,
        main_cr: 4,
        high_cr: 4,
        max_tiles: 32,
        max_tile_cols: 8,
    },
    AV1LevelDescriptor {
        name: "4.1",
        level_idx: 9,
        max_pic_size: 2359296,
        max_h_size: 6144,
        max_v_size: 3456,
        max_display_rate: 141557760,
        max_decode_rate: 155713536,
        max_header_rate: 300,
        main_mbps: 20.0,
        high_mbps: 50.0,
        main_cr: 4,
        high_cr: 4,
        max_tiles: 32,
        max_tile_cols: 8,
    },
    AV1LevelDescriptor {
        name: "5.0",
        level_idx: 12,
        max_pic_size: 8912896,
        max_h_size: 8192,
        max_v_size: 4352,
        max_display_rate: 267386880,
        max_decode_rate: 273715200,
        max_header_rate: 300,
        main_mbps: 30.0,
        high_mbps: 100.0,
        main_cr: 6,
        high_cr: 4,
        max_tiles: 64,
        max_tile_cols: 8,
    },
    AV1LevelDescriptor {
        name: "5.1",
        level_idx: 13,
        max_pic_size: 8912896,
        max_h_size: 8192,
        max_v_size: 4352,
        max_display_rate: 534773760,
        max_decode_rate: 547430400,
        max_header_rate: 300,
        main_mbps: 40.0,
        high_mbps: 160.0,
        main_cr: 8,
        high_cr: 4,
        max_tiles: 64,
        max_tile_cols: 8,
    },
    AV1LevelDescriptor {
        name: "5.2",
        level_idx: 14,
        max_pic_size: 8912896,
        max_h_size: 8192,
        max_v_size: 4352,
        max_display_rate: 1069547520,
        max_decode_rate: 1094860800,
        max_header_rate: 300,
        main_mbps: 60.0,
        high_mbps: 240.0,
        main_cr: 8,
        high_cr: 4,
        max_tiles: 64,
        max_tile_cols: 8,
    },
    AV1LevelDescriptor {
        name: "5.3",
        level_idx: 15,
        max_pic_size: 8912896,
        max_h_size: 8192,
        max_v_size: 4352,
        max_display_rate: 1069547520,
        max_decode_rate: 1176502272,
        max_header_rate: 300,
        main_mbps: 60.0,
        high_mbps: 240.0,
        main_cr: 8,
        high_cr: 4,
        max_tiles: 64,
        max_tile_cols: 8,
    },
    AV1LevelDescriptor {
        name: "6.0",
        level_idx: 16,
        max_pic_size: 35651584,
        max_h_size: 16384,
        max_v_size: 8704,
        max_display_rate: 1069547520,
        max_decode_rate: 1176502272,
        max_header_rate: 300,
        main_mbps: 60.0,
        high_mbps: 240.0,
        main_cr: 8,
        high_cr: 4,
        max_tiles: 128,
        max_tile_cols: 16,
    },
    AV1LevelDescriptor {
        name: "6.1",
        level_idx: 17,
        max_pic_size: 35651584,
        max_h_size: 16384,
        max_v_size: 8704,
        max_display_rate: 2139095040,
        max_decode_rate: 2189721600,
        max_header_rate: 300,
        main_mbps: 100.0,
        high_mbps: 480.0,
        main_cr: 8,
        high_cr: 4,
        max_tiles: 128,
        max_tile_cols: 16,
    },
    AV1LevelDescriptor {
        name: "6.2",
        level_idx: 18,
        max_pic_size: 35651584,
        max_h_size: 16384,
        max_v_size: 8704,
        max_display_rate: 4278190080,
        max_decode_rate: 4379443200,
        max_header_rate: 300,
        main_mbps: 160.0,
        high_mbps: 800.0,
        main_cr: 8,
        high_cr: 4,
        max_tiles: 128,
        max_tile_cols: 16,
    },
    AV1LevelDescriptor {
        name: "6.3",
        level_idx: 19,
        max_pic_size: 35651584,
        max_h_size: 16384,
        max_v_size: 8704,
        max_display_rate: 4278190080,
        max_decode_rate: 4706009088,
        max_header_rate: 300,
        main_mbps: 160.0,
        high_mbps: 800.0,
        main_cr: 8,
        high_cr: 4,
        max_tiles: 128,
        max_tile_cols: 16,
    },
];

/// Guess the AV1 level of a stream from some parameters.
///
/// Unknown parameters may be zero, in which case they are ignored.
/// Returns `None` when no level fits (C returns `NULL`).
///
/// Limitation (same as C): decode rate, header rate and compression rate are
/// not considered.
#[must_use]
pub fn ff_av1_guess_level(
    bitrate: i64,
    tier: i32,
    width: i32,
    height: i32,
    tiles: i32,
    tile_cols: i32,
    fps: f32,
) -> Option<&'static AV1LevelDescriptor> {
    let pic_size: i32 = width.wrapping_mul(height);
    // C: (uint64_t)pic_size * fps -- the integer is converted to float for
    // the multiply, the float result is truncated back to uint64_t.
    let display_rate: u64 = ((pic_size as u64) as f32 * fps) as u64;

    for level in &AV1_LEVELS {
        // Limitation: decode rate, header rate, compress rate, etc. are not considered.
        if (pic_size as u32) > level.max_pic_size {
            continue;
        }
        if (width as u32) > level.max_h_size {
            continue;
        }
        if (height as u32) > level.max_v_size {
            continue;
        }
        if display_rate > level.max_display_rate {
            continue;
        }

        let max_br = if tier != 0 {
            level.high_mbps
        } else {
            level.main_mbps
        };
        if max_br == 0.0 {
            continue;
        }
        if bitrate > (1_000_000.0f64 * f64::from(max_br)) as i64 {
            continue;
        }

        if (tiles as u32) > level.max_tiles {
            continue;
        }
        if (tile_cols as u32) > level.max_tile_cols {
            continue;
        }
        return Some(level);
    }

    None
}
