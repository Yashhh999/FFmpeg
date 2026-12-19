//! H.264/H.265 shared data - port of `libavcodec/h2645data.c`.

use rustmpeg_util::AVRational;

/// `ff_h2645_pixel_aspect`: sample aspect ratio table indexed by the VUI
/// `aspect_ratio_idc` (0..=16; 255 is the extended case handled by callers).
pub const FF_H2645_PIXEL_ASPECT: [AVRational; 17] = [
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
