//! AVS2 codec definitions - port of `libavcodec/avs2.c`.
//!
//! Only the frame-rate table lives in the upstream file; the AVS2 parser
//! and decoder proper are separate entries.

use rustmpeg_util::rational::AVRational;

/// `ff_avs2_frame_rate_tab` (avs2.c): frame rate code -> rate.
pub const FF_AVS2_FRAME_RATE_TAB: [AVRational; 16] = [
    AVRational::new(0, 0),      // forbid
    AVRational::new(24000, 1001),
    AVRational::new(24, 1),
    AVRational::new(25, 1),
    AVRational::new(30000, 1001),
    AVRational::new(30, 1),
    AVRational::new(50, 1),
    AVRational::new(60000, 1001),
    AVRational::new(60, 1),
    AVRational::new(100, 1),
    AVRational::new(120, 1),
    AVRational::new(200, 1),
    AVRational::new(240, 1),
    AVRational::new(300, 1),
    AVRational::new(0, 0),      // reserved
    AVRational::new(0, 0),      // reserved
];
