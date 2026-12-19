//! MPEG-1/2 frame-rate tables and best-rate matching - literal port of
//! `libavcodec/mpeg12framerate.c` (FFmpeg release/9.1).
//!
//! `ff_mpeg12_find_best_frame_rate()` maps an arbitrary frame rate onto the
//! MPEG-1/2 `frame_rate_code` (and, for MPEG-2, the `frame_rate_ext_n/d`
//! extension) with the upstream exact-match-first / smallest-ratio-error
//! search. The rational helpers are the crate's ports of
//! `libavutil/rational.c` (`av_cmp_q`, `av_mul_q`, `av_div_q`).

use rustmpeg_util::rational::{av_cmp_q, av_div_q, av_mul_q, AVRational};

/// `ff_mpeg12_frame_rate_tab[16]` (index = `frame_rate_code`).
pub const FF_MPEG12_FRAME_RATE_TAB: [AVRational; 16] = [
    AVRational::new(0, 0),
    AVRational::new(24000, 1001),
    AVRational::new(24, 1),
    AVRational::new(25, 1),
    AVRational::new(30000, 1001),
    AVRational::new(30, 1),
    AVRational::new(50, 1),
    AVRational::new(60000, 1001),
    AVRational::new(60, 1),
    // Xing's 15fps: (9)
    AVRational::new(15, 1),
    // libmpeg3's "Unofficial economy rates": (10-13)
    AVRational::new(5, 1),
    AVRational::new(10, 1),
    AVRational::new(12, 1),
    AVRational::new(15, 1),
    AVRational::new(0, 0),
    AVRational::new(0, 0),
];

/// `ff_mpeg12_find_best_frame_rate()`: write the matching `frame_rate_code`
/// to `code` and, when both `ext_n`/`ext_d` are provided (MPEG-2), the
/// `frame_rate_ext_n - 1` / `frame_rate_ext_d - 1` values.
pub fn ff_mpeg12_find_best_frame_rate(
    frame_rate: AVRational,
    code: &mut i32,
    ext_n: Option<&mut i32>,
    ext_d: Option<&mut i32>,
    nonstandard: bool,
) {
    let mpeg2 = ext_n.is_some() && ext_d.is_some();
    let max_code = if nonstandard { 12 } else { 8 };
    let mut best_c;
    let mut best_n = 1;
    let mut best_d = 1;
    let mut best_error = AVRational::new(i32::MAX, 1);

    // Default to NTSC if the inputs make no sense.
    best_c = 4;

    'found: {
        for c in 1..=max_code {
            if av_cmp_q(frame_rate, FF_MPEG12_FRAME_RATE_TAB[c as usize]) == 0 {
                best_c = c;
                break 'found;
            }
        }

        for c in 1..=max_code {
            for n in 1..=(if mpeg2 { 4 } else { 1 }) {
                for d in 1..=(if mpeg2 { 32 } else { 1 }) {
                    let test = av_mul_q(FF_MPEG12_FRAME_RATE_TAB[c as usize], AVRational::new(n, d));

                    let cmp = av_cmp_q(test, frame_rate);
                    if cmp == 0 {
                        best_c = c;
                        best_n = n;
                        best_d = d;
                        break 'found;
                    }

                    let error = if cmp < 0 {
                        av_div_q(frame_rate, test)
                    } else {
                        av_div_q(test, frame_rate)
                    };

                    let cmp = av_cmp_q(error, best_error);
                    if cmp < 0 || (cmp == 0 && n == 1 && d == 1) {
                        best_c = c;
                        best_n = n;
                        best_d = d;
                        best_error = error;
                    }
                }
            }
        }
    }

    *code = best_c;
    if let (Some(en), Some(ed)) = (ext_n, ext_d) {
        *en = best_n - 1;
        *ed = best_d - 1;
    }
}
