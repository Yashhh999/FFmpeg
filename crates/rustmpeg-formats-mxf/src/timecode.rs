//! `libavutil/timecode.c` subset used by the MXF demuxer:
//! `av_timecode_init` and `av_timecode_make_string`.

use rustmpeg_util::AVRational;

/// `AV_TIMECODE_FLAG_DROPFRAME`.
pub const AV_TIMECODE_FLAG_DROPFRAME: i32 = 1 << 0;
/// `AV_TIMECODE_FLAG_24HOURSMAX`.
pub const AV_TIMECODE_FLAG_24HOURSMAX: i32 = 1 << 1;
/// `AV_TIMECODE_FLAG_ALLOWNEGATIVE`.
pub const AV_TIMECODE_FLAG_ALLOWNEGATIVE: i32 = 1 << 2;

/// `AVTimecode`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AVTimecode {
    pub start: i32,
    pub flags: i32,
    pub rate: AVRational,
    pub fps: u32,
}

/// `av_timecode_adjust_ntsc_framenum2`: only works for multiples of NTSC 29.97.
#[must_use]
pub fn av_timecode_adjust_ntsc_framenum2(framenum: i32, fps: i32) -> i32 {
    let drop_frames;
    let frames_per_10mins;
    if fps != 0 && fps % 30 == 0 {
        drop_frames = fps / 30 * 2;
        frames_per_10mins = fps / 30 * 17982;
    } else {
        return framenum;
    }
    let d = framenum / frames_per_10mins;
    let m = framenum % frames_per_10mins;
    // C computes with unsigned wrap semantics for negative m; the values
    // come from valid timecodes here, so plain arithmetic matches.
    framenum
        .wrapping_add(9u32.wrapping_mul(drop_frames as u32) as i32 * d)
        .wrapping_add(drop_frames * ((m - drop_frames) / (frames_per_10mins / 10)))
}

fn fps_from_frame_rate(rate: AVRational) -> i32 {
    if rate.den == 0 || rate.num == 0 {
        return -1;
    }
    ((i64::from(rate.num) + i64::from(rate.den) / 2) / i64::from(rate.den)) as i32
}

fn check_fps(fps: i32) -> bool {
    matches!(fps, 24 | 25 | 30 | 48 | 50 | 60 | 100 | 120 | 150)
}

/// `av_timecode_init`. Non-standard frame rates only warn upstream; the
/// error cases (fps <= 0, drop-frame with non-multiple-of-30 fps) return
/// `AVERROR(EINVAL)` = -22.
pub fn av_timecode_init(rate: AVRational, flags: i32, frame_start: i32) -> Result<AVTimecode, i32> {
    let fps = fps_from_frame_rate(rate);
    if fps <= 0 {
        return Err(-22);
    }
    if flags & AV_TIMECODE_FLAG_DROPFRAME != 0 && fps % 30 != 0 {
        return Err(-22);
    }
    let _ = check_fps(fps); // upstream only logs a warning
    Ok(AVTimecode {
        start: frame_start,
        flags,
        rate,
        fps: fps as u32,
    })
}

/// `av_timecode_make_string` (framenum_arg = 0 in all MXF call sites, but
/// the parameter is kept for fidelity).
#[must_use]
pub fn av_timecode_make_string(tc: &AVTimecode, framenum_arg: i32) -> String {
    let fps = tc.fps as i32;
    let drop = tc.flags & AV_TIMECODE_FLAG_DROPFRAME != 0;
    let mut neg = false;
    let mut framenum = i64::from(framenum_arg) + i64::from(tc.start);
    if drop {
        framenum = i64::from(av_timecode_adjust_ntsc_framenum2(framenum as i32, fps));
    }
    if framenum < 0 {
        framenum = -framenum;
        neg = tc.flags & AV_TIMECODE_FLAG_ALLOWNEGATIVE != 0;
    }
    let ff = framenum % i64::from(fps);
    let ss = framenum / i64::from(fps) % 60;
    let mm = framenum / (i64::from(fps) * 60) % 60;
    let mut hh = framenum / (i64::from(fps) * 3600);
    if tc.flags & AV_TIMECODE_FLAG_24HOURSMAX != 0 {
        hh %= 24;
    }
    let ff_len = if fps > 10000 {
        5
    } else if fps > 1000 {
        4
    } else if fps > 100 {
        3
    } else if fps > 10 {
        2
    } else {
        1
    };
    format!(
        "{}{:02}:{:02}:{:02}{}{:0width$}",
        if neg { "-" } else { "" },
        hh,
        mm,
        ss,
        if drop { ';' } else { ':' },
        ff,
        width = ff_len
    )
}
