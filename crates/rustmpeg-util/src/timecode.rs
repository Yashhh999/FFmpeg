//! `libavutil/timecode.c` + `timecode.h`, plus the `ff_timecode_set_smpte`
//! helper from `timecode_internal.c`.
//!
//! Literal port of the SMPTE 12M timecode helpers: BCD packing in
//! [`av_timecode_get_smpte`], the NTSC drop-frame frame-number adjustment
//! (including its unsigned wrap arithmetic), the `%02d` string formatting and
//! the `fps = (num + den/2) / den` frame-rate rounding.
//!
//! Rust mapping: output-parameter C functions return their value
//! (`String` for `char *buf`), and `ff_timecode_set_smpte` returns the
//! `(drop, hh, mm, ss, ff)` tuple. `av_timecode_init*` still fill `tc` and
//! return the C error code.

use crate::char::av_clip;
use crate::error::{averror, AVERROR_INVALIDDATA};
use crate::rational::{av_cmp_q, AVRational};

/// `AV_TIMECODE_STR_SIZE`.
pub const AV_TIMECODE_STR_SIZE: usize = 23;

/// `AV_TIMECODE_FLAG_DROPFRAME`.
pub const AV_TIMECODE_FLAG_DROPFRAME: u32 = 1 << 0;
/// `AV_TIMECODE_FLAG_24HOURSMAX`.
pub const AV_TIMECODE_FLAG_24HOURSMAX: u32 = 1 << 1;
/// `AV_TIMECODE_FLAG_ALLOWNEGATIVE`.
pub const AV_TIMECODE_FLAG_ALLOWNEGATIVE: u32 = 1 << 2;

const EINVAL: i32 = 22;

/// `AVTimecode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVTimecode {
    /// timecode frame start (first base frame number)
    pub start: i32,
    /// flags such as drop frame, +24 hours support, ...
    pub flags: u32,
    /// frame rate in rational form
    pub rate: AVRational,
    /// frame per second; must be consistent with the rate field
    pub fps: u32,
}

/// `int av_timecode_adjust_ntsc_framenum2(int framenum, int fps)`.
///
/// The C expression mixes `9U` (unsigned) with `int`, so the whole sum is
/// computed in `unsigned` and converted back to `int`; the port keeps that
/// wrapping behavior bit-exactly.
#[must_use]
pub fn av_timecode_adjust_ntsc_framenum2(framenum: i32, fps: i32) -> i32 {
    let (drop_frames, frames_per_10mins): (i32, i32);
    if fps != 0 && fps % 30 == 0 {
        drop_frames = fps / 30 * 2;
        frames_per_10mins = fps / 30 * 17982;
    } else {
        return framenum;
    }
    let d = framenum.wrapping_div(frames_per_10mins);
    let m = framenum.wrapping_rem(frames_per_10mins);
    let second = drop_frames
        .wrapping_mul(m.wrapping_sub(drop_frames).wrapping_div(frames_per_10mins / 10));
    (framenum as u32)
        .wrapping_add((9u32.wrapping_mul(drop_frames as u32)).wrapping_mul(d as u32))
        .wrapping_add(second as u32) as i32
}

/// `static unsigned bcd2uint(uint8_t bcd)` (timecode_internal.c).
fn bcd2uint(bcd: u8) -> u32 {
    let low = bcd & 0xf;
    let high = bcd >> 4;
    if low > 9 || high > 9 {
        return 0;
    }
    u32::from(low) + 10 * u32::from(high)
}

/// `void ff_timecode_set_smpte(...)` (timecode_internal.c).
///
/// Returns `(drop, hh, mm, ss, ff)`.
#[must_use]
pub fn ff_timecode_set_smpte(
    rate: AVRational,
    tcsmpte: u32,
    prevent_df: bool,
    skip_field: bool,
) -> (u32, u32, u32, u32, u32) {
    let hh = bcd2uint((tcsmpte & 0x3f) as u8);
    let mm = bcd2uint(((tcsmpte >> 8) & 0x7f) as u8);
    let ss = bcd2uint(((tcsmpte >> 16) & 0x7f) as u8);
    let mut ff = bcd2uint(((tcsmpte >> 24) & 0x3f) as u8);
    let drop = u32::from(tcsmpte & (1 << 30) != 0 && !prevent_df);

    if av_cmp_q(rate, AVRational::new(30, 1)) == 1 {
        ff <<= 1;
        if !skip_field {
            if av_cmp_q(rate, AVRational::new(50, 1)) == 0 {
                ff += u32::from(tcsmpte & (1 << 7) != 0);
            } else {
                ff += u32::from(tcsmpte & (1 << 23) != 0);
            }
        }
    }
    (drop, hh, mm, ss, ff)
}

/// `uint32_t av_timecode_get_smpte_from_framenum(const AVTimecode *tc,
///                                               int framenum)`.
///
/// Panics if `tc.fps == 0` (C divides by zero: undefined behavior).
#[must_use]
pub fn av_timecode_get_smpte_from_framenum(tc: &AVTimecode, framenum: i32) -> u32 {
    let fps = tc.fps;
    let drop = tc.flags & AV_TIMECODE_FLAG_DROPFRAME != 0;
    let mut framenum = framenum.wrapping_add(tc.start);
    if drop {
        framenum = av_timecode_adjust_ntsc_framenum2(framenum, tc.fps as i32);
    }
    // C: ff/ss use unsigned arithmetic (fps is unsigned), mm/hh use the
    // 64-bit signed `fps*60LL`/`fps*3600LL` arithmetic.
    let ff = (framenum as u32 % fps) as i32;
    let ss = ((framenum as u32 / fps) % 60) as i32;
    let mm = ((i64::from(framenum) / (i64::from(fps) * 60)) % 60) as i32;
    let hh = ((i64::from(framenum) / (i64::from(fps) * 3600)) % 24) as i32;
    av_timecode_get_smpte(tc.rate, i32::from(drop), hh, mm, ss, ff)
}

/// `uint32_t av_timecode_get_smpte(AVRational rate, int drop, int hh,
///                                 int mm, int ss, int ff)`.
#[must_use]
pub fn av_timecode_get_smpte(
    rate: AVRational,
    drop: i32,
    hh: i32,
    mm: i32,
    ss: i32,
    ff: i32,
) -> u32 {
    let mut tc = 0u32;
    let mut ff = ff;

    // For SMPTE 12-M timecodes, frame count is a special case if > 30 FPS.
    if av_cmp_q(rate, AVRational::new(30, 1)) == 1 {
        if ff % 2 == 1 {
            if av_cmp_q(rate, AVRational::new(50, 1)) == 0 {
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

/// `char *av_timecode_make_string(const AVTimecode *tc, char *buf,
///                                int framenum_arg)`.
#[must_use]
pub fn av_timecode_make_string(tc: &AVTimecode, framenum_arg: i32) -> String {
    let fps = i64::from(tc.fps);
    let drop = tc.flags & AV_TIMECODE_FLAG_DROPFRAME != 0;
    let mut neg = false;
    let mut framenum = i64::from(framenum_arg) + i64::from(tc.start);
    if drop {
        framenum = i64::from(av_timecode_adjust_ntsc_framenum2(framenum as i32, tc.fps as i32));
    }
    if framenum < 0 {
        framenum = -framenum;
        neg = tc.flags & AV_TIMECODE_FLAG_ALLOWNEGATIVE != 0;
    }
    let ff = (framenum % fps) as i32;
    let ss = (framenum / fps % 60) as i32;
    let mm = (framenum / (fps * 60) % 60) as i32;
    let mut hh = (framenum / (fps * 3600)) as i32;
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

/// `char *av_timecode_make_smpte_tc_string2(char *buf, AVRational rate,
///        uint32_t tcsmpte, int prevent_df, int skip_field)`.
#[must_use]
pub fn av_timecode_make_smpte_tc_string2(
    rate: AVRational,
    tcsmpte: u32,
    prevent_df: bool,
    skip_field: bool,
) -> String {
    let (drop, hh, mm, ss, ff) = ff_timecode_set_smpte(rate, tcsmpte, prevent_df, skip_field);
    format!(
        "{:02}:{:02}:{:02}{}{:02}",
        hh,
        mm,
        ss,
        if drop != 0 { ';' } else { ':' },
        ff
    )
}

/// `char *av_timecode_make_smpte_tc_string(char *buf, uint32_t tcsmpte,
///                                         int prevent_df)`.
#[must_use]
pub fn av_timecode_make_smpte_tc_string(tcsmpte: u32, prevent_df: bool) -> String {
    av_timecode_make_smpte_tc_string2(AVRational::new(30, 1), tcsmpte, prevent_df, true)
}

/// `char *av_timecode_make_mpeg_tc_string(char *buf, uint32_t tc25bit)`.
#[must_use]
pub fn av_timecode_make_mpeg_tc_string(tc25bit: u32) -> String {
    format!(
        "{:02}:{:02}:{:02}{}{:02}",
        tc25bit >> 19 & 0x1f, // 5-bit hours
        tc25bit >> 13 & 0x3f, // 6-bit minutes
        tc25bit >> 6 & 0x3f,  // 6-bit seconds
        // 1-bit drop flag (`tc25bit & 1<<24` in C, precedence: `&` binds last)
        if tc25bit & (1 << 24) != 0 { ';' } else { ':' },
        tc25bit & 0x3f // 6-bit frames
    )
}

/// `static int check_fps(int fps)`.
fn check_fps(fps: i32) -> i32 {
    const SUPPORTED_FPS: [i32; 9] = [24, 25, 30, 48, 50, 60, 100, 120, 150];
    if SUPPORTED_FPS.contains(&fps) { 0 } else { -1 }
}

/// `static int check_timecode(void *log_ctx, AVTimecode *tc)`.
///
/// Upstream logs the errors/warnings; this port has no log context and only
/// returns the codes.
fn check_timecode(tc: &AVTimecode) -> i32 {
    if tc.fps as i32 <= 0 {
        return averror(EINVAL);
    }
    if tc.flags & AV_TIMECODE_FLAG_DROPFRAME != 0 && tc.fps % 30 != 0 {
        return averror(EINVAL);
    }
    let _ = check_fps(tc.fps as i32); // upstream: av_log(AV_LOG_WARNING)
    0
}

/// `static int fps_from_frame_rate(AVRational rate)`.
fn fps_from_frame_rate(rate: AVRational) -> i32 {
    if rate.den == 0 || rate.num == 0 {
        return -1;
    }
    ((i64::from(rate.num) + i64::from(rate.den) / 2) / i64::from(rate.den)) as i32
}

/// `int av_timecode_check_frame_rate(AVRational rate)`.
#[must_use]
pub fn av_timecode_check_frame_rate(rate: AVRational) -> i32 {
    check_fps(fps_from_frame_rate(rate))
}

/// `int av_timecode_init(AVTimecode *tc, AVRational rate, int flags,
///                       int frame_start, void *log_ctx)`.
pub fn av_timecode_init(tc: &mut AVTimecode, rate: AVRational, flags: i32, frame_start: i32) -> i32 {
    *tc = AVTimecode {
        start: frame_start,
        flags: flags as u32,
        rate,
        fps: fps_from_frame_rate(rate) as u32,
    };
    check_timecode(tc)
}

/// `int av_timecode_init_from_components(AVTimecode *tc, AVRational rate,
///     int flags, int hh, int mm, int ss, int ff, void *log_ctx)`.
#[allow(clippy::too_many_arguments)]
pub fn av_timecode_init_from_components(
    tc: &mut AVTimecode,
    rate: AVRational,
    flags: i32,
    hh: i32,
    mm: i32,
    ss: i32,
    ff: i32,
) -> i32 {
    *tc = AVTimecode {
        start: 0,
        flags: flags as u32,
        rate,
        fps: fps_from_frame_rate(rate) as u32,
    };
    let ret = check_timecode(tc);
    if ret < 0 {
        return ret;
    }

    let mut s = i64::from(hh) * 3600 + i64::from(mm) * 60 + i64::from(ss);
    if s != i64::from(s as i32) {
        return averror(EINVAL);
    }
    s = s * i64::from(tc.fps) + i64::from(ff);
    if s != i64::from(s as i32) {
        return averror(EINVAL);
    }
    tc.start = s as i32;

    if tc.flags & AV_TIMECODE_FLAG_DROPFRAME != 0 {
        // adjust frame number
        let tmins = 60 * hh + mm;
        let adj = (tc.fps / 30 * 2).wrapping_mul((tmins - tmins / 10) as u32);
        tc.start = (tc.start as u32).wrapping_sub(adj) as i32;
    }
    0
}

/// C `sscanf(str, "%d:%d:%d%c%d", ...) == 5` helper.
fn sscanf_timecode(s: &str) -> Option<(i32, i32, i32, u8, i32)> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let hh = scan_int(b, &mut i)?;
    if b.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let mm = scan_int(b, &mut i)?;
    if b.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let ss = scan_int(b, &mut i)?;
    let c = *b.get(i)?;
    i += 1;
    let ff = scan_int(b, &mut i)?;
    Some((hh, mm, ss, c, ff))
}

/// C `%d` conversion: skip whitespace, optional sign, decimal digits.
/// Overflow is undefined in C; this port saturates.
fn scan_int(b: &[u8], i: &mut usize) -> Option<i32> {
    let mut p = *i;
    while p < b.len() && matches!(b[p], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        p += 1;
    }
    let mut negative = false;
    if p < b.len() && (b[p] == b'+' || b[p] == b'-') {
        negative = b[p] == b'-';
        p += 1;
    }
    let digits = p;
    let mut v: i64 = 0;
    while p < b.len() && b[p].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add(i64::from(b[p] - b'0'));
        p += 1;
    }
    if p == digits {
        return None;
    }
    *i = p;
    let v = if negative { -v } else { v };
    Some(v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
}

/// `int av_timecode_init_from_string(AVTimecode *tc, AVRational rate,
///                                   const char *str, void *log_ctx)`.
pub fn av_timecode_init_from_string(tc: &mut AVTimecode, rate: AVRational, s: &str) -> i32 {
    let Some((hh, mm, ss, c, ff)) = sscanf_timecode(s) else {
        return AVERROR_INVALIDDATA;
    };
    // drop if ';', '.', ...
    let flags = if c != b':' {
        AV_TIMECODE_FLAG_DROPFRAME as i32
    } else {
        0
    };
    av_timecode_init_from_components(tc, rate, flags, hh, mm, ss, ff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjust_ntsc() {
        // 29.97: drop 2 frame numbers per minute except every 10th minute.
        assert_eq!(av_timecode_adjust_ntsc_framenum2(0, 30), 0);
        assert_eq!(av_timecode_adjust_ntsc_framenum2(1799, 30), 1799);
        assert_eq!(av_timecode_adjust_ntsc_framenum2(1800, 30), 1802);
        assert_eq!(av_timecode_adjust_ntsc_framenum2(17982, 30), 18000);
        // 59.94 (fps=60): 4 dropped frames, 2 * 17982 frames per 10 min
        assert_eq!(av_timecode_adjust_ntsc_framenum2(3600, 60), 3604);
        // non-multiple of 30 untouched
        assert_eq!(av_timecode_adjust_ntsc_framenum2(1234, 25), 1234);
        assert_eq!(av_timecode_adjust_ntsc_framenum2(1234, 0), 1234);
    }

    #[test]
    fn smpte_roundtrip() {
        let tc = av_timecode_get_smpte(AVRational::new(30, 1), 1, 1, 2, 3, 4);
        assert_eq!(tc, 0x4403_0201);
        assert_eq!(av_timecode_make_smpte_tc_string(tc, false), "01:02:03;04");
        assert_eq!(av_timecode_make_smpte_tc_string(tc, true), "01:02:03:04");
        // 50 fps uses the field bit
        let tc = av_timecode_get_smpte(AVRational::new(50, 1), 0, 0, 0, 0, 1);
        assert_eq!(tc & (1 << 7), 1 << 7);
        assert_eq!(av_timecode_make_smpte_tc_string2(AVRational::new(50, 1), tc, false, false), "00:00:00:01");
    }

    #[test]
    fn make_string_basics() {
        let tc = AVTimecode {
            start: 0,
            flags: 0,
            rate: AVRational::new(25, 1),
            fps: 25,
        };
        assert_eq!(av_timecode_make_string(&tc, 0), "00:00:00:00");
        assert_eq!(av_timecode_make_string(&tc, 25), "00:00:01:00");
        assert_eq!(av_timecode_make_string(&tc, 25 * 61), "00:01:01:00");
        assert_eq!(av_timecode_make_string(&tc, 25 * 3600), "01:00:00:00");
        let tc24 = AVTimecode {
            flags: AV_TIMECODE_FLAG_24HOURSMAX,
            ..tc
        };
        assert_eq!(av_timecode_make_string(&tc24, 25 * 3600 * 25), "01:00:00:00");
    }

    #[test]
    fn drop_frame_strings() {
        let tc = AVTimecode {
            start: 0,
            flags: AV_TIMECODE_FLAG_DROPFRAME,
            rate: AVRational::new(30000, 1001),
            fps: 30,
        };
        // 00:00:59;29 stays, then 00:01:00;02 (frame numbers 00/01 skipped)
        assert_eq!(av_timecode_make_string(&tc, 1799), "00:00:59;29");
        assert_eq!(av_timecode_make_string(&tc, 1800), "00:01:00;02");
        assert_eq!(av_timecode_make_string(&tc, 17982), "00:10:00;00");
    }

    #[test]
    fn mpeg_tc_string() {
        // hh=01 mm=02 ss=03 ff=04 drop=1
        let tc = (1 << 19) | (2 << 13) | (3 << 6) | 4 | (1 << 24);
        assert_eq!(av_timecode_make_mpeg_tc_string(tc), "01:02:03;04");
        let tc = (1 << 19) | (2 << 13) | (3 << 6) | 4;
        assert_eq!(av_timecode_make_mpeg_tc_string(tc), "01:02:03:04");
    }

    #[test]
    fn init_and_parse() {
        let mut tc = AVTimecode::default();
        assert_eq!(av_timecode_init(&mut tc, AVRational::new(25, 1), 0, 7), 0);
        assert_eq!(tc.fps, 25);
        assert_eq!(tc.start, 7);
        assert_eq!(av_timecode_init(&mut tc, AVRational::new(0, 0), 0, 0), averror(EINVAL));
        assert_eq!(
            av_timecode_init(&mut tc, AVRational::new(25, 1), AV_TIMECODE_FLAG_DROPFRAME as i32, 0),
            averror(EINVAL)
        );
        assert_eq!(av_timecode_check_frame_rate(AVRational::new(25, 1)), 0);
        assert_eq!(av_timecode_check_frame_rate(AVRational::new(26000, 1000)), -1);

        let mut tc = AVTimecode::default();
        assert_eq!(
            av_timecode_init_from_string(&mut tc, AVRational::new(30, 1), "01:02:03;04"),
            0
        );
        assert_eq!(tc.start, 111_582);
        assert_eq!(av_timecode_make_string(&tc, 0), "01:02:03;04");
        assert_eq!(
            av_timecode_init_from_string(&mut tc, AVRational::new(30, 1), "bogus"),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn init_from_components_overflow() {
        let mut tc = AVTimecode::default();
        assert_eq!(
            av_timecode_init_from_components(&mut tc, AVRational::new(25, 1), 0, 0, 0, 100_000_000, 0),
            averror(EINVAL)
        );
    }
}
