//! `libavutil/parseutils.c` + `parseutils.h`: misc parsing helpers.
//!
//! Ported literally from FFmpeg release/9.1:
//!
//! * `av_small_strptime()` with the exact `%H %J %M %S %Y %m %d %T %b %B %h %%`
//!   grammar, whitespace collapsing and per-field digit limits;
//! * `av_timegm()` (days-from-civil formula, saturation documented below);
//! * `av_parse_time()` for both the duration and the date/time grammar,
//!   including `ms`/`us`/`s` suffixes, fraction digits and the signed UTC
//!   offset forms;
//! * `av_find_info_tag()` with the 127-byte tag truncation;
//! * `av_get_known_color_name()` over the shared color table.
//!
//! Already delivered by the `opt.c` port and re-exported here (single
//! definition): `av_parse_ratio`, `av_parse_video_size`, `av_parse_video_rate`
//! and `av_parse_color`.
//!
//! Documented limits of the safe port:
//! * `mktime()`/`localtime_r()` do not exist in safe `std`: for `is_utc == 0`
//!   input the date is still interpreted as UTC (the `Z` and `±HH:MM` paths
//!   are exact). `av_timegm` is exact for any `i64`-range `time_t` (on a
//!   32-bit `time_t` C saturates; Rust `i64` does not).
//! * `av_find_info_tag` writes into an unbounded `String`; C truncates at
//!   `arg_size - 1`.

pub use crate::opt::{av_parse_color, av_parse_ratio, av_parse_video_rate, av_parse_video_size};

use crate::avstring::{av_isspace, av_strncasecmp};
use crate::error::averror;

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

/// `struct tm` as used by `av_small_strptime`/`av_parse_time` (all fields are
/// `int` in C, in the same order).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tm {
    pub tm_sec: i32,
    pub tm_min: i32,
    pub tm_hour: i32,
    pub tm_mday: i32,
    pub tm_mon: i32,
    pub tm_year: i32,
    pub tm_wday: i32,
    pub tm_yday: i32,
    pub tm_isdst: i32,
}

/// `static const char *months[12]`.
const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

/// `const char *av_get_known_color_name(int color_idx, const uint8_t **rgbp)`.
///
/// Returns `(name, rgb)` for an index inside the color table.
#[must_use]
pub fn av_get_known_color_name(color_idx: usize) -> Option<(&'static str, [u8; 3])> {
    crate::opt::COLOR_TABLE
        .get(color_idx)
        .map(|&(name, rgb)| (name, rgb))
}

/// `static int date_get_num(const char **pp, int n_min, int n_max,
///                          int len_max)`.
///
/// Returns `None` for the C `-1` error.
fn date_get_num(p: &mut &str, n_min: i32, n_max: i32, len_max: usize) -> Option<i32> {
    let bytes = p.as_bytes();
    let mut i = 0usize;
    let mut val = 0i32;
    while i < len_max {
        let c = bytes.get(i).copied().unwrap_or(0);
        if !c.is_ascii_digit() {
            break;
        }
        val = val.wrapping_mul(10).wrapping_add(i32::from(c - b'0'));
        i += 1;
    }
    if i == 0 {
        return None; // no number read
    }
    if val < n_min || val > n_max {
        return None;
    }
    *p = &p[i..];
    Some(val)
}

/// `static int date_get_month(const char **pp)`.
fn date_get_month(p: &mut &str) -> Option<i32> {
    for (i, month) in MONTHS.iter().enumerate() {
        if av_strncasecmp(p, month, 3) == 0 {
            let mo_full = &month[3..];
            let len = mo_full.len();
            *p = &p[3..];
            if len > 0 && av_strncasecmp(p, mo_full, len) == 0 {
                *p = &p[len..];
            }
            return Some(i as i32);
        }
    }
    None
}

/// `char *av_small_strptime(const char *p, const char *fmt, struct tm *dt)`.
///
/// Returns the unparsed remainder (C's returned pointer) or `None`.
pub fn av_small_strptime<'a>(p: &'a str, fmt: &str, dt: &mut Tm) -> Option<&'a str> {
    let mut p = p;
    let fbytes = fmt.as_bytes();
    let mut fi = 0usize;
    while fi < fbytes.len() {
        let c = fbytes[fi];
        fi += 1;
        if c != b'%' {
            if av_isspace(c) {
                while p.as_bytes().first().is_some_and(|&b| av_isspace(b)) {
                    p = &p[1..];
                }
            } else if p.as_bytes().first().copied().unwrap_or(0) != c {
                return None;
            } else {
                p = &p[1..];
            }
            continue;
        }
        let c = *fbytes.get(fi)?;
        fi += 1;
        match c {
            b'H' | b'J' => {
                let val = date_get_num(
                    &mut p,
                    0,
                    if c == b'H' { 23 } else { i32::MAX },
                    if c == b'H' { 2 } else { 4 },
                )?;
                dt.tm_hour = val;
            }
            b'M' => {
                dt.tm_min = date_get_num(&mut p, 0, 59, 2)?;
            }
            b'S' => {
                dt.tm_sec = date_get_num(&mut p, 0, 59, 2)?;
            }
            b'Y' => {
                dt.tm_year = date_get_num(&mut p, 0, 9999, 4)? - 1900;
            }
            b'm' => {
                dt.tm_mon = date_get_num(&mut p, 1, 12, 2)? - 1;
            }
            b'd' => {
                dt.tm_mday = date_get_num(&mut p, 1, 31, 2)?;
            }
            b'T' => {
                p = av_small_strptime(p, "%H:%M:%S", dt)?;
            }
            b'b' | b'B' | b'h' => {
                dt.tm_mon = date_get_month(&mut p)?;
            }
            b'%' => {
                if p.as_bytes().first() != Some(&b'%') {
                    return None;
                }
                p = &p[1..];
            }
            _ => return None,
        }
    }
    Some(p)
}

/// `time_t av_timegm(struct tm *tm)`.
///
/// The C saturation branch only triggers when `time_t` is narrower than
/// `int64_t`; this port has an `i64` result, so it returns the exact value.
#[must_use]
pub fn av_timegm(tm: &Tm) -> i64 {
    let mut y = i64::from(tm.tm_year) + 1900;
    let mut m = i64::from(tm.tm_mon) + 1;
    let d = i64::from(tm.tm_mday);
    if m < 3 {
        m += 12;
        y -= 1;
    }
    let mut t = 86400i64 * (d + (153 * m - 457) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 719469);
    t += 3600 * i64::from(tm.tm_hour) + 60 * i64::from(tm.tm_min) + i64::from(tm.tm_sec);
    t
}

/// Current time in microseconds (`av_gettime()`).
fn now_micros() -> i64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_micros().min(i64::MAX as u128) as i64,
        Err(e) => -(e.duration().as_micros().min(i64::MAX as u128) as i64),
    }
}

/// Days since 1970-01-01 from a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Civil date from days since 1970-01-01.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `gmtime_r()` equivalent in UTC.
fn utc_gmtime(secs: i64) -> Tm {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    Tm {
        tm_sec: (rem % 60) as i32,
        tm_min: ((rem / 60) % 60) as i32,
        tm_hour: (rem / 3600) as i32,
        tm_mday: d as i32,
        tm_mon: (m - 1) as i32,
        tm_year: (y - 1900) as i32,
        tm_wday: ((days + 4).rem_euclid(7)) as i32,
        tm_yday: (days - days_from_civil(y, 1, 1)) as i32,
        tm_isdst: 0,
    }
}

/// C `strtoll(s, &end, 10)` over the whole string: `(value, end_offset,
/// range_error)`. `end_offset == 0` means no conversion.
fn strtoll_10(s: &str) -> (i64, usize, bool) {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && av_isspace(b[i]) {
        i += 1;
    }
    let mut negative = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        negative = b[i] == b'-';
        i += 1;
    }
    let digits = i;
    let mut acc: i128 = 0;
    let mut overflow = false;
    while i < b.len() && b[i].is_ascii_digit() {
        acc = acc * 10 + i128::from(b[i] - b'0');
        if acc > i128::from(i64::MAX) + 1 {
            overflow = true;
            acc = i128::from(i64::MAX) + 1;
        }
        i += 1;
    }
    if i == digits {
        return (0, 0, false);
    }
    let v = if negative { -acc } else { acc };
    let range = overflow
        || v > i128::from(i64::MAX)
        || v < i128::from(i64::MIN);
    let v = if range {
        if negative { i64::MIN } else { i64::MAX }
    } else {
        v as i64
    };
    (v, i, range)
}

/// `int av_parse_time(int64_t *timeval, const char *timestr, int duration)`.
///
/// Returns 0 on success, `AVERROR(EINVAL)` / `AVERROR(ERANGE)` otherwise and
/// stores microseconds in `timeval` (C stores `INT64_MIN` first, which this
/// port also does).
pub fn av_parse_time(timeval: &mut i64, timestr: &str, duration: bool) -> i32 {
    let mut dt = Tm::default();
    let mut today = false;
    let mut negative = false;
    let mut microseconds: i64 = 0;
    let mut suffix: i64 = 1_000_000;
    *timeval = i64::MIN;

    let mut p: &str = timestr;
    let mut t: i64 = 0;
    let mut q: Option<&str>;

    if !duration {
        let now64 = now_micros();
        if crate::opt::av_strcasecmp(timestr, "now") == 0 {
            *timeval = now64;
            return 0;
        }
        const DATE_FMT: [&str; 2] = ["%Y - %m - %d", "%Y%m%d"];
        q = None;
        for fmt in DATE_FMT {
            q = av_small_strptime(p, fmt, &mut dt);
            if q.is_some() {
                break;
            }
        }
        if q.is_none() {
            today = true;
            q = Some(p);
        }
        p = q.unwrap_or(p);

        if p.starts_with('T') || p.starts_with('t') {
            p = &p[1..];
        } else {
            while p.as_bytes().first().is_some_and(|&b| av_isspace(b)) {
                p = &p[1..];
            }
        }

        const TIME_FMT: [&str; 2] = ["%H:%M:%S", "%H%M%S"];
        q = None;
        for fmt in TIME_FMT {
            q = av_small_strptime(p, fmt, &mut dt);
            if q.is_some() {
                break;
            }
        }
    } else {
        if p.starts_with('-') {
            negative = true;
            p = &p[1..];
        }
        q = av_small_strptime(p, "%J:%M:%S", &mut dt);
        if q.is_none() {
            q = av_small_strptime(p, "%M:%S", &mut dt);
            dt.tm_hour = 0;
        }
        if q.is_none() {
            let (v, consumed, range) = strtoll_10(p);
            if consumed == 0 {
                return averror(EINVAL);
            }
            if range {
                return averror(ERANGE);
            }
            t = v;
            q = Some(&p[consumed..]);
        } else {
            t = i64::from(dt.tm_hour) * 3600 + i64::from(dt.tm_min) * 60 + i64::from(dt.tm_sec);
        }
    }

    let mut q = match q {
        Some(q) => q,
        None => return averror(EINVAL),
    };

    // .m... fraction
    if q.starts_with('.') {
        q = &q[1..];
        let mut n: i64 = 100_000;
        while n >= 1 {
            match q.as_bytes().first() {
                Some(c) if c.is_ascii_digit() => {
                    microseconds += n * i64::from(c - b'0');
                    q = &q[1..];
                }
                _ => break,
            }
            n /= 10;
        }
        while q.as_bytes().first().is_some_and(|c| c.is_ascii_digit()) {
            q = &q[1..];
        }
    }

    if duration {
        if q.starts_with("ms") {
            suffix = 1000;
            microseconds /= 1000;
            q = &q[2..];
        } else if q.starts_with("us") {
            suffix = 1;
            microseconds = 0;
            q = &q[2..];
        } else if q.starts_with('s') {
            q = &q[1..];
        }
    } else {
        let mut is_utc = q.starts_with('Z') || q.starts_with('z');
        let mut tzoffset = 0i64;
        if is_utc {
            q = &q[1..];
        }
        if !today && !is_utc && (q.starts_with('+') || q.starts_with('-')) {
            let mut tz = Tm::default();
            let sign: i64 = if q.starts_with('+') { -1 } else { 1 };
            q = &q[1..];
            const TZ_FMT: [&str; 3] = ["%H:%M", "%H%M", "%H"];
            let mut tq = None;
            for fmt in TZ_FMT {
                tq = av_small_strptime(q, fmt, &mut tz);
                if tq.is_some() {
                    break;
                }
            }
            q = match tq {
                Some(x) => x,
                None => return averror(EINVAL),
            };
            tzoffset = sign * (i64::from(tz.tm_hour) * 60 + i64::from(tz.tm_min)) * 60;
            is_utc = true;
        }
        if today {
            // C: is_utc ? gmtime_r(&now) : localtime_r(&now). Local time is
            // not available in safe std; UTC is used for both.
            let now = now_micros() / 1_000_000;
            let mut dt2 = utc_gmtime(now);
            dt2.tm_hour = dt.tm_hour;
            dt2.tm_min = dt.tm_min;
            dt2.tm_sec = dt.tm_sec;
            dt = dt2;
        }
        dt.tm_isdst = if is_utc { 0 } else { -1 };
        // C: is_utc ? av_timegm(&dt) : mktime(&dt)  (mktime unavailable here)
        t = av_timegm(&dt) + tzoffset;
    }

    // Check that we are at the end of the string.
    if !q.is_empty() {
        return averror(EINVAL);
    }

    if i64::MAX / suffix < t || t < i64::MIN / suffix {
        return averror(ERANGE);
    }
    t = t.wrapping_mul(suffix);
    if i64::MAX - microseconds < t {
        return averror(ERANGE);
    }
    t = t.wrapping_add(microseconds);
    if t == i64::MIN && negative {
        return averror(ERANGE);
    }
    *timeval = if negative { -t } else { t };
    0
}

/// `int av_find_info_tag(char *arg, int arg_size, const char *tag1,
///                       const char *info)`.
///
/// `arg` is the output string (the C buffer, unbounded here); the tag name is
/// still truncated at 127 bytes exactly like the C local `tag[128]`.
pub fn av_find_info_tag(arg: &mut String, tag1: &str, info: &str) -> bool {
    let ib = info.as_bytes();
    let mut p = 0usize;
    if ib.first() == Some(&b'?') {
        p += 1;
    }
    loop {
        let mut tag: Vec<u8> = Vec::new();
        while p < ib.len() && ib[p] != 0 && ib[p] != b'=' && ib[p] != b'&' {
            if tag.len() < 127 {
                tag.push(ib[p]);
            }
            p += 1;
        }
        let mut out: Vec<u8> = Vec::new();
        if ib.get(p) == Some(&b'=') {
            p += 1;
            while p < ib.len() && ib[p] != b'&' && ib[p] != 0 {
                if ib[p] == b'+' {
                    out.push(b' ');
                } else {
                    out.push(ib[p]);
                }
                p += 1;
            }
        }
        *arg = String::from_utf8_lossy(&out).into_owned();
        if tag == tag1.as_bytes() {
            return true;
        }
        if ib.get(p) != Some(&b'&') {
            break;
        }
        p += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_names() {
        assert_eq!(av_get_known_color_name(0), Some(("AliceBlue", [0xF0, 0xF8, 0xFF])));
        assert_eq!(av_get_known_color_name(7), Some(("Black", [0, 0, 0])));
        assert_eq!(av_get_known_color_name(140), None);
    }

    #[test]
    fn small_strptime_date() {
        let mut dt = Tm::default();
        let rest = av_small_strptime("2024-02-29T12:34:56", "%Y-%m-%dT%H:%M:%S", &mut dt);
        assert_eq!(rest, Some(""));
        assert_eq!(
            dt,
            Tm {
                tm_year: 124,
                tm_mon: 1,
                tm_mday: 29,
                tm_hour: 12,
                tm_min: 34,
                tm_sec: 56,
                ..Tm::default()
            }
        );
        let mut dt = Tm::default();
        assert_eq!(av_small_strptime("2024 - 02 - 29", "%Y - %m - %d", &mut dt), Some(""));
        assert_eq!((dt.tm_year, dt.tm_mon, dt.tm_mday), (124, 1, 29));
        let mut dt = Tm::default();
        assert_eq!(av_small_strptime("12:34:56", "%T", &mut dt), Some(""));
        assert_eq!((dt.tm_hour, dt.tm_min, dt.tm_sec), (12, 34, 56));
        let mut dt = Tm::default();
        assert_eq!(av_small_strptime("feb 29", "%b %d", &mut dt), Some(""));
        assert_eq!((dt.tm_mon, dt.tm_mday), (1, 29));
        // ranges are enforced
        let mut dt = Tm::default();
        assert_eq!(av_small_strptime("25:00:00", "%H:%M:%S", &mut dt), None);
        // whitespace in the format matches any run of whitespace
        let mut dt = Tm::default();
        assert_eq!(av_small_strptime("2024   01", "%Y %m", &mut dt), Some(""));
        // %Y does not skip leading whitespace (date_get_num has no ws skip)
        let mut dt = Tm::default();
        assert_eq!(av_small_strptime("  2024 01", "%Y %m", &mut dt), None);
    }

    #[test]
    fn timegm_epochs() {
        let tm = Tm {
            tm_year: 70,
            tm_mon: 0,
            tm_mday: 1,
            ..Tm::default()
        };
        assert_eq!(av_timegm(&tm), 0);
        let tm = Tm {
            tm_year: 70,
            tm_mon: 0,
            tm_mday: 2,
            tm_hour: 3,
            tm_min: 4,
            tm_sec: 5,
            ..Tm::default()
        };
        assert_eq!(av_timegm(&tm), 86400 + 3 * 3600 + 4 * 60 + 5);
        // 2000-02-29 12:00:00 UTC
        let tm = Tm {
            tm_year: 100,
            tm_mon: 1,
            tm_mday: 29,
            tm_hour: 12,
            ..Tm::default()
        };
        assert_eq!(av_timegm(&tm), 951_825_600);
        // round-trip against utc_gmtime
        for secs in [0i64, 1, -1, 951_825_600, 1_700_000_000, -86_400 * 365] {
            let tm = utc_gmtime(secs);
            assert_eq!(av_timegm(&tm), secs, "secs={secs}");
        }
    }

    #[test]
    fn parse_time_durations() {
        let mut v = 0i64;
        assert_eq!(av_parse_time(&mut v, "00:01:02.5", true), 0);
        assert_eq!(v, 62_500_000);
        assert_eq!(av_parse_time(&mut v, "1:02.5", true), 0);
        assert_eq!(v, 62_500_000);
        assert_eq!(av_parse_time(&mut v, "62.5", true), 0);
        assert_eq!(v, 62_500_000);
        assert_eq!(av_parse_time(&mut v, "-1.5", true), 0);
        assert_eq!(v, -1_500_000);
        assert_eq!(av_parse_time(&mut v, "100ms", true), 0);
        assert_eq!(v, 100_000);
        assert_eq!(av_parse_time(&mut v, "100us", true), 0);
        assert_eq!(v, 100);
        assert_eq!(av_parse_time(&mut v, "100s", true), 0);
        assert_eq!(v, 100_000_000);
        assert_eq!(av_parse_time(&mut v, ".5", true), averror(EINVAL));
        assert_eq!(v, i64::MIN);
        assert_eq!(av_parse_time(&mut v, "123abc", true), averror(EINVAL));
        // %J allows up to 4 hour digits
        assert_eq!(av_parse_time(&mut v, "1234:00:00", true), 0);
        assert_eq!(v, 1234 * 3600 * 1_000_000);
        // a 5th hour digit is not consumed: the remainder makes it invalid
        assert_eq!(av_parse_time(&mut v, "12345:00:00", true), averror(EINVAL));
        assert_eq!(av_parse_time(&mut v, "99999999999999999999999999", true), averror(ERANGE));
    }

    #[test]
    fn parse_time_absolute_utc() {
        let mut v = 0i64;
        assert_eq!(av_parse_time(&mut v, "1970-01-01T00:00:00Z", false), 0);
        assert_eq!(v, 0);
        assert_eq!(av_parse_time(&mut v, "1970-01-01 00:00:01Z", false), 0);
        assert_eq!(v, 1_000_000);
        assert_eq!(av_parse_time(&mut v, "20240101T000000Z", false), 0);
        assert_eq!(v, 1_704_067_200 * 1_000_000);
        assert_eq!(av_parse_time(&mut v, "1970-01-01T00:00:00+01:00", false), 0);
        assert_eq!(v, -3600 * 1_000_000);
        assert_eq!(av_parse_time(&mut v, "1970-01-01T00:00:00-01:30", false), 0);
        assert_eq!(v, 5400 * 1_000_000);
        assert_eq!(av_parse_time(&mut v, "1970-01-01", false), averror(EINVAL));
        assert_eq!(av_parse_time(&mut v, "1970-01-01T00:00:00Zx", false), averror(EINVAL));
    }

    #[test]
    fn info_tag() {
        let mut arg = String::new();
        assert!(av_find_info_tag(&mut arg, "foo", "?foo=bar&baz=qux"));
        assert_eq!(arg, "bar");
        assert!(av_find_info_tag(&mut arg, "baz", "?foo=bar&baz=qu+x"));
        assert_eq!(arg, "qu x");
        assert!(!av_find_info_tag(&mut arg, "nope", "?foo=bar"));
        // C still wrote the last pair's value into arg before returning 0.
        assert_eq!(arg, "bar");
        assert!(av_find_info_tag(&mut arg, "a", "a=1"));
        assert_eq!(arg, "1");
    }
}
