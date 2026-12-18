//! `libavutil/log.c` + `log.h`: the AVClass logging system.
//!
//! Literal port of FFmpeg 9.1 `libavutil/log.c` (532 lines): the log level and
//! flag state, `av_log_format_line2()` (prefix/level/time assembly through
//! [`AVBPrint`]), the default callback with ANSI colorization and repeated
//! message skipping, and the `avpriv_request_sample()` /
//! `avpriv_report_missing_feature()` helpers.
//!
//! # Rust model
//!
//! * The variadic `av_log()` / `av_vlog()` take an already formatted message
//!   (`&str`); `av_log_format_line2()` receives that message instead of a
//!   `va_list`. `av_log_set_callback()` takes a `fn(Option<&OptObject>, i32,
//!   &str)`.
//! * `AVClass *avcl` is an [`OptObject`](crate::opt::OptObject), the crate's
//!   model of an AVOptions-enabled struct, so `av_default_item_name()` and
//!   `av_default_get_category()` are exact.
//! * `AV_LOG_*` and `AV_LOG_C()` are plain constants; the level/flag globals
//!   are atomics like the C `_Atomic` ones.
//!
//! # Documented limits
//!
//! * Format-string expansion happens before the call (Rust has no C varargs);
//!   a `%` in a message is therefore printed literally, where C would treat it
//!   as a conversion.
//! * `AVClass.get_category` and `parent_log_context_offset` are not fields of
//!   the crate's [`AVClass`](crate::opt::AVClass); the default category path is
//!   ported and parent contexts are not displayed.
//! * The Windows console path (`SetConsoleTextAttribute`) needs Win32 calls,
//!   so color output always uses the ANSI path; `use_color` detection uses
//!   `IsTerminal` and the `AV_LOG_FORCE_*`/`TERM` environment like C.
//! * `format_date_now()` formats UTC (Rust std has no `localtime`); it is only
//!   used when `AV_LOG_PRINT_TIME`/`AV_LOG_PRINT_DATETIME` is set.

use std::io::{IsTerminal, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::bprint::{AV_BPRINT_SIZE_AUTOMATIC, AVBPrint};
use crate::opt::{OptObject, class_category};
use crate::parseutils::Tm;

// ------------------------------------------------------------------ levels

/// Print no output.
pub const AV_LOG_QUIET: i32 = -8;
/// Something went really wrong and we will crash now.
pub const AV_LOG_PANIC: i32 = 0;
/// Something went wrong and recovery is not possible.
pub const AV_LOG_FATAL: i32 = 8;
/// Something went wrong and cannot losslessly be recovered.
pub const AV_LOG_ERROR: i32 = 16;
/// Something somehow does not look correct.
pub const AV_LOG_WARNING: i32 = 24;
/// Standard information.
pub const AV_LOG_INFO: i32 = 32;
/// Detailed information.
pub const AV_LOG_VERBOSE: i32 = 40;
/// Stuff which is only useful for libav* developers.
pub const AV_LOG_DEBUG: i32 = 48;
/// Extremely verbose debugging, useful for libav* development.
pub const AV_LOG_TRACE: i32 = 56;

/// `AV_LOG_MAX_OFFSET`.
pub const AV_LOG_MAX_OFFSET: i32 = AV_LOG_TRACE - AV_LOG_QUIET;

/// `AV_LOG_C(x)`: extra color for extended debugging sessions.
#[must_use]
pub const fn av_log_c(x: i32) -> i32 {
    x << 8
}

/// `AV_LOG_SKIP_REPEATED`.
pub const AV_LOG_SKIP_REPEATED: i32 = 1;
/// `AV_LOG_PRINT_LEVEL`.
pub const AV_LOG_PRINT_LEVEL: i32 = 2;
/// `AV_LOG_PRINT_TIME`.
pub const AV_LOG_PRINT_TIME: i32 = 4;
/// `AV_LOG_PRINT_DATETIME`.
pub const AV_LOG_PRINT_DATETIME: i32 = 8;

static AV_LOG_LEVEL: AtomicI32 = AtomicI32::new(AV_LOG_INFO);
static AV_LOG_FLAGS: AtomicI32 = AtomicI32::new(0);

/// `av_log_get_level()`.
#[must_use]
pub fn av_log_get_level() -> i32 {
    AV_LOG_LEVEL.load(Ordering::Relaxed)
}

/// `av_log_set_level()`.
pub fn av_log_set_level(level: i32) {
    AV_LOG_LEVEL.store(level, Ordering::Relaxed);
}

/// `av_log_get_flags()`.
#[must_use]
pub fn av_log_get_flags() -> i32 {
    AV_LOG_FLAGS.load(Ordering::Relaxed)
}

/// `av_log_set_flags()`.
pub fn av_log_set_flags(arg: i32) {
    AV_LOG_FLAGS.store(arg, Ordering::Relaxed);
}

// ---------------------------------------------------------------- AVClass

/// `av_default_item_name()`: the class name.
#[must_use]
pub fn av_default_item_name(obj: &OptObject) -> &'static str {
    obj.class().class_name
}

/// `av_default_get_category()`.
#[must_use]
pub fn av_default_get_category(obj: &OptObject) -> i32 {
    obj.class().category
}

/// `get_category()`: the category shifted by 16, or NA+16 for old classes.
#[must_use]
pub fn get_category(obj: &OptObject) -> i32 {
    let avc = obj.class();
    if (avc.version & 0xFF) < 100
        || avc.version < (51 << 16 | 59 << 8)
        || avc.category >= class_category::NB
    {
        return class_category::NA + 16;
    }
    // avc->get_category is not modeled; the crate's AVClass only has category.
    avc.category + 16
}

/// `item_name()`: the class' custom name callback or the class name.
#[must_use]
pub fn item_name(obj: &OptObject) -> String {
    match obj.class().item_name {
        Some(f) => f(obj),
        None => av_default_item_name(obj).to_string(),
    }
}

/// `get_level_str()`.
#[must_use]
pub fn get_level_str(level: i32) -> &'static str {
    match level {
        AV_LOG_QUIET => "quiet",
        AV_LOG_DEBUG => "debug",
        AV_LOG_TRACE => "trace",
        AV_LOG_VERBOSE => "verbose",
        AV_LOG_INFO => "info",
        AV_LOG_WARNING => "warning",
        AV_LOG_ERROR => "error",
        AV_LOG_FATAL => "fatal",
        AV_LOG_PANIC => "panic",
        _ => "",
    }
}

/// `sanitize()`: replace control characters by `'?'` (stops at NUL).
pub fn sanitize(line: &mut [u8]) {
    for c in line.iter_mut() {
        if *c == 0 {
            break;
        }
        if *c < 0x08 || (*c > 0x0D && *c < 0x20) {
            *c = b'?';
        }
    }
}

// ------------------------------------------------------------ time helper

/// `av_gettime()` equivalent: microseconds since the epoch.
fn av_gettime() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_micros()).unwrap_or(i64::MAX),
        Err(e) => -i64::try_from(e.duration().as_micros()).unwrap_or(i64::MAX),
    }
}

/// Days-from-civil inverse (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (y + i64::from(m <= 2), m, d)
}

/// UTC broken-down time for a Unix timestamp (C uses `localtime_r`).
fn utc_tm(time_s: i64) -> Tm {
    const MDAY: [i32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let days = time_s.div_euclid(86_400);
    let secs = time_s.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let mut yday = 0i32;
    for (i, m) in MDAY.iter().enumerate() {
        if (i as i64) + 1 < month {
            yday += m + i32::from(i == 1 && leap);
        }
    }
    yday += day as i32 - 1;
    Tm {
        tm_sec: (secs % 60) as i32,
        tm_min: ((secs / 60) % 60) as i32,
        tm_hour: (secs / 3600) as i32,
        tm_mday: day as i32,
        tm_mon: month as i32 - 1,
        tm_year: year as i32 - 1900,
        // 1970-01-01 was a Thursday (4).
        tm_wday: (days + 4).rem_euclid(7) as i32,
        tm_yday: yday,
        tm_isdst: 0,
    }
}

/// `format_date_now()`.
fn format_date_now(bp_time: &mut AVBPrint, include_date: bool) {
    let time_us = av_gettime();
    let time_ms = time_us / 1000;
    let time_s = time_ms / 1000;
    let millisec = time_ms - time_s * 1000;
    let tm = utc_tm(time_s);
    if include_date {
        bp_time.av_bprint_strftime("%Y-%m-%d ", &tm);
    }
    bp_time.av_bprint_strftime("%H:%M:%S", &tm);
    bp_time.av_bprintf(format_args!(".{millisec:03} "));
}

// --------------------------------------------------------------- coloring

/// `color[]` from log.c (levels then class categories).
const fn color_table() -> [u32; 16 + 46] {
    let mut c = [0u32; 16 + 46];
    c[(AV_LOG_PANIC / 8) as usize] = 52 << 16 | 196 << 8 | 0x41;
    c[(AV_LOG_FATAL / 8) as usize] = 208 << 8 | 0x41;
    c[(AV_LOG_ERROR / 8) as usize] = 196 << 8 | 0x11;
    c[(AV_LOG_WARNING / 8) as usize] = 226 << 8 | 0x03;
    c[(AV_LOG_INFO / 8) as usize] = 253 << 8 | 0x09;
    c[(AV_LOG_VERBOSE / 8) as usize] = 40 << 8 | 0x02;
    c[(AV_LOG_DEBUG / 8) as usize] = 34 << 8 | 0x02;
    c[(AV_LOG_TRACE / 8) as usize] = 34 << 8 | 0x07;
    c[(16 + class_category::NA) as usize] = 250 << 8 | 0x09;
    c[(16 + class_category::INPUT) as usize] = 219 << 8 | 0x15;
    c[(16 + class_category::OUTPUT) as usize] = 201 << 8 | 0x05;
    c[(16 + class_category::MUXER) as usize] = 213 << 8 | 0x15;
    c[(16 + class_category::DEMUXER) as usize] = 207 << 8 | 0x05;
    c[(16 + class_category::ENCODER) as usize] = 51 << 8 | 0x16;
    c[(16 + class_category::DECODER) as usize] = 39 << 8 | 0x06;
    c[(16 + class_category::FILTER) as usize] = 155 << 8 | 0x12;
    c[(16 + class_category::BITSTREAM_FILTER) as usize] = 192 << 8 | 0x14;
    c[(16 + class_category::SWSCALER) as usize] = 153 << 8 | 0x14;
    c[(16 + class_category::SWRESAMPLER) as usize] = 147 << 8 | 0x14;
    c[(16 + class_category::HWDEVICE) as usize] = 214 << 8 | 0x13;
    c[(16 + class_category::DEVICE_VIDEO_OUTPUT) as usize] = 213 << 8 | 0x15;
    c[(16 + class_category::DEVICE_VIDEO_INPUT) as usize] = 207 << 8 | 0x05;
    c[(16 + class_category::DEVICE_AUDIO_OUTPUT) as usize] = 213 << 8 | 0x15;
    c[(16 + class_category::DEVICE_AUDIO_INPUT) as usize] = 207 << 8 | 0x05;
    c[(16 + class_category::DEVICE_OUTPUT) as usize] = 213 << 8 | 0x15;
    c[(16 + class_category::DEVICE_INPUT) as usize] = 207 << 8 | 0x05;
    c
}

const COLOR: [u32; 16 + 46] = color_table();

static USE_COLOR: AtomicI32 = AtomicI32::new(-1);

/// `check_color_terminal()`.
fn check_color_terminal() -> i32 {
    let term = std::env::var("TERM").ok();
    let mut use_color = if std::env::var_os("AV_LOG_FORCE_NOCOLOR").is_some() {
        0
    } else if std::env::var_os("AV_LOG_FORCE_COLOR").is_some() {
        1
    } else {
        i32::from(std::io::stderr().is_terminal())
    };
    if std::env::var_os("AV_LOG_FORCE_256COLOR").is_some()
        || term.is_some_and(|t| t.contains("256color"))
    {
        use_color *= 256;
    }
    use_color
}

fn use_color() -> i32 {
    let cached = USE_COLOR.load(Ordering::Relaxed);
    if cached >= 0 {
        return cached;
    }
    let computed = check_color_terminal();
    USE_COLOR.store(computed, Ordering::Relaxed);
    computed
}

/// `ansi_fputs()` as a byte string (the C function writes it to stderr).
fn ansi_string(level: i32, tint: u32, s: &[u8], local_use_color: i32, use_color: i32) -> Vec<u8> {
    let mut out = Vec::new();
    let idx = usize::try_from(level).ok().filter(|i| *i < COLOR.len());
    let color = idx.map_or(0, |i| COLOR[i]);
    if local_use_color == 1 {
        let mut intensity = (color >> 4) & 15;
        let fg = color & 15;
        if cfg!(windows) && level == AV_LOG_WARNING / 8 {
            // Piped stderr is 8-color ANSI; match the Windows console color.
            intensity = 1;
        }
        out.extend_from_slice(format!("\x1b[{intensity};3{fg}m").as_bytes());
        out.extend_from_slice(s);
        out.extend_from_slice(b"\x1b[0m");
    } else if tint != 0 && use_color == 256 {
        out.extend_from_slice(
            format!("\x1b[48;5;{}m\x1b[38;5;{tint}m", (color >> 16) & 0xff).as_bytes(),
        );
        out.extend_from_slice(s);
        out.extend_from_slice(b"\x1b[0m");
    } else if local_use_color == 256 {
        out.extend_from_slice(
            format!(
                "\x1b[48;5;{}m\x1b[38;5;{}m",
                (color >> 16) & 0xff,
                (color >> 8) & 0xff
            )
            .as_bytes(),
        );
        out.extend_from_slice(s);
        out.extend_from_slice(b"\x1b[0m");
    } else {
        out.extend_from_slice(s);
    }
    out
}

/// `ansi_fputs()`.
fn ansi_fputs(level: i32, tint: u32, s: &[u8], local_use_color: i32) {
    let out = ansi_string(level, tint, s, local_use_color, use_color());
    let _ = std::io::stderr().write_all(&out);
}

/// `colored_fputs()`.
fn colored_fputs(level: i32, tint: u32, s: &[u8]) {
    if s.is_empty() {
        return;
    }
    let uc = use_color();
    let local_use_color = if level == AV_LOG_INFO / 8 { 0 } else { uc };
    // The Windows console path needs Win32 calls (not available in safe Rust).
    ansi_fputs(level, tint, s, local_use_color);
}

// ----------------------------------------------------------- log plumbing

/// Callback shape of `av_log_set_callback()` (C: `void (*)(void*, int,
/// const char*, va_list)`; the formatted message replaces the `va_list`).
pub type AVLogCallback = fn(Option<&OptObject>, i32, &str);

static AV_LOG_CALLBACK: Mutex<Option<AVLogCallback>> = Mutex::new(Some(av_log_default_callback));

/// `av_log_set_callback()`.
pub fn av_log_set_callback(callback: Option<AVLogCallback>) {
    *AV_LOG_CALLBACK.lock().expect("log callback lock") = callback;
}

/// `format_line()`: assemble the five AVBPrint parts of a log line.
///
/// `msg` is the already expanded printf format (C `fmt` + `va_list`).
pub fn format_line(
    avcl: Option<&OptObject>,
    level: i32,
    msg: &str,
    part: &mut [AVBPrint; 5],
    print_prefix: &mut i32,
    type_: Option<&mut [i32; 2]>,
) {
    part[0].av_bprint_init(0, AV_BPRINT_SIZE_AUTOMATIC);
    part[1].av_bprint_init(0, AV_BPRINT_SIZE_AUTOMATIC);
    part[2].av_bprint_init(0, AV_BPRINT_SIZE_AUTOMATIC);
    part[3].av_bprint_init(0, 65536);
    part[4].av_bprint_init(0, AV_BPRINT_SIZE_AUTOMATIC);
    let flags = AV_LOG_FLAGS.load(Ordering::Relaxed);

    let mut types = [class_category::NA + 16, class_category::NA + 16];
    if *print_prefix != 0 {
        if let Some(avcl) = avcl {
            // parent_log_context_offset is not modeled (no parent pointers).
            part[1].av_bprintf(format_args!("[{} @ {avcl:p}] ", item_name(avcl)));
            types[1] = get_category(avcl);
        }
    }

    if *print_prefix != 0
        && level > AV_LOG_QUIET
        && flags & (AV_LOG_PRINT_TIME | AV_LOG_PRINT_DATETIME) != 0
    {
        format_date_now(&mut part[4], flags & AV_LOG_PRINT_DATETIME != 0);
    }

    if *print_prefix != 0 && level > AV_LOG_QUIET && flags & AV_LOG_PRINT_LEVEL != 0 {
        part[2].av_bprintf(format_args!("[{}] ", get_level_str(level)));
    }

    part[3].av_bprint_append_data(msg.as_bytes());

    if !part[0].is_empty() || !part[1].is_empty() || !part[2].is_empty() || !part[3].is_empty() {
        let p3 = &part[3];
        let lastc = if !p3.is_empty() && p3.len() <= p3.size() {
            if p3.len() < p3.size() {
                p3.as_bytes().last().copied().unwrap_or(0)
            } else {
                0
            }
        } else {
            0
        };
        *print_prefix = i32::from(lastc == b'\n' || lastc == b'\r');
    }

    if let Some(t) = type_ {
        *t = types;
    }
}

/// `snprintf()` into an optional buffer: returns the length the full output
/// would need (excluding the NUL), writes at most `size - 1` bytes + NUL.
fn snprintf_into(dst: Option<&mut [u8]>, src: &[u8]) -> i32 {
    let needed = i32::try_from(src.len()).unwrap_or(i32::MAX);
    if let Some(dst) = dst {
        if !dst.is_empty() {
            let n = src.len().min(dst.len() - 1);
            dst[..n].copy_from_slice(&src[..n]);
            dst[n] = 0;
        }
    }
    needed
}

/// Concatenation of `part[0..4]` (C `"%s%s%s%s"`).
fn parts_to_vec(part: &[AVBPrint; 5]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in &part[..4] {
        out.extend_from_slice(p.as_bytes());
    }
    out
}

/// `av_log_format_line()`.
pub fn av_log_format_line(
    ptr: Option<&OptObject>,
    level: i32,
    msg: &str,
    line: Option<&mut [u8]>,
    print_prefix: &mut i32,
) {
    let _ = av_log_format_line2(ptr, level, msg, line, print_prefix);
}

/// `av_log_format_line2()`.
pub fn av_log_format_line2(
    ptr: Option<&OptObject>,
    level: i32,
    msg: &str,
    line: Option<&mut [u8]>,
    print_prefix: &mut i32,
) -> i32 {
    let mut part: [AVBPrint; 5] = std::array::from_fn(|_| AVBPrint::default());
    format_line(ptr, level, msg, &mut part, print_prefix, None);
    let combined = parts_to_vec(&part);
    let ret = snprintf_into(line, &combined);
    part[3].av_bprint_finalize(None);
    ret
}

/// State of the C function's `static` variables in `av_log_default_callback`.
struct DefaultState {
    print_prefix: i32,
    count: i32,
    prev: Vec<u8>,
}

static DEFAULT_STATE: Mutex<DefaultState> = Mutex::new(DefaultState {
    print_prefix: 1,
    count: 0,
    prev: Vec::new(),
});

static IS_AT_TTY: AtomicI32 = AtomicI32::new(0);

/// `av_log_default_callback()`.
pub fn av_log_default_callback(avcl: Option<&OptObject>, level: i32, msg: &str) {
    let mut level = level;
    let mut tint = 0u32;
    if level >= 0 {
        tint = (level & 0xff00) as u32;
        level &= 0xff;
    }

    if level > av_log_get_level() {
        return;
    }
    let mut state = DEFAULT_STATE.lock().expect("log state lock");

    let mut part: [AVBPrint; 5] = std::array::from_fn(|_| AVBPrint::default());
    let mut types = [0i32; 2];
    format_line(
        avcl,
        level,
        msg,
        &mut part,
        &mut state.print_prefix,
        Some(&mut types),
    );
    let line = parts_to_vec(&part);

    let mut is_atty = IS_AT_TTY.load(Ordering::Relaxed);
    if is_atty == 0 {
        is_atty = if std::io::stderr().is_terminal() {
            1
        } else {
            -1
        };
        IS_AT_TTY.store(is_atty, Ordering::Relaxed);
    }

    if state.print_prefix != 0
        && AV_LOG_FLAGS.load(Ordering::Relaxed) & AV_LOG_SKIP_REPEATED != 0
        && line == state.prev
        && !line.is_empty()
        && line.last() != Some(&b'\r')
    {
        state.count += 1;
        if is_atty == 1 {
            let _ = write!(
                std::io::stderr(),
                "    Last message repeated {} times\r",
                state.count
            );
        }
        part[3].av_bprint_finalize(None);
        return;
    }
    if state.count > 0 {
        let _ = writeln!(
            std::io::stderr(),
            "    Last message repeated {} times",
            state.count
        );
        state.count = 0;
    }
    state.prev = line;

    let level_idx = (level >> 3).clamp(0, 8 - 1);
    sanitize(part[4].as_bytes_mut());
    colored_fputs(7, 0, part[4].as_bytes());
    sanitize(part[0].as_bytes_mut());
    colored_fputs(types[0], 0, part[0].as_bytes());
    sanitize(part[1].as_bytes_mut());
    colored_fputs(types[1], 0, part[1].as_bytes());
    sanitize(part[2].as_bytes_mut());
    colored_fputs(level_idx, tint >> 8, part[2].as_bytes());
    sanitize(part[3].as_bytes_mut());
    colored_fputs(level_idx, tint >> 8, part[3].as_bytes());

    part[3].av_bprint_finalize(None);
}

/// `av_vlog()`: apply the class log level offset and dispatch to the callback.
pub fn av_vlog(avcl: Option<&OptObject>, mut level: i32, msg: &str) {
    if let Some(obj) = avcl {
        let avc = obj.class();
        if avc.version >= (50 << 16 | 15 << 8 | 2)
            && avc.log_level_offset_offset != 0
            && level >= AV_LOG_FATAL
        {
            level += obj.log_level_offset();
        }
    }
    let callback = *AV_LOG_CALLBACK.lock().expect("log callback lock");
    if let Some(cb) = callback {
        cb(avcl, level, msg);
    }
}

/// `av_log()` (the Rust port has no `va_list`, so this is `av_vlog`).
pub fn av_log(avcl: Option<&OptObject>, level: i32, msg: &str) {
    av_vlog(avcl, level, msg);
}

/// `av_log_once()`: log at `initial_level` once, `subsequent_level` after.
pub fn av_log_once(
    avcl: Option<&OptObject>,
    initial_level: i32,
    subsequent_level: i32,
    state: &mut i32,
    msg: &str,
) {
    let level = if *state != 0 {
        subsequent_level
    } else {
        initial_level
    };
    av_vlog(avcl, level, msg);
    *state = 1;
}

/// `avpriv_request_sample()` (`msg` is already formatted).
pub fn avpriv_request_sample(avcl: Option<&OptObject>, msg: &str) {
    av_vlog(avcl, AV_LOG_WARNING, msg);
    av_log(
        avcl,
        AV_LOG_WARNING,
        " is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.\n",
    );
    av_log(
        avcl,
        AV_LOG_WARNING,
        "If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)\n",
    );
}

/// `avpriv_report_missing_feature()` (`msg` is already formatted).
pub fn avpriv_report_missing_feature(avcl: Option<&OptObject>, msg: &str) {
    av_vlog(avcl, AV_LOG_WARNING, msg);
    av_log(
        avcl,
        AV_LOG_WARNING,
        " is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.\n",
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::AVClass;
    use std::sync::Arc;

    static LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn level_state_roundtrip() {
        let _g = LOCK.lock().unwrap();
        let orig = av_log_get_level();
        av_log_set_level(AV_LOG_DEBUG);
        assert_eq!(av_log_get_level(), AV_LOG_DEBUG);
        av_log_set_level(orig);
    }

    #[test]
    fn flags_and_c() {
        let _g = LOCK.lock().unwrap();
        let orig = av_log_get_flags();
        av_log_set_flags(AV_LOG_PRINT_LEVEL | AV_LOG_SKIP_REPEATED);
        assert_eq!(av_log_get_flags(), 3);
        av_log_set_flags(orig);
        assert_eq!(av_log_c(123), 123 << 8);
    }

    #[test]
    fn level_names() {
        assert_eq!(get_level_str(AV_LOG_QUIET), "quiet");
        assert_eq!(get_level_str(AV_LOG_PANIC), "panic");
        assert_eq!(get_level_str(AV_LOG_FATAL), "fatal");
        assert_eq!(get_level_str(AV_LOG_ERROR), "error");
        assert_eq!(get_level_str(AV_LOG_WARNING), "warning");
        assert_eq!(get_level_str(AV_LOG_INFO), "info");
        assert_eq!(get_level_str(AV_LOG_VERBOSE), "verbose");
        assert_eq!(get_level_str(AV_LOG_DEBUG), "debug");
        assert_eq!(get_level_str(AV_LOG_TRACE), "trace");
        assert_eq!(get_level_str(17), "");
    }

    #[test]
    fn format_line_prefix_and_level() {
        let _g = LOCK.lock().unwrap();
        let orig_flags = av_log_get_flags();
        av_log_set_flags(AV_LOG_PRINT_LEVEL);
        let mut pp = 1;
        let mut buf = [0u8; 64];
        let n = av_log_format_line2(None, AV_LOG_WARNING, "hello", Some(&mut buf), &mut pp);
        assert_eq!(n, 15);
        assert_eq!(&buf[..15], b"[warning] hello");
        // a trailing newline resets print_prefix
        let n = av_log_format_line2(None, AV_LOG_INFO, "x\n", Some(&mut buf), &mut pp);
        assert_eq!(&buf[..n as usize], b"x\n");
        assert_eq!(pp, 1);
        av_log_set_flags(orig_flags);
    }

    #[test]
    fn format_line_snprintf_truncation() {
        let _g = LOCK.lock().unwrap();
        let orig_flags = av_log_get_flags();
        av_log_set_flags(0);
        let mut pp = 1;
        assert_eq!(
            av_log_format_line2(None, AV_LOG_INFO, "foo", None, &mut pp),
            3
        );
        let mut small = [0xAAu8; 2];
        assert_eq!(
            av_log_format_line2(None, AV_LOG_INFO, "foo", Some(&mut small), &mut pp),
            3
        );
        assert_eq!(&small, b"f\0");
        let mut big = [0xAAu8; 4];
        assert_eq!(
            av_log_format_line2(None, AV_LOG_INFO, "foo", Some(&mut big), &mut pp),
            3
        );
        assert_eq!(&big, b"foo\0");
        av_log_set_flags(orig_flags);
    }

    #[test]
    fn ansi_colors_match_ffmpeg() {
        // Captured from
        // AV_LOG_FORCE_COLOR=1 AV_LOG_FORCE_256COLOR=1 \
        //   ffmpeg -loglevel level+error -i missing
        // -> ESC[48;5;0m ESC[38;5;196m [error] ESC[0m
        assert_eq!(
            ansi_string(AV_LOG_ERROR / 8, 0, b"[error] ", 256, 256),
            b"\x1b[48;5;0m\x1b[38;5;196m[error] \x1b[0m".to_vec()
        );
        // 8-color path: the Windows build forces warning intensity to 1
        // (color[warning] = 226 << 8 | 3 -> intensity 0, fg 3).
        let expected = if cfg!(windows) {
            "\x1b[1;33mw\x1b[0m"
        } else {
            "\x1b[0;33mw\x1b[0m"
        };
        assert_eq!(
            ansi_string(AV_LOG_WARNING / 8, 0, b"w", 1, 1),
            expected.as_bytes()
        );
    }

    #[test]
    fn utc_tm_known_answer() {
        // 2000-02-29T12:00:00Z (Unix 951825600), a Tuesday.
        let tm = utc_tm(951_825_600);
        assert_eq!(
            (
                tm.tm_year + 1900,
                tm.tm_mon + 1,
                tm.tm_mday,
                tm.tm_hour,
                tm.tm_wday,
                tm.tm_yday
            ),
            (2000, 2, 29, 12, 2, 59)
        );
    }

    #[test]
    fn category_paths() {
        let mut class = AVClass::new("Ctx");
        let obj = OptObject::new(Arc::new(class.clone()));
        assert_eq!(get_category(&obj), class_category::NA + 16);
        // A modern version with a real category is shifted by 16.
        class.version = 60 << 16 | 15 << 8 | 100;
        class.category = class_category::DECODER;
        let obj = OptObject::new(Arc::new(class));
        assert_eq!(get_category(&obj), class_category::DECODER + 16);
        assert_eq!(av_default_get_category(&obj), class_category::DECODER);
        assert_eq!(av_default_item_name(&obj), "Ctx");
    }
}
