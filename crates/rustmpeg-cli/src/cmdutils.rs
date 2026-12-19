//! Port of `fftools/cmdutils.c` / `cmdutils.h` (FFmpeg release/9.1) pieces
//! that [`crate::opts`] does not already provide.
//!
//! Already in `opts.rs` (not duplicated here): argument grouping into
//! input/output files, `-nofoo` negation, unknown-option wording and the
//! `-h`/`-version`/listing early-exit dispatch.
//!
//! Ported here:
//! * the option model: `enum OptionType`, the `OPT_*` flag bits and
//!   `OptionDef` (`opt_has_arg()` is [`OptionDef::takes_arg`]);
//! * `find_option()` (prefix match terminated by end-of-string or `:`);
//! * `parse_number()` and the typed conversion performed by
//!   `write_option()` (`OPT_TYPE_TIME` goes through `av_parse_time`);
//! * `stream_specifier_parse()` (`StreamSpecifier`), including the
//!   `g:`/`p:`/`#`/`i:`/`m:`/`disp:`/`u` designators;
//! * `show_help_options()` (help text layout).
//!
//! Documented limits: `stream_specifier_match()` already lives in
//! `ffmpeg_demux` (over raw specifier strings) and is not duplicated; the
//! `disp:` designator is validated with
//! [`crate::ffmpeg_mux_init::parse_disposition`] instead of libavutil's
//! AVOption table; `cmdutils_isalnum` follows the C `isalnum` for ASCII.

use rustmpeg_util::{av_parse_time, av_strtod};

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_ATTACHMENT, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE,
    AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
};

/// `enum OptionType` (cmdutils.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionType {
    Bool,
    Int,
    Int64,
    Float,
    Double,
    String,
    Time,
    Func,
}

/// `OPT_*` flag bits (cmdutils.h), with the same numeric values as C.
pub mod opt_flag {
    pub const FUNC_ARG: u32 = 1 << 0;
    pub const EXIT: u32 = 1 << 1;
    pub const EXPERT: u32 = 1 << 2;
    pub const VIDEO: u32 = 1 << 3;
    pub const AUDIO: u32 = 1 << 4;
    pub const SUBTITLE: u32 = 1 << 5;
    pub const DATA: u32 = 1 << 6;
    pub const PERFILE: u32 = 1 << 7;
    pub const FLAG_OFFSET: u32 = 1 << 8;
    pub const OFFSET: u32 = FLAG_OFFSET | PERFILE;
    pub const FLAG_SPEC: u32 = 1 << 9;
    pub const SPEC: u32 = FLAG_SPEC | OFFSET;
    pub const FLAG_PERSTREAM: u32 = 1 << 10;
    pub const PERSTREAM: u32 = FLAG_PERSTREAM | SPEC;
    pub const INPUT: u32 = 1 << 11;
    pub const OUTPUT: u32 = 1 << 12;
    pub const HAS_ALT: u32 = 1 << 13;
    pub const HAS_CANON: u32 = 1 << 14;
    pub const DECODER: u32 = 1 << 15;
}

/// `OptionDef` (cmdutils.h). The C `u`/`u1` unions are not reproduced: the
/// table in [`crate::ffmpeg_opt`] carries the local destination and the
/// canonical/alternate names are plain fields.
#[derive(Debug, Clone, Copy)]
pub struct OptionDef {
    pub name: &'static str,
    pub type_: OptionType,
    pub flags: u32,
    pub help: &'static str,
    /// C `argname`: `None` is NULL (not printed), `Some("")` is the explicit
    /// empty string C prints as `<>`.
    pub argname: Option<&'static str>,
    /// `u1.name_canon` when `OPT_HAS_CANON` is set.
    pub canon: Option<&'static str>,
    /// `u1.names_alt` when `OPT_HAS_ALT` is set.
    pub alt: &'static [&'static str],
}

impl OptionDef {
    #[must_use]
    pub const fn new(
        name: &'static str,
        type_: OptionType,
        flags: u32,
        help: &'static str,
        argname: &'static str,
    ) -> Self {
        Self {
            name,
            type_,
            flags,
            help,
            argname: if argname.is_empty() {
                None
            } else {
                Some(argname)
            },
            canon: None,
            alt: &[],
        }
    }

    /// `opt_has_arg()` (cmdutils.c): BOOL takes no argument, FUNC only with
    /// `OPT_FUNC_ARG`, every other type takes one.
    #[must_use]
    pub fn takes_arg(&self) -> bool {
        match self.type_ {
            OptionType::Bool => false,
            OptionType::Func => self.flags & opt_flag::FUNC_ARG != 0,
            _ => true,
        }
    }

    #[must_use]
    pub fn has(&self, flag: u32) -> bool {
        self.flags & flag == flag
    }
}

/// `find_option()` (cmdutils.c): a leading `/` is skipped and the name
/// matches when it starts with the option name and is then terminated by
/// `:` or end-of-string.
#[must_use]
pub fn find_option<'a>(options: &'a [OptionDef], name: &str) -> Option<&'a OptionDef> {
    let name = name.strip_prefix('/').unwrap_or(name);
    options.iter().find(|po| {
        name.starts_with(po.name)
            && matches!(name.len(), n if n == po.name.len()
                || name.as_bytes().get(po.name.len()) == Some(&b':'))
    })
}

/// `cmdutils_isalnum()`: `isalnum` for the ASCII range (the specifier syntax
/// only uses ASCII).
#[must_use]
pub fn cmdutils_isalnum(c: u8) -> bool {
    c.is_ascii_alphanumeric()
}

/// `parse_number()` (cmdutils.c). Prints the upstream fatal message and
/// returns `AVERROR(EINVAL)` on failure.
pub fn parse_number(
    context: &str,
    numstr: &str,
    type_: OptionType,
    min: f64,
    max: f64,
) -> Result<f64, i32> {
    let mut tail = 0usize;
    let d = av_strtod(numstr, Some(&mut tail));
    let error: String;
    if tail < numstr.len() {
        error = format!("Expected number for {} but found: {}\n", context, numstr);
    } else if d < min || d > max {
        error = format!(
            "The value for {} was {} which is not within {} - {}\n",
            context, numstr, fmt_c_double(min), fmt_c_double(max)
        );
    } else if type_ == OptionType::Int64 && (d as i64) as f64 != d {
        error = format!("Expected int64 for {} but found {}\n", context, numstr);
    } else if type_ == OptionType::Int && (d as i32) as f64 != d {
        error = format!("Expected int for {} but found {}\n", context, numstr);
    } else {
        return Ok(d);
    }
    eprint!("{}", error);
    Err(rustmpeg_util::averror(22))
}

/// C `printf("%f")` for the help message: `inf` prints as `inf`.
fn fmt_c_double(v: f64) -> String {
    if v.is_infinite() {
        if v.is_sign_negative() {
            "-inf".to_string()
        } else {
            "inf".to_string()
        }
    } else {
        format!("{:.6}", v)
    }
}

/// Typed value produced by `write_option()` for one parsed option.
#[derive(Debug, Clone, PartialEq)]
pub enum OptionValue {
    Str(String),
    Int(i64),
    Double(f64),
}

/// The conversion half of `write_option()` for non-FUNC options: STRING is
/// kept, BOOL/INT/INT64 are range-checked numbers, TIME is parsed with
/// `av_parse_time`, FLOAT/DOUBLE are plain numbers.
pub fn write_option_value(
    opt: &str,
    arg: &str,
    type_: OptionType,
) -> Result<OptionValue, i32> {
    match type_ {
        OptionType::String => Ok(OptionValue::Str(arg.to_string())),
        OptionType::Bool | OptionType::Int => {
            let d = parse_number(opt, arg, OptionType::Int64, i32::MIN as f64, i32::MAX as f64)?;
            Ok(OptionValue::Int(d as i64))
        }
        OptionType::Int64 => {
            let d = parse_number(opt, arg, OptionType::Int64, i64::MIN as f64, i64::MAX as f64)?;
            Ok(OptionValue::Int(d as i64))
        }
        OptionType::Time => {
            let mut t = 0i64;
            if av_parse_time(&mut t, arg, true) < 0 {
                eprintln!("Invalid duration for option {}: {}", opt, arg);
                return Err(rustmpeg_util::averror(22));
            }
            Ok(OptionValue::Int(t))
        }
        OptionType::Float | OptionType::Double => {
            let d = parse_number(opt, arg, type_, f64::NEG_INFINITY, f64::INFINITY)?;
            Ok(OptionValue::Double(d))
        }
        OptionType::Func => Err(rustmpeg_util::averror(22)),
    }
}

/// `show_help_options()` (cmdutils.c): render one help section. Returns an
/// empty string when no option matches (the C function prints nothing,
/// not even the title).
#[must_use]
pub fn show_help_options(
    options: &[OptionDef],
    msg: &str,
    req_flags: u32,
    rej_flags: u32,
) -> String {
    let mut out = String::new();
    let mut first = true;
    for po in options {
        if po.flags & req_flags != req_flags || po.flags & rej_flags != 0 {
            continue;
        }
        if first {
            out.push_str(msg);
            out.push('\n');
            first = false;
        }
        let mut buf = po.name.to_string();
        if po.flags & opt_flag::FLAG_PERSTREAM != 0 {
            buf.push_str("[:<stream_spec>]");
        } else if po.flags & opt_flag::FLAG_SPEC != 0 {
            buf.push_str("[:<spec>]");
        }
        if let Some(argname) = po.argname {
            buf.push_str(&format!(" <{}>", argname));
        }
        out.push_str(&format!("-{:<17}  {}\n", buf, po.help));
    }
    // C prints the trailing newline unconditionally, even for an empty
    // section (that is where the blank lines between help sections come
    // from).
    out.push('\n');
    out
}

// ---------------------------------------------------------------------
// Stream specifiers

/// `enum StreamList` (cmdutils.h).
pub mod stream_list {
    pub const ALL: i32 = 0;
    pub const PROGRAM: i32 = 1;
    pub const GROUP_ID: i32 = 2;
    pub const GROUP_IDX: i32 = 3;
    pub const STREAM_ID: i32 = 4;
}

/// `StreamSpecifier` (cmdutils.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamSpecifier {
    /// Stream index (`-1` when absent).
    pub idx: i64,
    /// `AVMediaType` (`AVMEDIA_TYPE_UNKNOWN` when absent).
    pub media_type: i32,
    /// One of [`stream_list`].
    pub stream_list: i32,
    pub list_id: i64,
    pub no_apic: bool,
    /// Parsed `disp:` designator, when present.
    pub disposition: Option<i32>,
    pub meta_key: Option<String>,
    pub meta_val: Option<String>,
    /// `u` designator: only usable streams.
    pub usable_only: bool,
    /// Trailing specifier kept for callers that allow a remainder.
    pub remainder: String,
}

impl Default for StreamSpecifier {
    fn default() -> Self {
        Self {
            idx: -1,
            media_type: AVMEDIA_TYPE_UNKNOWN,
            stream_list: stream_list::ALL,
            list_id: 0,
            no_apic: false,
            disposition: None,
            meta_key: None,
            meta_val: None,
            usable_only: false,
            remainder: String::new(),
        }
    }
}

/// `stream_specifier_parse()` (cmdutils.c). `allow_remainder` mirrors the C
/// argument: when false, trailing garbage is an error.
pub fn stream_specifier_parse(
    spec: &str,
    allow_remainder: bool,
) -> Result<StreamSpecifier, i32> {
    let mut ss = StreamSpecifier::default();
    let bytes = spec.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let c = bytes[pos];
        if c.is_ascii_digit() {
            // opt:index -- C uses strtol(spec, &endptr, 0).
            let (v, n) = crate::ffmpeg_demux::c_strtol(&spec[pos..], 0);
            pos += n;
            ss.idx = v;
            break; // this terminates the specifier
        } else if matches!(c, b'v' | b'a' | b's' | b'd' | b't' | b'V')
            && !bytes.get(pos + 1).copied().is_some_and(cmdutils_isalnum)
        {
            // opt:[vasdtV]
            if ss.media_type != AVMEDIA_TYPE_UNKNOWN {
                eprintln!("Stream type specified multiple times");
                return Err(rustmpeg_util::averror(22));
            }
            ss.media_type = match c {
                b'v' => AVMEDIA_TYPE_VIDEO,
                b'a' => AVMEDIA_TYPE_AUDIO,
                b's' => AVMEDIA_TYPE_SUBTITLE,
                b'd' => AVMEDIA_TYPE_DATA,
                b't' => AVMEDIA_TYPE_ATTACHMENT,
                b'V' => AVMEDIA_TYPE_VIDEO,
                _ => AVMEDIA_TYPE_UNKNOWN,
            };
            ss.no_apic = c == b'V';
            pos += 1;
        } else if c == b'g' && bytes.get(pos + 1) == Some(&b':') {
            if ss.stream_list != stream_list::ALL {
                return Err(multiple_stream_lists());
            }
            pos += 2;
            if bytes.get(pos) == Some(&b'#')
                || (bytes.get(pos) == Some(&b'i') && bytes.get(pos + 1) == Some(&b':'))
            {
                ss.stream_list = stream_list::GROUP_ID;
                pos += 1 + usize::from(bytes.get(pos) == Some(&b'i'));
            } else {
                ss.stream_list = stream_list::GROUP_IDX;
            }
            match spec_strtol(spec, &mut pos) {
                Some(n) => ss.list_id = n,
                None => {
                    eprintln!("Expected stream group idx/ID, got: {}", &spec[pos..]);
                    return Err(rustmpeg_util::averror(22));
                }
            }
        } else if c == b'p' && bytes.get(pos + 1) == Some(&b':') {
            if ss.stream_list != stream_list::ALL {
                return Err(multiple_stream_lists());
            }
            ss.stream_list = stream_list::PROGRAM;
            pos += 2;
            match spec_strtol(spec, &mut pos) {
                Some(n) => ss.list_id = n,
                None => {
                    eprintln!("Expected program ID, got: {}", &spec[pos..]);
                    return Err(rustmpeg_util::averror(22));
                }
            }
        } else if spec[pos..].starts_with("disp:") {
            if ss.disposition.is_some() {
                eprintln!("Multiple disposition specifiers");
                return Err(rustmpeg_util::averror(22));
            }
            pos += 5;
            let start = pos;
            while pos < bytes.len()
                && (cmdutils_isalnum(bytes[pos]) || bytes[pos] == b'_' || bytes[pos] == b'+')
            {
                pos += 1;
            }
            let disp = &spec[start..pos];
            match crate::ffmpeg_mux_init::parse_disposition(disp) {
                Some(d) => ss.disposition = Some(d),
                None => {
                    eprintln!("Invalid disposition specifier");
                    return Err(rustmpeg_util::averror(22));
                }
            }
        } else if c == b'#'
            || (c == b'i' && bytes.get(pos + 1) == Some(&b':'))
        {
            if ss.stream_list != stream_list::ALL {
                return Err(multiple_stream_lists());
            }
            ss.stream_list = stream_list::STREAM_ID;
            pos += 1 + usize::from(c == b'i');
            match spec_strtol(spec, &mut pos) {
                Some(n) => ss.list_id = n,
                None => {
                    eprintln!("Expected stream ID, got: {}", &spec[pos..]);
                    return Err(rustmpeg_util::averror(22));
                }
            }
            break; // this terminates the specifier
        } else if c == b'm' && bytes.get(pos + 1) == Some(&b':') {
            pos += 2;
            let start = pos;
            while pos < bytes.len() && bytes[pos] != b':' {
                pos += 1;
            }
            ss.meta_key = Some(spec[start..pos].to_string());
            if bytes.get(pos) == Some(&b':') {
                pos += 1;
                let start = pos;
                while pos < bytes.len() && bytes[pos] != b':' {
                    pos += 1;
                }
                ss.meta_val = Some(spec[start..pos].to_string());
            }
            break; // this terminates the specifier
        } else if c == b'u' && (bytes.get(pos + 1).is_none() || bytes.get(pos + 1) == Some(&b':')) {
            ss.usable_only = true;
            pos += 1;
            break; // this terminates the specifier
        } else {
            break;
        }

        if bytes.get(pos) == Some(&b':') {
            pos += 1;
        }
    }

    if pos < bytes.len() {
        if !allow_remainder {
            eprintln!(
                "Trailing garbage at the end of a stream specifier: {}",
                &spec[pos..]
            );
            return Err(rustmpeg_util::averror(22));
        }
        if bytes[pos] == b':' {
            pos += 1;
        }
        ss.remainder = spec[pos..].to_string();
    }
    Ok(ss)
}

/// `strtol(spec, &endptr, 0)` advancing `pos` (shared with the specifier
/// parser; the digit scan is the ported `c_strtol` from `ffmpeg_demux`).
fn spec_strtol(spec: &str, pos: &mut usize) -> Option<i64> {
    let (v, n) = crate::ffmpeg_demux::c_strtol(&spec[*pos..], 0);
    if n == 0 {
        None
    } else {
        *pos += n;
        Some(v)
    }
}

fn multiple_stream_lists() -> i32 {
    eprintln!(
        "Cannot combine multiple program/group designators in a single stream specifier"
    );
    rustmpeg_util::averror(22)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_OPTIONS: &[OptionDef] = &[
        OptionDef::new("i", OptionType::String, opt_flag::OFFSET | opt_flag::INPUT, "input", "url"),
        OptionDef::new(
            "c",
            OptionType::String,
            opt_flag::PERSTREAM | opt_flag::INPUT | opt_flag::OUTPUT,
            "codec",
            "codec",
        ),
        OptionDef::new("y", OptionType::Bool, 0, "overwrite", ""),
        OptionDef::new("stats", OptionType::Bool, 0, "stats", ""),
        OptionDef::new("progress", OptionType::Func, opt_flag::FUNC_ARG, "progress", "url"),
    ];

    #[test]
    fn find_option_prefix_rules() {
        assert_eq!(find_option(TEST_OPTIONS, "i").unwrap().name, "i");
        assert_eq!(find_option(TEST_OPTIONS, "c:v").unwrap().name, "c");
        assert_eq!(find_option(TEST_OPTIONS, "/c").unwrap().name, "c");
        assert!(find_option(TEST_OPTIONS, "cx").is_none());
        assert!(find_option(TEST_OPTIONS, "bogus").is_none());
    }

    #[test]
    fn takes_arg_matches_c() {
        let by = |n: &str| find_option(TEST_OPTIONS, n).unwrap().takes_arg();
        assert!(by("i"));
        assert!(by("c"));
        assert!(!by("y"));
        assert!(!by("stats"));
        assert!(by("progress"));
    }

    #[test]
    fn parse_number_messages() {
        assert_eq!(parse_number("x", "12", OptionType::Int, 0.0, 100.0).unwrap(), 12.0);
        assert!(parse_number("x", "12x", OptionType::Int, 0.0, 100.0).is_err());
        assert!(parse_number("x", "200", OptionType::Int, 0.0, 100.0).is_err());
        assert!(parse_number("x", "1.5", OptionType::Int, 0.0, 100.0).is_err());
        assert_eq!(parse_number("x", "1.5", OptionType::Double, 0.0, 100.0).unwrap(), 1.5);
    }

    #[test]
    fn write_option_time() {
        assert_eq!(
            write_option_value("ss", "00:01:30.5", OptionType::Time).unwrap(),
            OptionValue::Int(90_500_000)
        );
        assert!(write_option_value("ss", "bogus", OptionType::Time).is_err());
    }

    #[test]
    fn stream_specifier_basics() {
        let s = stream_specifier_parse("v:0", false).unwrap();
        assert_eq!(s.media_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(s.idx, 0);
        let s = stream_specifier_parse("a", false).unwrap();
        assert_eq!(s.media_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(s.idx, -1);
        let s = stream_specifier_parse("V", false).unwrap();
        assert!(s.no_apic);
        let s = stream_specifier_parse("#3", false).unwrap();
        assert_eq!(s.stream_list, stream_list::STREAM_ID);
        assert_eq!(s.list_id, 3);
        let s = stream_specifier_parse("p:2", false).unwrap();
        assert_eq!(s.stream_list, stream_list::PROGRAM);
        assert_eq!(s.list_id, 2);
        assert!(stream_specifier_parse("v:a", false).is_err());
        assert!(stream_specifier_parse("v:x", false).is_err());
        let s = stream_specifier_parse("v:x", true).unwrap();
        assert_eq!(s.remainder, "x");
    }

    #[test]
    fn stream_specifier_metadata_and_disposition() {
        let s = stream_specifier_parse("m:language:eng", false).unwrap();
        assert_eq!(s.meta_key.as_deref(), Some("language"));
        assert_eq!(s.meta_val.as_deref(), Some("eng"));
        let s = stream_specifier_parse("disp:default", false).unwrap();
        assert!(s.disposition.unwrap() != 0);
        assert!(stream_specifier_parse("disp:bogusdisp", false).is_err());
    }

    #[test]
    fn help_section_format() {
        let text = show_help_options(TEST_OPTIONS, "Main options:", 0, 0);
        assert!(text.starts_with("Main options:\n"), "{text}");
        assert!(text.contains("-c[:<stream_spec>]"), "{text}");
        assert!(text.contains("-i <url>"), "{text}");
        assert!(text.contains("-progress <url>"), "{text}");
        // C prints the trailing newline even when nothing matched.
        let none = show_help_options(TEST_OPTIONS, "Nothing:", opt_flag::VIDEO, 0);
        assert_eq!(none, "\n", "{none:?}");
    }
}
