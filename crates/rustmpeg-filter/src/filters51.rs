//! Filter batch 51: metadata, sidedata, setpts, settb and perms (wave-157).
//!
//! Clean-room ports of the video halves of `libavfilter/f_metadata.c`
//! (`CONFIG_METADATA_FILTER`), `libavfilter/f_sidedata.c`
//! (`CONFIG_SIDEDATA_FILTER`), `libavfilter/setpts.c`
//! (`CONFIG_SETPTS_FILTER`), `libavfilter/settb.c` (`CONFIG_SETTB_FILTER`)
//! and `libavfilter/f_perms.c` (`CONFIG_PERMS_FILTER`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `metadata`, `sidedata`, `setpts`,
//! `settb` and `perms`. All five are deterministic scalar C once
//! `-cpuflags 0` disables SIMD, all are single-input V->V filters and none
//! needs a GPU, an external library, a neural-network backend or a codec.
//!
//! The remaining PENDING `vf_*` pool at this revision contains no new
//! port-able filter: every entry is a GPU/hwaccel filter (OpenCL, Vulkan,
//! CUDA, VAAPI, QSV, D3D11/12, VT, AMF), an external-library wrapper
//! (lcms2 `iccdetect`/`iccgen`, quirc, freetype `drawtext`, libass
//! `subtitles`, lensfun, frei0r, libplacebo, libvmaf, opencolorio, zimg,
//! LCEVC, vidstab), a DNN filter (`derain`, `sr`, `dnn_*`, `nnedi`), a
//! codec-backed filter (Snow: `uspp`, `mcdeint`), a DSP sub-file already
//! embedded in `filters38.rs` (`vf_fsppdsp.c`, `vf_idetdsp.c`), a filter
//! already ported under a still-PENDING registry entry (`vf_null.c` in
//! `filters49.rs`, `vf_v360.c` partial in `filters49.rs`), or the documented
//! `detelecine` reject (`.rustmpeg/JOURNAL.md`: "detelecine 9.1 is not
//! oracle-stable"). This batch therefore ports five PENDING CPU-only
//! V->V filters of the same libavfilter module, all on the "metadata
//! filters: compare log values" oracle path named by the task.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `metadata` (video `metadata`; the audio `ametadata` shares the code):
//!   - `mode` (int, default `select`=0, range 0..4, unit `mode`):
//!     `select`=0, `add`=1, `modify`=2, `delete`=3, `print`=4.
//!   - `key` (string, default NULL).
//!   - `value` (string, default NULL).
//!   - `function` (int, default `same_str`=0, range 0..6, unit
//!     `function`): `same_str`=0, `starts_with`=1, `less`=2, `equal`=3,
//!     `greater`=4, `expr`=5, `ends_with`=6.
//!   - `expr` (string, default NULL): expression over `VALUE1`, `VALUE2`,
//!     `FRAMEVAL`, `USERVAL`.
//!   - `file` (string, default NULL).
//!   - `direct` (bool, default 0, range 0..1).
//!   - Positional: `mode key value function expr file direct`.
//! * `sidedata` (video `sidedata`; the audio `asidedata` shares the code):
//!   - `mode` (int, default `select`=0, range 0..1, unit `mode`):
//!     `select`=0, `delete`=1.
//!   - `type` (int, default -1, range -1..INT_MAX, unit `type`): every
//!     `AVFrameSideDataType` constant (`PANSCAN`=0 ... `GAIN_MAP_PARAMS`=38,
//!     with the deprecated `S12M_TIMECOD` alias and the
//!     `DETECTION_BOUNDING_BOXES`/`DETECTION_BBOXES` alias of
//!     `AV_FRAME_DATA_DETECTION_BBOXES`).
//!   - Positional: `mode type`.
//! * `setpts` (video `setpts`; `asetpts` shares the code):
//!   - `expr`/`e` (string, default "PTS"): expression over `FRAME_RATE`,
//!     `INTERLACED`, `N`, `NB_CONSUMED_SAMPLES`, `NB_SAMPLES`, `PREV_INPTS`,
//!     `PREV_INT`, `PREV_OUTPTS`, `PREV_OUTT`, `PTS`, `SAMPLE_RATE`,
//!     `STARTPTS`, `STARTT`, `T`, `TB`, `RTCTIME`, `RTCSTART`, `S`, `SR`,
//!     `FR`, `T_CHANGE`.
//!   - `strip_fps` (bool, default 0, range 0..1).
//!   - Positional: `expr strip_fps`.
//! * `settb` (video `settb`; `asettb` shares the code):
//!   - `expr`/`tb` (string, default "intb"): expression over `AVTB`,
//!     `intb`, `sr`.
//!   - Positional: `expr`.
//! * `perms` (video `perms`; `aperms` shares the code):
//!   - `mode` (int, default `none`=0, range 0..4, unit `mode`):
//!     `none`=0, `ro`=1, `rw`=2, `toggle`=3, `random`=4.
//!   - `seed` (int64, default -1, range -1..UINT32_MAX).
//!   - Positional: `mode seed`.
//!
//! # Pixel formats
//!
//! All five use the default video pad lists (`ff_video_default_filterpad`
//! in and out): every video format is accepted and forwarded untouched.
//! Only `metadata`, `setpts`, `settb` and `perms` touch frame properties;
//! `sidedata` manipulates `AVFrame.side_data` only.
//!
//! # Port notes / limits
//!
//! * The crate's `FilterInstance` is a one-in/one-out push model. Frames the
//!   C filter drops (`metadata` select, `sidedata` select) come back as
//!   `Err(EAGAIN)`, the crate's "no output for this input" convention.
//! * These filters are format-agnostic, so "8-bit paths" is the whole
//!   filter: no pixel data is ever read or written.
//! * `metadata`'s `file` output uses `std::fs` (`-` = stdout) with the
//!   `direct` option mapped to flushing after every write; `print` without
//!   `file` appends the exact C log lines to [`MetadataFilter::logs`].
//! * `setpts`'s `FRAME_RATE`/`FR` variable needs the input link frame rate,
//!   which this crate's `Link` does not carry: it is a public field
//!   ([`SetPtsFilter::frame_rate`], `None` = NaN like an unset C frame
//!   rate). `RTCTIME`/`RTCSTART` use the wall clock exactly like C, so
//!   expressions using them are non-deterministic upstream too.
//! * `setpts`'s `strip_fps` zeroes the frame duration, as in C; clearing the
//!   output link frame rate has no analogue in this crate's `Link`.
//! * `settb`'s `config_output_props` also copies width/height to the output
//!   link; that is a no-op in this crate's link model.
//! * `sidedata`'s `config_props` operates on the C output link's side data
//!   (the filtergraph-level list); this crate keeps side data per frame
//!   only, so the per-frame `filter_frame` logic is ported and the
//!   link-level config is documented as not modelled.
//! * `perms` with `seed=-1` calls `av_get_random_seed()` like C (a
//!   time/address mixed fallback here); pass an explicit `seed` for
//!   reproducible runs. Frame writability is modelled by the real buffer
//!   refcounts of `rustmpeg_util::AVFrame`.
//! * Runtime `process_command` updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::suboptimal_flops,
    clippy::manual_div_ceil,
    clippy::comparison_chain,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::verbose_bit_mask,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::eq_op,
    clippy::excessive_precision,
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::neg_multiply,
    clippy::reversed_empty_ranges
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::eval::{AVExpr, av_expr_eval, av_expr_parse};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVFrame, AVLFG, AVRational, av_cmp_q, av_d2q, av_dict_get, av_dict_iterate,
    av_dict_set, av_frame_clone, av_frame_get_side_data, av_frame_is_writable,
    av_frame_make_writable, av_frame_remove_side_data, av_lfg_get, av_lfg_init, av_rescale_q,
    frame_flag, frame_side_data,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

/// `AV_DICT_IGNORE_SUFFIX` (`libavutil/dict.h`; not re-exported at the util
/// crate root).
const AV_DICT_IGNORE_SUFFIX: i32 = 2;

/// `AV_TIME_BASE_Q` (1/1000000).
const AV_TIME_BASE_Q: AVRational = AVRational {
    num: 1,
    den: 1_000_000,
};

// ------------------------------------------------------------------ args
//
// Filter argument syntax: `key=value` pairs separated by ':' plus the
// positional shorthand of `ff_filter_opt_parse` (walks the AVOption table by
// unique offset).

/// Split a filter argument string on ':' outside quotes (graphparser-style).
fn split_segments(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for c in args.chars() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => {
                in_single = !in_single;
                cur.push(c);
            }
            '"' if !in_single => {
                in_double = !in_double;
                cur.push(c);
            }
            ':' if !in_single && !in_double => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() || !out.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_quotes(s: &str) -> String {
    let mut t = s.trim();
    loop {
        let b = t.as_bytes();
        if b.len() >= 2
            && ((b[0] == b'\'' && b[b.len() - 1] == b'\'')
                || (b[0] == b'"' && b[b.len() - 1] == b'"'))
        {
            t = t[1..t.len() - 1].trim();
        } else {
            return t.to_string();
        }
    }
}

/// `key=value`, split on the first '=' outside quotes.
fn segment_kv(seg: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, c) in seg.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '=' if !in_single && !in_double => {
                let key = seg[..i].trim();
                let valid = !key.is_empty()
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
                if valid {
                    return Some((key.to_string(), seg[i + 1..].to_string()));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

/// `AV_OPT_TYPE_INT` value parsing: the C parses a double and stores
/// `llrint(value)` after checking the range against the double.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_INT64`/`UINT32` value parsing.
fn parse_i64_opt(s: &str, min: i64, max: i64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min as f64 || v > max as f64 {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_BOOL`: `opt.c` accepts the exact strings "true"/"false"
/// before falling back to the numeric 0/1 parse.
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    match t.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Ok(parse_int_opt(&t, 0.0, 1.0)? != 0),
    }
}

/// `AV_OPT_TYPE_INT` with a unit's named constants.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:ff_filter_opt_parse`.
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    let mut no_more_shorthand = false;
    for seg in split_segments(args.trim()) {
        if seg.trim().is_empty() {
            if !no_more_shorthand {
                pos += 1;
            }
            continue;
        }
        let (key, val) = if let Some((k, v)) = segment_kv(&seg) {
            no_more_shorthand = true;
            (k, v)
        } else {
            if no_more_shorthand {
                return Err(EINVAL);
            }
            let k = *positional.get(pos).ok_or(EINVAL)?;
            pos += 1;
            (k.to_string(), strip_quotes(&seg))
        };
        set(&key, &val)?;
    }
    Ok(())
}

// ------------------------------------------------------------- C helpers

/// `av_q2d` (libavutil/rational.h).
fn av_q2d(q: AVRational) -> f64 {
    q.num as f64 / q.den as f64
}

/// `av_gettime()`: microseconds since the epoch.
fn av_gettime() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

/// `av_get_random_seed()` fallback (`libavutil/random_seed.c`): time mixed
/// with an address. C first tries the OS RNG; the value is random either
/// way, so the exact number is not part of any oracle.
fn av_get_random_seed() -> u32 {
    let t = av_gettime() as u64;
    let addr = (&t as *const u64 as usize) as u64;
    (t ^ addr.rotate_left(17) ^ (t >> 32)) as u32
}

/// `TS2D(ts)` (libavutil/internal.h).
fn ts2d(ts: i64) -> f64 {
    if ts == AV_NOPTS_VALUE {
        f64::NAN
    } else {
        ts as f64
    }
}

/// `TS2T(ts, tb)` (libavutil/internal.h).
fn ts2t(ts: i64, tb: AVRational) -> f64 {
    if ts == AV_NOPTS_VALUE {
        f64::NAN
    } else {
        ts as f64 * av_q2d(tb)
    }
}

/// `D2TS(d)` (libavutil/internal.h): `(int64_t)d` with the x86-64
/// `cvttsd2si` result (`INT64_MIN`, i.e. `AV_NOPTS_VALUE`) for NaN and
/// out-of-range values.
fn d2ts(d: f64) -> i64 {
    if d == i64::MIN as f64 {
        return AV_NOPTS_VALUE;
    }
    if d.is_nan() || d >= 9_223_372_036_854_775_808.0 || d < -9_223_372_036_854_775_808.0 {
        return AV_NOPTS_VALUE;
    }
    d as i64
}

/// `av_ts2str()` (libavutil/timestamp.h).
fn av_ts2str(ts: i64) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        ts.to_string()
    }
}

/// C `printf("%.6g")` (used by `av_ts2timestr`).
fn fmt_g6(v: f64) -> String {
    if v.is_nan() {
        return if v.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        };
    }
    if v.is_infinite() {
        return if v < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        };
    }
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let p = 6usize;
    let e = format!("{:.*e}", p - 1, v);
    let (mant, exp) = e.split_once('e').expect("LowerExp has an exponent");
    let x: i32 = exp.parse().expect("exponent is an integer");
    if x < -4 || x >= p as i32 {
        let mant = trim_zeros(mant);
        format!("{}e{}{:02}", mant, if x < 0 { '-' } else { '+' }, x.abs())
    } else {
        let prec = (p as i32 - 1 - x).max(0) as usize;
        let s = format!("{:.*}", prec, v);
        trim_zeros(&s).to_string()
    }
}

fn trim_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

/// `av_ts2timestr(ts, tb)` (libavutil/timestamp.h).
fn av_ts2timestr(ts: i64, tb: AVRational) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        fmt_g6(av_q2d(tb) * ts as f64)
    }
}

/// The prefix `sscanf("%f"/"%lf")` would parse from `s`, as `f64`
/// (`strtod` grammar: leading whitespace, sign, inf/nan or a decimal
/// significand with an optional exponent).
fn c_float_prefix(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let start = i;
    let mut j = i;
    if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
        j += 1;
    }
    let rest = s[j..].to_ascii_lowercase();
    if rest.starts_with("infinity") || rest.starts_with("inf") {
        let neg = b.get(i) == Some(&b'-');
        return Some(if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if rest.starts_with("nan") {
        return Some(f64::NAN);
    }
    let mut digits = 0usize;
    let mut k = j;
    while k < b.len() && b[k].is_ascii_digit() {
        k += 1;
        digits += 1;
    }
    if k < b.len() && b[k] == b'.' {
        k += 1;
        while k < b.len() && b[k].is_ascii_digit() {
            k += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if k < b.len() && (b[k] == b'e' || b[k] == b'E') {
        let mut m = k + 1;
        if m < b.len() && (b[m] == b'+' || b[m] == b'-') {
            m += 1;
        }
        let mut ed = 0usize;
        while m < b.len() && b[m].is_ascii_digit() {
            m += 1;
            ed += 1;
        }
        if ed > 0 {
            k = m;
        }
    }
    let tok = &s[start..k];
    tok.parse::<f64>().ok().or_else(|| {
        // Normalize the ".5"/"5." forms Rust may reject.
        let t = if tok.starts_with('.') {
            format!("0{tok}")
        } else if tok.contains('.') && tok.ends_with('.') {
            format!("{tok}0")
        } else {
            tok.to_string()
        };
        t.parse::<f64>().ok()
    })
}

// ================================================================== setpts
//
// Port of the video half of setpts.c (CONFIG_SETPTS_FILTER). The audio half
// (`asetpts`) shares the same C code.

/// Variable names of `setpts`, in C table order.
pub const SETPTS_VAR_NAMES: [&str; 21] = [
    "FRAME_RATE",
    "INTERLACED",
    "N",
    "NB_CONSUMED_SAMPLES",
    "NB_SAMPLES",
    "PREV_INPTS",
    "PREV_INT",
    "PREV_OUTPTS",
    "PREV_OUTT",
    "PTS",
    "SAMPLE_RATE",
    "STARTPTS",
    "STARTT",
    "T",
    "TB",
    "RTCTIME",
    "RTCSTART",
    "S",
    "SR",
    "FR",
    "T_CHANGE",
];

const VAR_FRAME_RATE: usize = 0;
const VAR_INTERLACED: usize = 1;
const VAR_N: usize = 2;
const VAR_NB_CONSUMED_SAMPLES: usize = 3;
const VAR_NB_SAMPLES: usize = 4;
const VAR_PREV_INPTS: usize = 5;
const VAR_PREV_INT: usize = 6;
const VAR_PREV_OUTPTS: usize = 7;
const VAR_PREV_OUTT: usize = 8;
const VAR_PTS: usize = 9;
const VAR_SAMPLE_RATE: usize = 10;
const VAR_STARTPTS: usize = 11;
const VAR_STARTT: usize = 12;
const VAR_T: usize = 13;
const VAR_TB: usize = 14;
const VAR_RTCTIME: usize = 15;
const VAR_RTCSTART: usize = 16;
const VAR_S: usize = 17;
const VAR_SR: usize = 18;
const VAR_FR: usize = 19;
const VAR_T_CHANGE: usize = 20;

/// `setpts`: modify the presentation timestamp with an expression.
pub struct SetPtsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `expr` option string.
    pub expr_str: String,
    expr: AVExpr,
    /// `strip_fps` option.
    pub strip_fps: bool,
    /// `var_values[]` of the C context.
    pub var_values: [f64; 21],
    /// Input link frame rate (`FRAME_RATE`/`FR`); `None` = NaN.
    pub frame_rate: Option<AVRational>,
}

impl SetPtsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut expr_str = "PTS".to_string();
        let mut strip_fps = false;
        walk_opts(args, &["expr", "strip_fps"], |k, v| {
            match k {
                "expr" => expr_str = strip_quotes(v),
                "strip_fps" => strip_fps = parse_bool_opt(v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let expr = av_expr_parse(&expr_str, &SETPTS_VAR_NAMES, &[], &[], &[], &[])?;
        let mut var_values = [0.0f64; 21];
        var_values[VAR_N] = 0.0;
        var_values[VAR_S] = 0.0;
        var_values[VAR_PREV_INPTS] = f64::NAN;
        var_values[VAR_PREV_INT] = f64::NAN;
        var_values[VAR_PREV_OUTPTS] = f64::NAN;
        var_values[VAR_PREV_OUTT] = f64::NAN;
        var_values[VAR_STARTPTS] = f64::NAN;
        var_values[VAR_STARTT] = f64::NAN;
        var_values[VAR_T_CHANGE] = f64::NAN;
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            expr_str,
            expr,
            strip_fps,
            var_values,
            frame_rate: None,
        }))
    }

    /// Value of one of the C `var_values[]` entries by name.
    #[must_use]
    pub fn var(&self, name: &str) -> Option<f64> {
        SETPTS_VAR_NAMES
            .iter()
            .position(|n| *n == name)
            .map(|i| self.var_values[i])
    }

    /// `config_input()`: seed `TB`, `RTCSTART`, `SR`/`SAMPLE_RATE`,
    /// `FRAME_RATE`/`FR`.
    pub fn configure_link(&mut self, link: &Link) {
        self.var_values[VAR_TB] = av_q2d(link.time_base);
        self.var_values[VAR_RTCSTART] = av_gettime() as f64;
        let sr = if link.media_type == MEDIA_AUDIO {
            link.sample_rate as f64
        } else {
            f64::NAN
        };
        self.var_values[VAR_SR] = sr;
        self.var_values[VAR_SAMPLE_RATE] = sr;
        let fr = self.frame_rate.map_or(f64::NAN, av_q2d);
        self.var_values[VAR_FRAME_RATE] = fr;
        self.var_values[VAR_FR] = fr;
    }

    /// `eval_pts()`: evaluate the expression for one frame (or the EOF
    /// status pseudo-frame when `frame` is `None`).
    pub fn eval_pts(&mut self, link: &Link, frame: Option<&AVFrame>, pts: i64) -> f64 {
        if self.var_values[VAR_STARTPTS].is_nan() {
            self.var_values[VAR_STARTPTS] = ts2d(pts);
            self.var_values[VAR_STARTT] = ts2t(pts, link.time_base);
        }
        if self.var_values[VAR_T_CHANGE].is_nan() {
            self.var_values[VAR_T_CHANGE] = ts2t(pts, link.time_base);
        }
        self.var_values[VAR_PTS] = ts2d(pts);
        self.var_values[VAR_T] = ts2t(pts, link.time_base);
        self.var_values[VAR_RTCTIME] = av_gettime() as f64;

        if let Some(frame) = frame {
            if link.media_type == MEDIA_VIDEO {
                self.var_values[VAR_INTERLACED] =
                    f64::from(u8::from(frame.flags & frame_flag::INTERLACED != 0));
            } else if link.media_type == MEDIA_AUDIO {
                self.var_values[VAR_S] = frame.nb_samples as f64;
                self.var_values[VAR_NB_SAMPLES] = frame.nb_samples as f64;
            }
        }

        av_expr_eval(&mut self.expr, &self.var_values, &mut ())
    }

    /// `activate()` EOF path: evaluate for the terminal status timestamp.
    pub fn eval_eof_pts(&mut self, link: &Link, pts: i64) -> i64 {
        d2ts(self.eval_pts(link, None, pts))
    }
}

impl FilterInstance for SetPtsFilter {
    fn name(&self) -> &str {
        "setpts"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.configure_link(link);
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        let in_pts = frame.pts;
        let d = self.eval_pts(link, Some(&frame), frame.pts);
        frame.pts = d2ts(d);
        if self.strip_fps {
            frame.duration = 0;
        }
        if link.media_type == MEDIA_VIDEO {
            self.var_values[VAR_N] += 1.0;
        } else {
            self.var_values[VAR_N] += frame.nb_samples as f64;
        }
        self.var_values[VAR_PREV_INPTS] = ts2d(in_pts);
        self.var_values[VAR_PREV_INT] = ts2t(in_pts, link.time_base);
        self.var_values[VAR_PREV_OUTPTS] = ts2d(frame.pts);
        self.var_values[VAR_PREV_OUTT] = ts2t(frame.pts, link.time_base);
        if link.media_type == MEDIA_AUDIO {
            self.var_values[VAR_NB_CONSUMED_SAMPLES] += frame.nb_samples as f64;
        }
        Ok(frame)
    }
}

// =================================================================== settb
//
// Port of the video half of settb.c (CONFIG_SETTB_FILTER). The audio half
// (`asettb`) shares the same C code.

/// Variable names of `settb`, in C table order.
pub const SETTB_VAR_NAMES: [&str; 3] = ["AVTB", "intb", "sr"];

/// `settb`: set the output link time base from an expression.
pub struct SetTbFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `expr`/`tb` option string.
    pub tb_expr: String,
    /// Evaluated output time base (`outlink->time_base`).
    pub out_tb: AVRational,
}

impl SetTbFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut tb_expr = "intb".to_string();
        walk_opts(args, &["expr"], |k, v| {
            match k {
                "expr" | "tb" => tb_expr = strip_quotes(v),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            tb_expr,
            out_tb: AVRational::new(0, 1),
        }))
    }

    /// `config_output_props()`: evaluate the expression and validate.
    pub fn configure_tb(&mut self, in_link: &Link) -> Result<(), i32> {
        let var_values = [
            av_q2d(AV_TIME_BASE_Q),
            av_q2d(in_link.time_base),
            in_link.sample_rate as f64,
        ];
        let res = rustmpeg_util::eval::av_expr_parse_and_eval(
            &self.tb_expr,
            &SETTB_VAR_NAMES,
            &var_values,
            &[],
            &[],
            &[],
            &[],
            &mut (),
        )
        .map_err(|_| EINVAL)?;
        let tb = av_d2q(res, i32::MAX);
        if tb.num <= 0 || tb.den <= 0 {
            return Err(EINVAL);
        }
        self.out_tb = tb;
        Ok(())
    }
}

impl FilterInstance for SetTbFilter {
    fn name(&self) -> &str {
        "settb"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.configure_tb(link)
    }
    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if av_cmp_q(link.time_base, self.out_tb) != 0 {
            frame.pts = av_rescale_q(frame.pts, link.time_base, self.out_tb);
        }
        frame.duration = av_rescale_q(frame.duration, link.time_base, self.out_tb);
        Ok(frame)
    }
}

// ================================================================ metadata
//
// Port of the video half of f_metadata.c (CONFIG_METADATA_FILTER). The
// audio half (`ametadata`) shares the same C code.

/// `enum MetadataMode`.
pub const METADATA_SELECT: i32 = 0;
pub const METADATA_ADD: i32 = 1;
pub const METADATA_MODIFY: i32 = 2;
pub const METADATA_DELETE: i32 = 3;
pub const METADATA_PRINT: i32 = 4;
pub const METADATA_NB: i32 = 5;

/// `enum MetadataFunction`.
pub const METADATAF_SAME_STR: i32 = 0;
pub const METADATAF_STARTS_WITH: i32 = 1;
pub const METADATAF_LESS: i32 = 2;
pub const METADATAF_EQUAL: i32 = 3;
pub const METADATAF_GREATER: i32 = 4;
pub const METADATAF_EXPR: i32 = 5;
pub const METADATAF_ENDS_WITH: i32 = 6;
pub const METADATAF_NB: i32 = 7;

/// `FLT_EPSILON`.
const FLT_EPSILON: f32 = f32::EPSILON;

/// `metadata`: select/add/modify/delete/print frame metadata.
pub struct MetadataFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` option.
    pub mode: i32,
    /// `key` option.
    pub key: Option<String>,
    /// `value` option.
    pub value: Option<String>,
    /// `function` option.
    pub function: i32,
    /// `expr` option string.
    pub expr_str: Option<String>,
    expr: Option<AVExpr>,
    /// `file` option.
    pub file_str: Option<String>,
    /// `direct` option.
    pub direct: bool,
    /// Lines the C `print_log` would send to `av_log(INFO)`.
    pub logs: Vec<String>,
    var_values: [f64; 4],
    file: Option<MetadataFile>,
    /// `FilterLink.frame_count_out` seen by the print mode.
    pub frame_count_out: i64,
}

enum MetadataFile {
    Path(std::io::BufWriter<std::fs::File>),
    Stdout(std::io::BufWriter<std::io::Stdout>),
}

impl MetadataFile {
    fn write_all(&mut self, s: &str, direct: bool) {
        use std::io::Write;
        let r = match self {
            MetadataFile::Path(f) => f.write_all(s.as_bytes()),
            MetadataFile::Stdout(f) => f.write_all(s.as_bytes()),
        };
        let _ = r;
        if direct {
            let _ = match self {
                MetadataFile::Path(f) => f.flush(),
                MetadataFile::Stdout(f) => f.flush(),
            };
        }
    }
}

impl MetadataFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 0,
            key: None,
            value: None,
            function: 0,
            expr_str: None,
            expr: None,
            file_str: None,
            direct: false,
            logs: Vec::new(),
            var_values: [0.0; 4],
            file: None,
            frame_count_out: 0,
        });
        let mode_names: &[(&str, i64)] = &[
            ("select", 0),
            ("add", 1),
            ("modify", 2),
            ("delete", 3),
            ("print", 4),
        ];
        let fn_names: &[(&str, i64)] = &[
            ("same_str", 0),
            ("starts_with", 1),
            ("less", 2),
            ("equal", 3),
            ("greater", 4),
            ("expr", 5),
            ("ends_with", 6),
        ];
        walk_opts(
            args,
            &["mode", "key", "value", "function", "expr", "file", "direct"],
            |k, v| {
                match k {
                    "mode" => {
                        f.mode =
                            parse_int_named(v, mode_names, 0.0, (METADATA_NB - 1) as f64)? as i32
                    }
                    "key" => f.key = Some(strip_quotes(v)),
                    "value" => f.value = Some(strip_quotes(v)),
                    "function" => {
                        f.function =
                            parse_int_named(v, fn_names, 0.0, (METADATAF_NB - 1) as f64)? as i32
                    }
                    "expr" => f.expr_str = Some(strip_quotes(v)),
                    "file" => f.file_str = Some(strip_quotes(v)),
                    "direct" => f.direct = parse_bool_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;

        // init()
        if f.key.is_none() && f.mode != METADATA_PRINT && f.mode != METADATA_DELETE {
            return Err(EINVAL);
        }
        if (f.mode == METADATA_MODIFY || f.mode == METADATA_ADD) && f.value.is_none() {
            return Err(EINVAL);
        }
        if f.function == METADATAF_EXPR {
            let Some(expr_str) = f.expr_str.clone() else {
                return Err(EINVAL);
            };
            f.expr = Some(av_expr_parse(
                &expr_str,
                &["VALUE1", "VALUE2", "FRAMEVAL", "USERVAL"],
                &[],
                &[],
                &[],
                &[],
            )?);
        }
        if let Some(path) = f.file_str.clone() {
            if path == "-" {
                f.file = Some(MetadataFile::Stdout(std::io::BufWriter::new(
                    std::io::stdout(),
                )));
            } else {
                let file = std::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&path)
                    .map_err(|_| EINVAL)?;
                f.file = Some(MetadataFile::Path(std::io::BufWriter::new(file)));
            }
        }
        Ok(f)
    }

    fn print(&mut self, msg: &str) {
        if self.mode == METADATA_PRINT && self.file.is_some() {
            let direct = self.direct;
            if let Some(file) = self.file.as_mut() {
                file.write_all(msg, direct);
            }
        } else {
            self.logs.push(msg.to_string());
        }
    }

    fn print_frame_header(&mut self, pts: i64, time_base: AVRational) {
        let line = format!(
            "frame:{:<4} pts:{:<7} pts_time:{}\n",
            self.frame_count_out,
            av_ts2str(pts),
            av_ts2timestr(pts, time_base)
        );
        self.print(&line);
    }

    /// The C `compare` function pointer.
    fn compare(&mut self, value1: &str, value2: &str) -> bool {
        match self.function {
            METADATAF_SAME_STR => value1 == value2,
            METADATAF_STARTS_WITH => value1.starts_with(value2),
            METADATAF_ENDS_WITH => {
                let len1 = value1.len() as i32;
                let len2 = value2.len() as i32;
                let off = (len1 - len2).max(0) as usize;
                // strncmp(value1 + FFMAX(len1 - len2, 0), value2, len2).
                let a = &value1.as_bytes()[off..];
                let b = value2.as_bytes();
                let n = (len2.max(0) as usize).min(a.len().max(b.len()));
                let mut eq = true;
                for i in 0..n {
                    let ca = a.get(i).copied().unwrap_or(0);
                    let cb = b.get(i).copied().unwrap_or(0);
                    if ca != cb {
                        eq = false;
                        break;
                    }
                    if ca == 0 {
                        break;
                    }
                }
                eq
            }
            METADATAF_LESS => {
                let (Some(f1), Some(f2)) = (
                    c_float_prefix(value1).map(|v| v as f32),
                    c_float_prefix(value2).map(|v| v as f32),
                ) else {
                    return false;
                };
                (f1 - f2) < FLT_EPSILON
            }
            METADATAF_EQUAL => {
                let (Some(f1), Some(f2)) = (
                    c_float_prefix(value1).map(|v| v as f32),
                    c_float_prefix(value2).map(|v| v as f32),
                ) else {
                    return false;
                };
                (f1 - f2).abs() < FLT_EPSILON
            }
            METADATAF_GREATER => {
                let (Some(f1), Some(f2)) = (
                    c_float_prefix(value1).map(|v| v as f32),
                    c_float_prefix(value2).map(|v| v as f32),
                ) else {
                    return false;
                };
                (f2 - f1) < FLT_EPSILON
            }
            METADATAF_EXPR => {
                let (Some(f1), Some(f2)) = (c_float_prefix(value1), c_float_prefix(value2)) else {
                    return false;
                };
                self.var_values[0] = f1; // VALUE1
                self.var_values[2] = f1; // FRAMEVAL
                self.var_values[1] = f2; // VALUE2
                self.var_values[3] = f2; // USERVAL
                let Some(expr) = self.expr.as_mut() else {
                    return false;
                };
                av_expr_eval(expr, &self.var_values, &mut ()) != 0.0
            }
            _ => false,
        }
    }
}

impl FilterInstance for MetadataFilter {
    fn name(&self) -> &str {
        "metadata"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        let key_lookup = self.key.clone().unwrap_or_default();
        let flags = if self.key.is_none() {
            AV_DICT_IGNORE_SUFFIX
        } else {
            0
        };
        let found = av_dict_get(frame.metadata.as_ref(), &key_lookup, None, flags)
            .map(|e| (e.key.clone(), e.value.clone()));

        match self.mode {
            METADATA_SELECT => {
                if let Some((_, Some(_))) = &found {
                    if self.value.is_none() {
                        self.frame_count_out += 1;
                        return Ok(frame);
                    }
                }
                if let (Some((_, Some(v))), Some(want)) = (&found, self.value.clone()) {
                    if self.compare(v, &want) {
                        self.frame_count_out += 1;
                        return Ok(frame);
                    }
                }
                Err(EAGAIN)
            }
            METADATA_ADD => {
                if found.as_ref().map(|(_, v)| v.is_some()).unwrap_or(false) {
                    // already present
                } else {
                    let key = self.key.clone();
                    let val = self.value.clone();
                    av_dict_set(&mut frame.metadata, key.as_deref(), val.as_deref(), 0);
                }
                self.frame_count_out += 1;
                Ok(frame)
            }
            METADATA_MODIFY => {
                if found.as_ref().map(|(_, v)| v.is_some()).unwrap_or(false) {
                    let key = self.key.clone();
                    let val = self.value.clone();
                    av_dict_set(&mut frame.metadata, key.as_deref(), val.as_deref(), 0);
                }
                self.frame_count_out += 1;
                Ok(frame)
            }
            METADATA_PRINT => {
                if self.key.is_none() {
                    let dict = frame.metadata.as_ref();
                    if let Some(first) = av_dict_get(dict, "", None, AV_DICT_IGNORE_SUFFIX) {
                        self.print_frame_header(frame.pts, link.time_base);
                        self.print(&format!(
                            "{}={}\n",
                            first.key,
                            first.value.clone().unwrap_or_default()
                        ));
                        let mut prev = Some(first);
                        while let Some(e) = av_dict_iterate(dict, prev) {
                            self.print(&format!(
                                "{}={}\n",
                                e.key,
                                e.value.clone().unwrap_or_default()
                            ));
                            prev = Some(e);
                        }
                    }
                } else if let Some((_, Some(v))) = &found {
                    let matched = self.value.is_none() || {
                        let want = self.value.clone().unwrap_or_default();
                        self.compare(v, &want)
                    };
                    if matched {
                        let key = self.key.clone().unwrap_or_default();
                        self.print_frame_header(frame.pts, link.time_base);
                        self.print(&format!("{key}={v}\n"));
                    }
                }
                self.frame_count_out += 1;
                Ok(frame)
            }
            METADATA_DELETE => {
                if self.key.is_none() {
                    frame.metadata = None;
                } else if let Some((_, Some(v))) = &found {
                    let remove = self.value.is_none() || {
                        let want = self.value.clone().unwrap_or_default();
                        self.compare(v, &want)
                    };
                    if remove {
                        let key = self.key.clone();
                        av_dict_set(&mut frame.metadata, key.as_deref(), None, 0);
                    }
                }
                self.frame_count_out += 1;
                Ok(frame)
            }
            _ => Err(EINVAL),
        }
    }
}

// ================================================================ sidedata
//
// Port of the video half of f_sidedata.c (CONFIG_SIDEDATA_FILTER). The
// audio half (`asidedata`) shares the same C code.

/// `enum SideDataMode`.
pub const SIDEDATA_SELECT: i32 = 0;
pub const SIDEDATA_DELETE: i32 = 1;
pub const SIDEDATA_NB: i32 = 2;

/// The `type` unit's named constants, in upstream `AVOption` table order.
/// Deprecated aliases (`S12M_TIMECOD`) and duplicate names
/// (`DETECTION_BOUNDING_BOXES`/`DETECTION_BBOXES`) are kept.
pub const SIDEDATA_TYPE_NAMES: &[(&str, i64)] = &[
    ("PANSCAN", frame_side_data::PANSCAN as i64),
    ("A53_CC", frame_side_data::A53_CC as i64),
    ("STEREO3D", frame_side_data::STEREO3D as i64),
    ("MATRIXENCODING", frame_side_data::MATRIXENCODING as i64),
    ("DOWNMIX_INFO", frame_side_data::DOWNMIX_INFO as i64),
    ("REPLAYGAIN", frame_side_data::REPLAYGAIN as i64),
    ("DISPLAYMATRIX", frame_side_data::DISPLAYMATRIX as i64),
    ("AFD", frame_side_data::AFD as i64),
    ("MOTION_VECTORS", frame_side_data::MOTION_VECTORS as i64),
    ("SKIP_SAMPLES", frame_side_data::SKIP_SAMPLES as i64),
    (
        "AUDIO_SERVICE_TYPE",
        frame_side_data::AUDIO_SERVICE_TYPE as i64,
    ),
    (
        "MASTERING_DISPLAY_METADATA",
        frame_side_data::MASTERING_DISPLAY_METADATA as i64,
    ),
    ("GOP_TIMECODE", frame_side_data::GOP_TIMECODE as i64),
    ("SPHERICAL", frame_side_data::SPHERICAL as i64),
    (
        "CONTENT_LIGHT_LEVEL",
        frame_side_data::CONTENT_LIGHT_LEVEL as i64,
    ),
    ("ICC_PROFILE", frame_side_data::ICC_PROFILE as i64),
    ("S12M_TIMECOD", frame_side_data::S12M_TIMECODE as i64),
    ("S12M_TIMECODE", frame_side_data::S12M_TIMECODE as i64),
    ("DYNAMIC_HDR_PLUS", frame_side_data::DYNAMIC_HDR_PLUS as i64),
    (
        "REGIONS_OF_INTEREST",
        frame_side_data::REGIONS_OF_INTEREST as i64,
    ),
    ("VIDEO_ENC_PARAMS", frame_side_data::VIDEO_ENC_PARAMS as i64),
    ("SEI_UNREGISTERED", frame_side_data::SEI_UNREGISTERED as i64),
    (
        "FILM_GRAIN_PARAMS",
        frame_side_data::FILM_GRAIN_PARAMS as i64,
    ),
    (
        "DETECTION_BOUNDING_BOXES",
        frame_side_data::DETECTION_BBOXES as i64,
    ),
    ("DETECTION_BBOXES", frame_side_data::DETECTION_BBOXES as i64),
    ("DOVI_RPU_BUFFER", frame_side_data::DOVI_RPU_BUFFER as i64),
    ("DOVI_METADATA", frame_side_data::DOVI_METADATA as i64),
    (
        "DYNAMIC_HDR_VIVID",
        frame_side_data::DYNAMIC_HDR_VIVID as i64,
    ),
    (
        "AMBIENT_VIEWING_ENVIRONMENT",
        frame_side_data::AMBIENT_VIEWING_ENVIRONMENT as i64,
    ),
    ("VIDEO_HINT", frame_side_data::VIDEO_HINT as i64),
    ("GAIN_MAP_PARAMS", frame_side_data::GAIN_MAP_PARAMS as i64),
];

/// `sidedata`: select or delete frame side data.
pub struct SideDataFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` option.
    pub mode: i32,
    /// `type` option (`AVFrameSideDataType` or -1).
    pub type_: i32,
}

impl SideDataFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut mode = 0i32;
        let mut type_ = -1i32;
        walk_opts(args, &["mode", "type"], |k, v| {
            match k {
                "mode" => {
                    mode = parse_int_named(
                        v,
                        &[("select", 0), ("delete", 1)],
                        0.0,
                        (SIDEDATA_NB - 1) as f64,
                    )? as i32
                }
                "type" => {
                    type_ = parse_int_named(v, SIDEDATA_TYPE_NAMES, -1.0, i32::MAX as f64)? as i32
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        if type_ == -1 && mode != SIDEDATA_DELETE {
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode,
            type_,
        }))
    }
}

impl FilterInstance for SideDataFilter {
    fn name(&self) -> &str {
        "sidedata"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        let has = self.type_ != -1 && av_frame_get_side_data(&frame, self.type_).is_some();
        match self.mode {
            SIDEDATA_SELECT => {
                if has {
                    Ok(frame)
                } else {
                    Err(EAGAIN)
                }
            }
            SIDEDATA_DELETE => {
                if self.type_ == -1 {
                    while let Some(first) = frame.side_data.first() {
                        let t = first.type_;
                        av_frame_remove_side_data(&mut frame, t);
                    }
                } else if has {
                    av_frame_remove_side_data(&mut frame, self.type_);
                }
                Ok(frame)
            }
            _ => Err(EINVAL),
        }
    }
}

// =================================================================== perms
//
// Port of the video half of f_perms.c (CONFIG_PERMS_FILTER). The audio half
// (`aperms`) shares the same C code.

const PERM_RO: usize = 0;
const PERM_RW: usize = 1;

/// `perms`: set the writability of the output frame.
pub struct PermsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` option.
    pub mode: i32,
    /// `seed` option (resolved when `-1`).
    pub seed: i64,
    lfg: AVLFG,
    /// Lines the C filter logs at verbose level.
    pub logs: Vec<String>,
}

impl PermsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut mode = 0i32;
        let mut seed = -1i64;
        walk_opts(args, &["mode", "seed"], |k, v| {
            match k {
                "mode" => {
                    mode = parse_int_named(
                        v,
                        &[
                            ("none", 0),
                            ("ro", 1),
                            ("rw", 2),
                            ("toggle", 3),
                            ("random", 4),
                        ],
                        0.0,
                        4.0,
                    )? as i32
                }
                "seed" => seed = parse_i64_opt(v, -1, u32::MAX as i64)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        if seed == -1 {
            seed = i64::from(av_get_random_seed());
        }
        let mut lfg = AVLFG::default();
        av_lfg_init(&mut lfg, seed as u32);
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode,
            seed,
            lfg,
            logs: Vec::new(),
        }))
    }

    /// The `random seed: 0x%08x` line the C `init()` logs at info level.
    #[must_use]
    pub fn seed_log(&self) -> String {
        format!("random seed: 0x{:08x}", self.seed as u32)
    }
}

impl FilterInstance for PermsFilter {
    fn name(&self) -> &str {
        "perms"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        let in_perm = if av_frame_is_writable(&frame) != 0 {
            PERM_RW
        } else {
            PERM_RO
        };
        let out_perm = match self.mode {
            3 => {
                // toggle
                if in_perm == PERM_RO { PERM_RW } else { PERM_RO }
            }
            4 => {
                // random
                if av_lfg_get(&mut self.lfg) & 1 != 0 {
                    PERM_RW
                } else {
                    PERM_RO
                }
            }
            1 => PERM_RO,
            2 => PERM_RW,
            _ => in_perm,
        };
        let perm_str = ["RO", "RW"];
        self.logs.push(format!(
            "{} -> {}{}",
            perm_str[in_perm],
            perm_str[out_perm],
            if in_perm == out_perm { " (no-op)" } else { "" }
        ));
        if in_perm == PERM_RO && out_perm == PERM_RW {
            let ret = av_frame_make_writable(&mut frame);
            if ret < 0 {
                return Err(ret);
            }
            Ok(frame)
        } else if in_perm == PERM_RW && out_perm == PERM_RO {
            av_frame_clone(&frame).ok_or(-12)
        } else {
            Ok(frame)
        }
    }
}

// ================================================================== tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_g_matches_c() {
        assert_eq!(fmt_g6(0.0), "0");
        assert_eq!(fmt_g6(-0.0), "-0");
        assert_eq!(fmt_g6(0.2), "0.2");
        assert_eq!(fmt_g6(1.0), "1");
        assert_eq!(fmt_g6(0.4), "0.4");
        assert_eq!(fmt_g6(1.6), "1.6");
        assert_eq!(fmt_g6(0.0001), "0.0001");
        assert_eq!(fmt_g6(0.00001), "1e-05");
        assert_eq!(fmt_g6(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g6(1.0 / 3.0), "0.333333");
        assert_eq!(fmt_g6(f64::NAN), "nan");
        assert_eq!(fmt_g6(f64::INFINITY), "inf");
        // Rounding can change the %e/%f decision: values checked against
        // C's printf("%.6g") (via Python's %g).
        assert_eq!(fmt_g6(0.0000999999), "9.99999e-05");
        assert_eq!(fmt_g6(999999.5), "1e+06");
        assert_eq!(fmt_g6(1_000_000.5), "1e+06");
        assert_eq!(fmt_g6(123456.789), "123457");
        assert_eq!(fmt_g6(0.1 + 0.2), "0.3");
        assert_eq!(fmt_g6(9.999999e-5), "0.0001");
        assert_eq!(fmt_g6(2.0 / 3.0), "0.666667");
        assert_eq!(fmt_g6(1e20), "1e+20");
        assert_eq!(fmt_g6(1e-20), "1e-20");
        assert_eq!(fmt_g6(0.000123456789), "0.000123457");
    }

    #[test]
    fn d2ts_is_x86_cvttsd2si() {
        assert_eq!(d2ts(1.9), 1);
        assert_eq!(d2ts(-1.9), -1);
        assert_eq!(d2ts(f64::NAN), AV_NOPTS_VALUE);
        assert_eq!(d2ts(f64::INFINITY), AV_NOPTS_VALUE);
        assert_eq!(d2ts(f64::NEG_INFINITY), AV_NOPTS_VALUE);
        assert_eq!(d2ts(i64::MIN as f64), AV_NOPTS_VALUE);
    }

    #[test]
    fn c_float_prefix_matches_sscanf() {
        assert_eq!(c_float_prefix("  -1.5x"), Some(-1.5));
        assert_eq!(c_float_prefix(".5"), Some(0.5));
        assert_eq!(c_float_prefix("5."), Some(5.0));
        assert_eq!(c_float_prefix("1e3"), Some(1000.0));
        assert_eq!(c_float_prefix("1e"), Some(1.0));
        assert_eq!(c_float_prefix("abc"), None);
        assert_eq!(c_float_prefix("inf"), Some(f64::INFINITY));
        assert_eq!(c_float_prefix("-infinity"), Some(f64::NEG_INFINITY));
        assert!(c_float_prefix("nan").unwrap().is_nan());
    }
}
