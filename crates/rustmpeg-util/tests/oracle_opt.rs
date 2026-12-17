//! Oracle differential test for [`rustmpeg_util::opt`] against real ffmpeg
//! help output.
//!
//! `tests/fixtures/opt_help.txt` is the `AVCodecContext AVOptions:` block of
//! `ffmpeg -h full` captured verbatim from system ffmpeg 9.1
//! (9.1-full_build-www.gyan.dev). Every option group (an option line plus its
//! named-constant lines) is parsed back into an `AVOption` table, defaults are
//! applied with `av_opt_set_defaults()`, and `av_opt_show2()` must reproduce
//! the fixture text byte for byte: type names, flags column, help text,
//! ranges and default formatting for every AVOption type that occurs.
//!
//! Reconstruction notes:
//! * The numeric value of a FLAGS constant is not printed by ffmpeg (the
//!   `log_type()` of a CONST under a FLAGS parent prints nothing), so the test
//!   assigns distinct bits: named bits for the constants listed in the
//!   default string, or bits disjoint from a hexadecimal default. The
//!   rendered flags string is still compared exactly.
//! * Groups whose default text cannot be inverted losslessly are reported
//!   and skipped; the test asserts a high minimum number of exact matches.

use std::sync::Arc;

use rustmpeg_util::opt::*;
use rustmpeg_util::pixfmt::av_pix_fmt_from_name;
use rustmpeg_util::samplefmt::av_get_sample_fmt;

const FIXTURE: &str = include_str!("fixtures/opt_help.txt");

#[derive(Debug)]
struct Group {
    option: String,
    consts: Vec<String>,
}

#[derive(Debug)]
struct OptionSpec {
    name: String,
    type_: AVOptionType,
    array: bool,
    flags: i32,
    help: String,
    ranges: Vec<(f64, f64)>,
    default: Option<String>,
}

#[derive(Debug)]
struct ConstSpec {
    name: String,
    value_text: Option<String>,
    flags: i32,
    help: String,
}

fn groups() -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for line in FIXTURE.lines() {
        let line = line.trim_start_matches('\u{feff}');
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        if line.starts_with("     ") {
            if let Some(g) = groups.last_mut() {
                g.consts.push(line.to_string());
            }
        } else if line.starts_with("  ") {
            groups.push(Group {
                option: line.to_string(),
                consts: Vec::new(),
            });
        }
    }
    groups
}

fn parse_flags(s: &str) -> i32 {
    const TABLE: &[(usize, char, i32)] = &[
        (0, 'E', AV_OPT_FLAG_ENCODING_PARAM),
        (1, 'D', AV_OPT_FLAG_DECODING_PARAM),
        (2, 'F', AV_OPT_FLAG_FILTERING_PARAM),
        (3, 'V', AV_OPT_FLAG_VIDEO_PARAM),
        (4, 'A', AV_OPT_FLAG_AUDIO_PARAM),
        (5, 'S', AV_OPT_FLAG_SUBTITLE_PARAM),
        (6, 'X', AV_OPT_FLAG_EXPORT),
        (7, 'R', AV_OPT_FLAG_READONLY),
        (8, 'B', AV_OPT_FLAG_BSF_PARAM),
        (9, 'T', AV_OPT_FLAG_RUNTIME_PARAM),
        (10, 'P', AV_OPT_FLAG_DEPRECATED),
    ];
    let mut flags = 0;
    for (idx, ch, bit) in TABLE {
        if s.as_bytes().get(*idx) == Some(&(*ch as u8)) {
            flags |= bit;
        }
    }
    flags
}

fn parse_type(s: &str) -> Option<(AVOptionType, bool)> {
    let t = s.trim();
    let (inner, array) = match t.strip_prefix('[') {
        Some(rest) => (rest.trim_end_matches(']').trim(), true),
        None => (t, false),
    };
    let typ = match inner {
        "<flags>" => AVOptionType::FLAGS,
        "<int>" => AVOptionType::INT,
        "<int64>" => AVOptionType::INT64,
        "<double>" => AVOptionType::DOUBLE,
        "<float>" => AVOptionType::FLOAT,
        "<string>" => AVOptionType::STRING,
        "<rational>" => AVOptionType::RATIONAL,
        "<binary>" => AVOptionType::BINARY,
        "<dictionary>" => AVOptionType::DICT,
        "<uint64>" => AVOptionType::UINT64,
        "<image_size>" => AVOptionType::IMAGE_SIZE,
        "<pix_fmt>" => AVOptionType::PIXEL_FMT,
        "<sample_fmt>" => AVOptionType::SAMPLE_FMT,
        "<video_rate>" => AVOptionType::VIDEO_RATE,
        "<duration>" => AVOptionType::DURATION,
        "<color>" => AVOptionType::COLOR,
        "<boolean>" => AVOptionType::BOOL,
        "<channel_layout>" => AVOptionType::CHLAYOUT,
        "<unsigned>" => AVOptionType::UINT,
        _ => return None,
    };
    let typ = if array {
        AVOptionType(typ.0 | AVOptionType::FLAG_ARRAY.0)
    } else {
        typ
    };
    Some((typ, array))
}

/// Parse the value grammar of `log_value()` / `log_int_value()`.
fn parse_value_text(s: &str) -> Option<f64> {
    Some(match s {
        "INT_MAX" => f64::from(i32::MAX),
        "INT_MIN" => f64::from(i32::MIN),
        "UINT32_MAX" => f64::from(u32::MAX),
        "I64_MAX" => i64::MAX as f64,
        "I64_MIN" => i64::MIN as f64,
        "FLT_MAX" => f64::from(f32::MAX),
        "FLT_MIN" => f64::from(f32::MIN_POSITIVE),
        "-FLT_MAX" => -f64::from(f32::MAX),
        "-FLT_MIN" => -f64::from(f32::MIN_POSITIVE),
        "DBL_MAX" => f64::MAX,
        "DBL_MIN" => f64::MIN_POSITIVE,
        "-DBL_MAX" => -f64::MAX,
        "-DBL_MIN" => -f64::MIN_POSITIVE,
        _ => s.parse::<f64>().ok()?,
    })
}

fn parse_option_line(line: &str) -> Option<OptionSpec> {
    // "  " + ('-' or ' ') + %-17s + " " + %-12s + " " + 11 flag chars + rest
    // Fields are minimum widths: longer names/types shift the rest right.
    let name_start = 3;
    let name_end = line[name_start..]
        .find(' ')
        .map_or(line.len(), |i| name_start + i);
    let name = line.get(name_start..name_end)?.trim().to_string();
    let shift = name_end.saturating_sub(name_start + 17);
    let type_start = 21 + shift;
    let tail = line.get(type_start..)?;
    let trimmed = tail.trim_start();
    let lead = tail.len() - trimmed.len();
    let type_text = if trimmed.starts_with('[') {
        &trimmed[..=trimmed.find(']')?]
    } else {
        trimmed.split_whitespace().next()?
    };
    let (type_, array) = parse_type(type_text)?;
    // log_type() prints "[%-10s]" (no trailing space) for arrays and
    // "%-12s " otherwise.
    let type_width = type_text.len().max(12) + usize::from(!array);
    let flags_start = type_start + lead + type_width;
    let flags = parse_flags(line.get(flags_start..flags_start + 11)?);
    let rest = line.get(flags_start + 11..).unwrap_or("");
    let mut s = rest;
    let mut default = None;
    if let Some(pos) = s.rfind(" (default ") {
        if s.ends_with(')') {
            default = Some(s[pos + " (default ".len()..s.len() - 1].to_string());
            s = &s[..pos];
        }
    }
    let mut ranges = Vec::new();
    while let Some(pos) = s.rfind(" (from ") {
        if !s.ends_with(')') {
            break;
        }
        let inner = &s[pos + " (from ".len()..s.len() - 1];
        let Some((a, b)) = inner.split_once(" to ") else {
            break;
        };
        let (Some(a), Some(b)) = (parse_value_text(a), parse_value_text(b)) else {
            break;
        };
        ranges.insert(0, (a, b));
        s = &s[..pos];
    }
    let help = s.strip_prefix(' ').unwrap_or(s).to_string();
    Some(OptionSpec {
        name,
        type_,
        array,
        flags,
        help,
        ranges,
        default,
    })
}

fn parse_const_line(line: &str) -> Option<ConstSpec> {
    // "     " + %-15s + " " + %-12s + " " + 11 flag chars + rest
    let name_start = 5;
    let name_end = line[name_start..]
        .find(' ')
        .map_or(line.len(), |i| name_start + i);
    let name = line.get(name_start..name_end)?.trim().to_string();
    let shift = name_end.saturating_sub(name_start + 15);
    let type_start = 21 + shift;
    let type_field = line.get(type_start..type_start + 13)?.trim();
    let flags_start = type_start + 13;
    let flags = parse_flags(line.get(flags_start..flags_start + 11)?);
    let rest = line.get(flags_start + 11..).unwrap_or("");
    let help = rest.strip_prefix(' ').unwrap_or(rest).to_string();
    Some(ConstSpec {
        name,
        value_text: if type_field.is_empty() {
            None
        } else {
            Some(type_field.to_string())
        },
        flags,
        help,
    })
}

/// Inverse of `format_duration()`.
fn parse_duration(s: &str) -> Option<i64> {
    if s == "INT64_MAX" {
        return Some(i64::MAX);
    }
    if s == "INT64_MIN" {
        return Some(i64::MIN);
    }
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let parts: Vec<&str> = rest.split(':').collect();
    let (h, m, sec) = match parts.len() {
        1 => (0i64, 0i64, parts[0]),
        2 => (0, parts[0].parse().ok()?, parts[1]),
        3 => (parts[0].parse().ok()?, parts[1].parse().ok()?, parts[2]),
        _ => return None,
    };
    let (whole, frac) = sec.split_once('.').unwrap_or((sec, ""));
    let whole: i64 = whole.parse().ok()?;
    let mut micros = 0i64;
    let mut scale = 100_000i64;
    for c in frac.bytes() {
        if !c.is_ascii_digit() {
            return None;
        }
        micros += scale * i64::from(c - b'0');
        scale /= 10;
    }
    let total = (h * 3600 + m * 60) * 1_000_000 + whole * 1_000_000 + micros;
    Some(if neg { -total } else { total })
}

struct Built {
    class: Arc<AVClass>,
    expected: String,
}

fn build_group(g: &Group) -> Result<Built, String> {
    let spec = parse_option_line(&g.option).ok_or("unparsable option line")?;
    let consts: Vec<ConstSpec> = g
        .consts
        .iter()
        .map(|l| parse_const_line(l).ok_or_else(|| "unparsable const line".to_string()))
        .collect::<Result<_, _>>()?;
    let is_const_parent = matches!(
        spec.type_.base(),
        AVOptionType::INT | AVOptionType::INT64
    );
    let unit = if consts.is_empty() { None } else { Some("oracle_unit") };

    let mut options: Vec<AVOption> = Vec::new();
    let mut const_values: Vec<(String, i64)> = Vec::new();
    for c in &consts {
        let value: i64 = match &c.value_text {
            Some(t) if is_const_parent => t
                .parse()
                .map_err(|_| format!("bad const value {t}"))?,
            _ => 0, // assigned below for flags
        };
        const_values.push((c.name.clone(), value));
    }

    // Default value first (flags constant bit assignment depends on it).
    let mut default_val = OptDefaultValue::Int(0);
    match spec.type_.base() {
        AVOptionType::FLAGS => {
            let text = spec.default.clone().unwrap_or_default();
            if consts.is_empty() {
                let v = i64::from_str_radix(&text, 16)
                    .map_err(|_| format!("bad flags default {text}"))?;
                default_val = OptDefaultValue::Int(v);
            } else if text.contains(|c: char| c.is_ascii_digit()) && !text.contains('+') && !text.is_empty() {
                let v = i64::from_str_radix(&text, 16)
                    .map_err(|_| format!("bad flags hex default {text}"))?;
                // assign bits disjoint from the default value
                let mut bit = 1u32;
                for (name, value) in &mut const_values {
                    while (v as u32) & bit != 0 {
                        bit <<= 1;
                    }
                    *value = i64::from(bit);
                    let _ = name;
                    bit <<= 1;
                }
                default_val = OptDefaultValue::Int(v);
            } else {
                let names: Vec<&str> = text.split('+').collect();
                let mut bits: i64 = 0;
                let mut bit = 1i64;
                for (name, value) in &mut const_values {
                    if names.contains(&name.as_str()) {
                        *value = bit;
                        bits |= bit;
                    } else {
                        *value = 0;
                    }
                    bit <<= 1;
                }
                // unnamed consts get distinct bits too
                for (name, value) in &mut const_values {
                    if *value == 0 && !names.contains(&name.as_str()) {
                        *value = bit;
                        bit <<= 1;
                    }
                }
                default_val = OptDefaultValue::Int(bits);
            }
        }
        AVOptionType::BOOL => {
            default_val = OptDefaultValue::Int(match spec.default.as_deref() {
                Some("true") => 1,
                Some("false") => 0,
                Some("auto") => -1,
                None => 0,
                Some(t) => return Err(format!("bad bool default {t}")),
            });
        }
        AVOptionType::INT | AVOptionType::INT64 | AVOptionType::UINT | AVOptionType::UINT64 => {
            let v = match spec.default.as_deref() {
                None => 0,
                Some(t) => {
                    if let Some((_, value)) = const_values.iter().find(|(n, _)| n == t) {
                        *value
                    } else {
                        parse_value_text(t)
                            .ok_or_else(|| format!("bad int default {t}"))? as i64
                    }
                }
            };
            default_val = OptDefaultValue::Int(v);
        }
        AVOptionType::FLOAT | AVOptionType::DOUBLE => {
            let d = match spec.default.as_deref() {
                None => 0.0,
                Some(t) => parse_value_text(t).ok_or_else(|| format!("bad float default {t}"))?,
            };
            default_val = OptDefaultValue::Double(d);
        }
        AVOptionType::RATIONAL => {
            let d = match spec.default.as_deref() {
                None => 0.0,
                Some(t) => {
                    let (n, de) = t.split_once('/').ok_or_else(|| format!("bad rational {t}"))?;
                    let n: f64 = n.parse().map_err(|_| format!("bad rational {t}"))?;
                    let de: f64 = de.parse().map_err(|_| format!("bad rational {t}"))?;
                    n / de
                }
            };
            default_val = OptDefaultValue::Double(d);
        }
        AVOptionType::DURATION => {
            let v = match spec.default.as_deref() {
                None => 0,
                Some(t) => parse_duration(t).ok_or_else(|| format!("bad duration {t}"))?,
            };
            default_val = OptDefaultValue::Int(v);
        }
        AVOptionType::PIXEL_FMT => {
            let v = match spec.default.as_deref() {
                None => 0,
                Some(t) => av_pix_fmt_from_name(t).unwrap_or(-1) as i64,
            };
            default_val = OptDefaultValue::Int(v);
        }
        AVOptionType::SAMPLE_FMT => {
            let v = match spec.default.as_deref() {
                None => 0,
                Some(t) => i64::from(av_get_sample_fmt(t)),
            };
            default_val = OptDefaultValue::Int(v);
        }
        AVOptionType::STRING
        | AVOptionType::COLOR
        | AVOptionType::IMAGE_SIZE
        | AVOptionType::VIDEO_RATE
        | AVOptionType::CHLAYOUT
        | AVOptionType::DICT
        | AVOptionType::BINARY => {
            default_val = OptDefaultValue::Str(spec.default.clone());
        }
        _ => {
            if spec.array {
                default_val = OptDefaultValue::Array(AVOptionArrayDef {
                    def: spec.default.clone(),
                    ..AVOptionArrayDef::default()
                });
            }
        }
    }

    let (min, max) = match spec.ranges.first() {
        Some((a, b)) => (*a, *b),
        None => match spec.type_.base() {
            AVOptionType::FLAGS => (0.0, u32::MAX as f64),
            AVOptionType::BOOL => (0.0, 1.0),
            AVOptionType::INT => (i32::MIN as f64, i32::MAX as f64),
            AVOptionType::UINT => (0.0, u32::MAX as f64),
            AVOptionType::INT64 => (i64::MIN as f64, i64::MAX as f64),
            AVOptionType::UINT64 => (0.0, u64::MAX as f64),
            AVOptionType::FLOAT | AVOptionType::DOUBLE => (-f64::MAX, f64::MAX),
            AVOptionType::RATIONAL => (i32::MIN as f64, i32::MAX as f64),
            _ => (f64::MIN, f64::MAX),
        },
    };

    let mut opt = AVOption::new(&spec.name, &spec.help, 8, spec.type_, default_val)
        .range(min, max)
        .flags_bits(spec.flags);
    if let Some(u) = unit {
        opt = opt.unit(u);
    }
    if spec.array {
        if let OptDefaultValue::Array(_) = opt.default_val {
            // already an array default
        } else {
            opt = opt.array(AVOptionArrayDef::default());
        }
    }
    options.push(opt);
    for (i, c) in consts.iter().enumerate() {
        let value = const_values[i].1;
        options.push(
            AVOption::constant(&c.name, &c.help, unit.unwrap_or("oracle_unit"), value)
                .flags_bits(c.flags),
        );
    }

    let class = Arc::new(AVClass::with_options("Oracle", options));
    Ok(Built {
        class,
        expected: format!(
            "Oracle AVOptions:\n{}\n{}",
            g.option,
            if g.consts.is_empty() {
                String::new()
            } else {
                format!("{}\n", g.consts.join("\n"))
            }
        ),
    })
}

#[test]
fn oracle_help_defaults_and_types() {
    let groups = groups();
    assert!(!groups.is_empty());
    let mut matched = 0usize;
    let mut mismatched: Vec<String> = Vec::new();
    for g in &groups {
        let built = match build_group(g) {
            Ok(b) => b,
            Err(e) => {
                mismatched.push(format!("SKIP {:?}: {e}", g.option));
                continue;
            }
        };
        let mut obj = OptObject::new(built.class);
        av_opt_set_defaults(&mut obj);
        let mut out = String::new();
        // opt_list keeps options with ANY requested bit: pass every bit.
        av_opt_show2(&obj, &mut out, 0x7FFFF, 0);
        if out == built.expected {
            matched += 1;
        } else {
            mismatched.push(format!(
                "MISMATCH\n  expected: {:?}\n  actual:   {:?}",
                built.expected, out
            ));
        }
    }
    eprintln!("matched {matched} / {} ({} skipped/mismatched)", groups.len(), mismatched.len());
    if !mismatched.is_empty() {
        for m in mismatched.iter().take(40) {
            eprintln!("{m}");
        }
    }
    assert_eq!(
        mismatched.len(),
        0,
        "matched only {matched} of {} groups",
        groups.len()
    );
}
