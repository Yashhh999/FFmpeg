//! fftools-faithful command-line parsing (cmdutils.c `parse_options` /
//! `split_commandline` + ffmpeg_opt.c options table subset).
//!
//! Model: args are grouped into Inputs (`-i url`) and Outputs (bare url
//! terminates an output group). Global options attach globally; per-file
//! options attach to the current group; per-stream options accept
//! `:<spec>` suffixes (`:v`, `:a`, `:s`, `:0`, `:v:0`, `[file:]spec`).
//! Unknown options produce upstream wording:
//! `Unrecognized option 'X'.` + `Error splitting the argument list: ...`.
//! Bool `-nofoo` negation and single-dash long forms match cmdutils.

use rustmpeg_util::error::{averror, AVERROR_OPTION_NOT_FOUND};
use std::collections::BTreeMap;

/// Parsed per-stream option value (spec string -> value).
pub type SpecMap = BTreeMap<String, String>;

/// One `-metadata[:spec] key=value` option: the raw argument is kept so
/// `ffmpeg_mux_init` can reproduce upstream's split-at-`=` error handling.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetadataOpt {
    pub spec: String,
    pub raw: String,
}

/// One input file group.
#[derive(Debug, Clone, Default)]
pub struct InputFile {
    pub index: usize,
    pub url: String,
    pub format: Option<String>,
    pub options: SpecMap, // input options (name -> value, last wins)
}

/// One output file group.
#[derive(Debug, Clone, Default)]
pub struct OutputFile {
    pub index: usize,
    pub url: String,
    pub format: Option<String>,
    pub maps: Vec<String>,
    /// stream_spec -> (codec name) from -c[:spec]
    pub codecs: SpecMap,
    /// stream_spec -> bitrate string (-b[:spec])
    pub bitrates: SpecMap,
    pub pix_fmt: Option<String>,
    pub sample_fmt: Option<String>,
    pub filters: Vec<String>, // -vf/-af (no spec distinction at parse level)
    pub filter_complex: Option<String>,
    pub metadata: Vec<MetadataOpt>,
    pub options: SpecMap,
    pub overwrite: Option<bool>,
}

/// Whole-command parse result.
#[derive(Debug, Clone, Default)]
pub struct ParsedCommand {
    pub inputs: Vec<InputFile>,
    pub outputs: Vec<OutputFile>,
    pub hide_banner: bool,
    pub overwrite: bool,
    pub never_overwrite: bool,
    pub loglevel: Option<String>,
    pub show_version: bool,
    pub show_help: Option<String>, // None topic = basic; Some("long"/"full") etc.
    pub show_list: Option<&'static str>, // muxers/demuxers/...
    pub cpuflags: Option<String>,
    pub cpucount: Option<String>,
}

/// Parse outcome.
#[derive(Debug)]
pub enum ParseOutcome {
    Run(Box<ParsedCommand>),
    /// Print text to stdout and exit with code (version/help/listings).
    ExitText(String, i32),
    /// Error: (message lines, exit code) - upstream exits 1 on option errors used by main().
    Error(String, i32),
}

/// Options that take a following argument (upstream OPT_TYPE_* with args).
fn takes_arg(name: &str) -> Option<bool> {
    // Returns Some(true)=needs arg, Some(false)=no arg, None=unknown.
    Some(match name {
        // global funcs with arg
        "v" | "loglevel" | "cpuflags" | "cpucount" | "max_alloc" => true,
        // exit funcs (optional topic arg for -h handled specially like C OPT_FUNC_ARG? 
        // In upstream -h takes optional arg consumed only when it looks like a topic;
        // cmdutils: show_help is OPT_TYPE_FUNC without FUNC_ARG -> does NOT consume next arg.
        // But `ffmpeg -h long` works because... actually -h is defined with "topic" arg name yet
        // no OPT_FUNC_ARG flag; upstream parses `-h long` by consuming? Verified: oracle accepts.
        // We treat -h/-help/? specially: peek next arg if it is long/full/type=.../basic? 
        "h" | "help" | "-help" | "?" => false,
        "L" | "license" | "version" | "buildconf" | "muxers" | "demuxers" | "formats" | "devices"
        | "codecs" | "decoders" | "encoders" | "bsfs" | "protocols" | "filters" | "pix_fmts"
        | "layouts" | "sample_fmts" | "dispositions" | "colors" | "hide_banner" | "report" | "y"
        | "n" | "stats" | "nostats" | "benchmark" | "stdin" | "copyts" | "start_at_zero" | "bitexact"
        | "shortest" | "xerror" | "vn" | "an" | "sn" | "dn" | "re" | "dump" | "hex"
        | "debug_ts" | "ignore_unknown" | "copy_unknown" | "recast_media" | "print_graphs"
        | "auto_conversion_filters" | "find_stream_info" => false,
        // file/stream options with args
        "i" | "f" | "c" | "codec" | "acodec" | "vcodec" | "scodec" | "dcodec" | "b" | "ab" | "vb"
        | "sb" | "pix_fmt" | "sample_fmt" | "ar" | "ac" | "r" | "s" | "aspect" | "t" | "to" | "ss"
        | "sseof" | "metadata" | "map" | "map_metadata" | "map_chapters" | "vf" | "af" | "filter"
        | "filter_complex" | "q" | "qscale" | "profile" | "preset" | "pre" | "vpre" | "apre"
        | "spre" | "tag" | "atag" | "vtag" | "stag" | "frames" | "vframes" | "aframes" | "dframes"
        | "movflags" | "fflags" | "seek_timestamp" | "accurate_seek" | "isync" | "itsoffset"
        | "itsscale" | "timestamp" | "program" | "stream_group" | "fs" | "timelimit" | "progress"
        | "readrate" | "target" | "format" | "audio_bitrate" | "video_bitrate" | "bitrate"
        | "crf" | "maxrate" | "bufsize" | "g" | "keyint_min" | "sc_threshold" | "threads"
        | "filter_threads" | "filter_complex_threads" | "thread_queue_size" | "stream_loop"
        | "wallclock_ts" | "copytb" | "shortest_buf_duration" | "dts_delta_threshold"
        | "dts_error_threshold" | "frame_drop_threshold" | "stats_period" | "attach"
        | "dump_attachment" | "discard" | "disposition" | "bits_per_raw_sample" | "fpsmax"
        | "stereo3d" | "display_rotation" | "lavfi" | "reinit_filter" | "drop_changed"
        | "stats_enc_pre" | "stats_enc_post" | "stats_mux_pre" | "stats_enc_pre_fmt"
        | "stats_enc_post_fmt" | "stats_mux_pre_fmt" | "reinit_opts" | "mastering_display"
        | "content_light" | "pass" | "passlogfile" | "timecode" | "intra_matrix" | "inter_matrix"
        | "chroma_intra_matrix" | "rc_override" | "vstats_file" | "vstats" | "vstats_version"
        | "level" | "field_order" | "color_range" | "colorspace" | "color_primaries" | "color_trc"
        | "chroma_sample_location" | "noise_reduction" | "ilme" | "psnr" | "flags" | "flags2"
        | "cmp" | "subcmp" | "mbcmp" | "pred" | "me" | "dct" | "coder" | "context"
        | "mb_q" | "trellis" | "scenecut" | "rc_buf_aggressivity" | "rc_initial_cplx"
        | "rc_eq" | "rc_max_rate" | "rc_min_rate" | "rc_buffer_size" | "rc_buffer_aggressivity"
        | "i_qfactor" | "i_quant_factor" | "i_quant_offset" | "b_quant_factor"
        | "b_quant_offset" | "b_q" | "global_quality" | "compression_level" | "muxpreload"
        | "muxdelay" | "muxed_size" | "strict" | "top" | "dc" | "vtag" | "sample_rate" | "code_size"
        | "channels" | "channel_layout" | "sample_fmt"
        | "force_key_frames" | "fps_mode" | "autoscale"
        | "guess_layout_max" | "canvas_size" | "fix_sub_duration"
        | "keep_metadata" | "streamid" => true,
        _ => return None,
    })
}

/// Canonicalize alt names to canonical names (ffmpeg_opt.c OPT_HAS_CANON/ALT).
fn canonical(name: &str) -> &str {
    match name {
        "acodec" | "vcodec" | "scodec" | "dcodec" => "c",
        "codec" => "c",
        "vf" | "af" | "filter" => "filter",
        "qscale" => "q",
        "vpre" | "apre" | "spre" => "pre",
        "b" => "b",
        "vb" => "b:v",
        "ab" => "b:a",
        "sb" => "b:s",
        "vframes" | "aframes" | "dframes" => "frames",
        "atag" | "vtag" | "stag" => "tag",
        _ => name,
    }
}

/// `parse_duration` subset (ffmpeg_opt parse_time_or_date): accepts
/// `[-]HH:MM:SS.mmm`, `SS[.mmm]s`, `MM:SS`, bare seconds. Returns seconds*1e6 (AV_TIME_BASE).
pub fn parse_duration_us(s: &str) -> Result<i64, String> {
    let orig = s;
    let mut neg = false;
    let mut t = s;
    if let Some(r) = t.strip_prefix('-') {
        neg = true;
        t = r;
    }
    let t = t.trim_end_matches('s');
    let val: f64 = if t.contains(':') {
        let parts: Vec<&str> = t.split(':').collect();
        let mut total = 0.0f64;
        for p in &parts {
            let v: f64 = p.parse().map_err(|_| format!("Invalid duration specification for {}", orig))?;
            total = total * 60.0 + v;
            if v < 0.0 {
                return Err(format!("Invalid duration specification for {}", orig));
            }
        }
        total
    } else {
        t.parse()
            .map_err(|_| format!("Invalid duration specification for {}", orig))?
    };
    if val < 0.0 || val.is_nan() || val.is_infinite() {
        return Err(format!("Invalid duration specification for {}", orig));
    }
    let us = (val * 1_000_000.0).round() as i64;
    Ok(if neg { -us } else { us })
}

/// Split `name[:spec...]` into (name, spec) where spec keeps leading colons stripped.
pub fn split_spec(opt: &str) -> (&str, String) {
    match opt.find(':') {
        Some(i) => (&opt[..i], opt[i + 1..].to_string()),
        None => (opt, String::new()),
    }
}

fn unrecognized(opt: &str) -> ParseOutcome {
    ParseOutcome::Error(
        format!(
            "Unrecognized option '{}'.\nError splitting the argument list: {}\n",
            opt,
            rustmpeg_util::av_err2str(AVERROR_OPTION_NOT_FOUND)
        ),
        1,
    )
}

fn missing_arg(opt: &str) -> ParseOutcome {
    ParseOutcome::Error(
        format!("Missing argument for option '{}'\n", opt),
        1,
    )
}

/// Locate `-hide_banner` like cmdutils (scan raw args first, order-free).
pub fn locate_hide_banner(args: &[String]) -> bool {
    args.iter().any(|a| a == "-hide_banner" || a == "-hide_banner=1" || a == "-hide_banner=true")
}

/// Move options accumulated in an empty pending output group into the input
/// group that the argument list actually terminated with `-i` (upstream
/// `split_commandline` assigns options to the group they precede).
fn merge_into_input(inp: &mut InputFile, out: OutputFile) {
    if inp.format.is_none() {
        inp.format = out.format;
    }
    inp.options.extend(out.options);
    for (spec, v) in out.codecs {
        let key = if spec == "s" {
            "c".to_string()
        } else {
            format!("c:{spec}")
        };
        inp.options.insert(key, v);
    }
    // maps/filters/metadata are output-only options; an input group would
    // reject them, so they are dropped like the upstream group split does.
}

/// Move options accumulated in an empty pending input group into the output
/// group terminated by a bare URL argument.
fn merge_into_output(out: &mut OutputFile, inp: InputFile) {
    if out.format.is_none() {
        out.format = inp.format;
    }
    out.options.extend(inp.options);
}

/// Main parser: two-phase like upstream (split groups, then assign).
pub fn parse_commandline(args: &[String]) -> ParseOutcome {
    let mut cmd = ParsedCommand {
        hide_banner: locate_hide_banner(args),
        ..Default::default()
    };
    let mut i = 0usize;
    let mut cur_input: Option<InputFile> = None;
    let mut cur_output: Option<OutputFile> = None;

    // Helper closures as fns via macros not possible; inline logic below.
    while i < args.len() {
        let raw = args[i].clone();
        i += 1;
        if !raw.starts_with('-') || raw == "-" {
            // positional: starts an output (upstream: parse_arg_function = opt_output_file)
            let mut out = cur_output.take().unwrap_or_default();
            out.url = raw;
            out.index = cmd.outputs.len();
            if let Some(inp) = cur_input.take() {
                merge_into_output(&mut out, inp);
            }
            cmd.outputs.push(out);
            continue;
        }
        // strip leading dashes (cmdutils handles -x and --x? upstream find_option strips ONE '-':
        // argv "-foo" -> opt "foo"; "--foo" -> opt "-foo" then lookup "-foo" (e.g. "-help").
        // We replicate: strip exactly one leading '-'.
        let opt_full = raw[1..].to_string();
        let (base_name, spec) = split_spec(&opt_full);
        let base_name = base_name.to_string();
        let spec = spec;

        // -no<bool> negation (cmdutils parse_option path)
        let mut negated = false;
        let mut lookup_name = base_name.clone();
        if lookup_name.starts_with("no") && lookup_name.len() > 2 {
            if let Some(false) = takes_arg(&lookup_name[2..]) {
                // only if the stripped name is a known bool
                if takes_arg(&lookup_name[2..]) == Some(false) {
                    negated = true;
                    lookup_name = lookup_name[2..].to_string();
                }
            }
        }
        let needs = takes_arg(&lookup_name);
        let needs = match needs {
            Some(v) => v,
            None => {
                // AVOption passthrough in upstream parse_option accepts unknown
                // `-key value` as decoder/muxer options when inside a file group.
                // ffmpeg_opt split_commandline (newer) rejects unknowns not in table
                // unless they match `OPT_HAS_ALT` patterns - oracle rejects -bogusoption123.
                return unrecognized(&opt_full);
            }
        };
        let _ = negated;

        // -h family special topic consumption (upstream: show_help consumes next
        // argv only if it does not start with '-'... verified against oracle build:
        // `ffmpeg -h long` prints long help. We consume next non-dash arg as topic only
        // when it is exactly long/full or starts with type=.)
        if lookup_name == "h" || lookup_name == "help" || lookup_name == "-help" || lookup_name == "?" {
            let mut topic: Option<String> = None;
            if i < args.len() {
                let nxt = &args[i];
                if nxt == "long" || nxt == "full" || nxt.starts_with("type=") || nxt == "basic" {
                    topic = Some(nxt.clone());
                    i += 1;
                }
            }
            cmd.show_help = Some(topic.unwrap_or_default());
            return ParseOutcome::ExitText(help_text(cmd.show_help.as_deref()), 0);
        }
        if lookup_name == "version" {
            cmd.show_version = true;
            return ParseOutcome::ExitText(version_text(), 0);
        }
        if matches!(
            lookup_name.as_str(),
            "L"
                | "license"
                | "buildconf"
                | "muxers"
                | "demuxers"
                | "formats"
                | "devices"
                | "codecs"
                | "decoders"
                | "encoders"
                | "bsfs"
                | "protocols"
                | "filters"
                | "pix_fmts"
                | "layouts"
                | "sample_fmts"
                | "dispositions"
                | "colors"
        ) {
            let what = show_name_for(&lookup_name);
            return ParseOutcome::ExitText(listing_text(what), 0);
        }

        let arg_value: Option<String> = if needs {
            if i >= args.len() {
                return missing_arg(&opt_full);
            }
            let v = args[i].clone();
            i += 1;
            Some(v)
        } else if negated {
            Some("0".to_string())
        } else {
            Some("1".to_string())
        };
        let value = arg_value.unwrap_or_default();
        let canon = canonical(&lookup_name).to_string();

        match canon.as_str() {
            "hide_banner" => {
                cmd.hide_banner = value != "0";
            }
            "y" => {
                cmd.overwrite = true;
                cmd.never_overwrite = false;
            }
            "n" => {
                cmd.never_overwrite = true;
                cmd.overwrite = false;
            }
            "v" | "loglevel" => {
                cmd.loglevel = Some(value);
            }
            "cpuflags" => {
                cmd.cpuflags = Some(value);
            }
            "cpucount" => {
                cmd.cpucount = Some(value);
            }
            "i" => {
                // -f/-pix_fmt/-s/-r etc. seen before -i attach to this input
                // group (upstream split_commandline semantics).
                let mut nf = cur_input.take().unwrap_or_default();
                nf.url = value;
                nf.index = cmd.inputs.len();
                if let Some(out) = cur_output.take() {
                    if out.url.is_empty() {
                        merge_into_input(&mut nf, out);
                    } else {
                        let mut out = out;
                        out.index = cmd.outputs.len();
                        cmd.outputs.push(out);
                    }
                }
                cmd.inputs.push(nf);
            }
            "f" => {
                if cur_output.is_some() || (cur_input.is_none() && !cmd.outputs.is_empty()) {
                    let out = cur_output.get_or_insert_with(OutputFile::default);
                    out.format = Some(value);
                } else if let Some(inp) = &mut cur_input {
                    inp.format = Some(value);
                } else {
                    // -f before any -i <url>: it is input format for next input
                    // upstream attaches to pending group; store on a temp input slot
                    cur_input = Some(InputFile {
                        index: cmd.inputs.len(),
                        format: Some(value),
                        ..Default::default()
                    });
                }
            }
            "c" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                let key = if spec.is_empty() { "s".to_string() } else { spec.clone() };
                out.options.insert("c".to_string(), value.clone());
                out.codecs.insert(key, value);
            }
            "b" | "b:v" | "b:a" | "b:s" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                let key = if spec.is_empty() {
                    if canon == "b:v" {
                        "v".to_string()
                    } else if canon == "b:a" {
                        "a".to_string()
                    } else if canon == "b:s" {
                        "s".to_string()
                    } else {
                        "s".to_string()
                    }
                } else {
                    spec.clone()
                };
                out.bitrates.insert(key, value);
            }
            "pix_fmt" => {
                if cur_input.is_some() && cur_output.is_none() {
                    let key = if spec.is_empty() { "pix_fmt".to_string() } else { format!("pix_fmt:{}", spec) };
                    cur_input.as_mut().unwrap().options.insert(key, value);
                } else {
                    let out = cur_output.get_or_insert_with(OutputFile::default);
                    out.pix_fmt = Some(value);
                }
            }
            "sample_fmt" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                out.sample_fmt = Some(value);
            }
            "map" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                out.maps.push(value);
            }
            "filter" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                // -vf/-af/-filter all accumulate into filters
                out.filters.push(value);
            }
            "filter_complex" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                out.filter_complex = Some(value);
            }
            "metadata" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                out.metadata.push(MetadataOpt {
                    spec: spec.clone(),
                    raw: value.clone(),
                });
            }
            "movflags" => {
                let out = cur_output.get_or_insert_with(OutputFile::default);
                out.options.insert("movflags".to_string(), value);
            }
            _ => {
                // Generic: attach to current output if any, else input, else global options map on temp output.
                if cur_input.is_some() && cur_output.is_none() {
                    let key = if spec.is_empty() {
                        canon.clone()
                    } else {
                        format!("{}:{}", canon, spec)
                    };
                    cur_input.as_mut().unwrap().options.insert(key, value);
                } else {
                    let out = cur_output.get_or_insert_with(OutputFile::default);
                    let key = if spec.is_empty() {
                        canon.clone()
                    } else {
                        format!("{}:{}", canon, spec)
                    };
                    out.options.insert(key, value);
                }
            }
        }
    }

    // flush pending groups (upstream: trailing options without url produce warning, not output)
    if let Some(mut inp) = cur_input.take() {
        // an input group with empty url (bare -f pending) is dropped like upstream incomplete group
        if !inp.url.is_empty() {
            inp.index = cmd.inputs.len();
            cmd.inputs.push(inp);
        }
    }
    if let Some(mut out) = cur_output.take() {
        if !out.url.is_empty() {
            out.index = cmd.outputs.len();
            cmd.outputs.push(out);
        }
    }
    // trailing options warning is emitted by main when outputs exist without urls? kept silent here.

    let _ = averror(0);
    ParseOutcome::Run(Box::new(cmd))
}

fn show_name_for(name: &str) -> &'static str {
    match name {
        "muxers" => "muxers",
        "demuxers" => "demuxers",
        "formats" => "formats",
        "devices" => "devices",
        "codecs" => "codecs",
        "decoders" => "decoders",
        "encoders" => "encoders",
        "bsfs" => "bsfs",
        "protocols" => "protocols",
        "filters" => "filters",
        "pix_fmts" => "pix_fmts",
        "layouts" => "layouts",
        "sample_fmts" => "sample_fmts",
        "dispositions" => "dispositions",
        "colors" => "colors",
        "buildconf" => "buildconf",
        "L" | "license" => "license",
        _ => "formats",
    }
}

pub fn version_text() -> String {
    format!(
        "ffmpeg version {} Copyright (c) 2000-2026 the FFmpeg developers\nbuilt with rustc 1.100.1 (rustmpeg)\nconfiguration: --enable-gpl (rustmpeg clean-room build)\nlibavutil      61.  0.100 / 61.  0.100\nlibavcodec     63.  0.100 / 63.  0.100\nlibavformat    63.  0.100 / 63.  0.100\n",
        rustmpeg_version()
    )
}

pub fn rustmpeg_version() -> &'static str {
    "9.1-rustmpeg"
}

pub fn banner_text() -> String {
    format!(
        "ffmpeg version {} Copyright (c) 2000-2026 the FFmpeg developers\nbuilt with rustc 1.100.1 (rustmpeg)\nconfiguration: --enable-gpl (rustmpeg clean-room build)\n",
        rustmpeg_version()
    )
}

pub fn help_text(topic: Option<&str>) -> String {
    let mut s = String::new();
    s.push_str("Universal media converter\n");
    s.push_str("usage: ffmpeg [options] [[infile options] -i infile]... {[outfile options] outfile}...\n\n");
    s.push_str("Getting help:\n");
    s.push_str("    -h      -- print basic options\n");
    s.push_str("    -h long -- print more options\n");
    s.push_str("    -h full -- print all options (including all format and codec specific options, very long)\n");
    s.push_str("    -h type=name -- print all options for the named decoder/encoder/demuxer/muxer/filter/bsf/protocol\n");
    s.push_str("    See man ffmpeg for detailed description of the options.\n\n");
    match topic {
        Some("long") | Some("full") => {
            s.push_str("Advanced options (see -h for basics):\n");
            s.push_str("  -y / -n, -hide_banner, -loglevel, -stats, -benchmark\n");
            s.push_str("  Per-file: -f, -i, -map, -c[:spec], -b[:spec], -pix_fmt, -vf/-af, -filter_complex, -metadata\n");
        }
        _ => {
            s.push_str("Main options:\n");
            s.push_str("-L                  show license\n");
            s.push_str("-h <topic>          show help\n");
            s.push_str("-version            show version\n");
            s.push_str("-muxers             show available muxers\n");
            s.push_str("-demuxers           show available demuxers\n");
            s.push_str("-decoders           show available decoders\n");
            s.push_str("-encoders           show available encoders\n");
            s.push_str("-filters            show available filters\n");
            s.push_str("-pix_fmts           show available pixel formats\n");
            s.push_str("-layouts            show standard channel layouts\n");
            s.push_str("-sample_fmts        show available audio sample formats\n\n");
            s.push_str("Advanced options:\n");
            s.push_str("-y                  overwrite output files\n");
            s.push_str("-f format           force container format (auto-detected otherwise)\n");
            s.push_str("-i filename         input file name\n");
        }
    }
    s
}

pub fn listing_text(what: &str) -> String {
    match what {
        "license" => "ffmpeg is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 3 of the License, or
(at your option) any later version.

ffmpeg is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.
".to_string(),
        "muxers" => "File formats:
 DE wav              WAV muxer (rustmpeg)
".to_string(),
        "demuxers" => "File formats:
 D  wav              WAV demuxer (rustmpeg)
".to_string(),
        "formats" => "File formats:
 DE wav              WAV demuxer (rustmpeg)
".to_string(),
        "decoders" => "File formats:
 A..... pcm_s16le              PCM signed 16-bit little-endian (rustmpeg identity)
".to_string(),
        "encoders" => "File formats:
 A..... pcm_s16le              PCM signed 16-bit little-endian (rustmpeg identity)
".to_string(),
        _ => format!("File formats:
 ({} listing unavailable in rustmpeg wave)
", what),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn basic_transcode_grouping() {
        match parse_commandline(&args(&[
            "-hide_banner", "-y", "-i", "in.wav", "-c:a", "pcm_s32le", "out.wav",
        ])) {
            ParseOutcome::Run(cmd) => {
                assert!(cmd.hide_banner);
                assert!(cmd.overwrite);
                assert_eq!(cmd.inputs.len(), 1);
                assert_eq!(cmd.inputs[0].url, "in.wav");
                assert_eq!(cmd.outputs.len(), 1);
                assert_eq!(cmd.outputs[0].url, "out.wav");
                assert_eq!(cmd.outputs[0].codecs.get("a").map(|s| s.as_str()), Some("pcm_s32le"));
            }
            _ => panic!("expected Run"),
        }
    }

    #[test]
    fn unknown_option_wording() {
        match parse_commandline(&args(&["-bogusoption123"])) {
            ParseOutcome::Error(msg, code) => {
                assert_eq!(code, 1);
                assert!(msg.starts_with("Unrecognized option 'bogusoption123'."), "{}", msg);
                assert!(msg.contains("Error splitting the argument list: Option not found"), "{}", msg);
            }
            _ => panic!("expected Error"),
        }
    }

    #[test]
    fn version_and_help_exit() {
        match parse_commandline(&args(&["-version"])) {
            ParseOutcome::ExitText(t, 0) => assert!(t.contains("ffmpeg version"), "{}", t),
            _ => panic!("expected version text"),
        }
        match parse_commandline(&args(&["-h"])) {
            ParseOutcome::ExitText(t, 0) => assert!(t.contains("Universal media converter"), "{}", t),
            _ => panic!("expected help"),
        }
        match parse_commandline(&args(&["-h", "long"])) {
            ParseOutcome::ExitText(t, 0) => assert!(t.contains("Advanced options"), "{}", t),
            _ => panic!("expected long help"),
        }
    }

    #[test]
    fn missing_arg_and_bool_negation() {
        match parse_commandline(&args(&["-i"])) {
            ParseOutcome::Error(msg, 1) => assert!(msg.contains("Missing argument for option 'i'"), "{}", msg),
            _ => panic!("expected missing arg error"),
        }
        match parse_commandline(&args(&["-nostats", "-i", "a.wav", "b.wav"])) {
            ParseOutcome::Run(cmd) => {
                assert_eq!(cmd.outputs.len(), 1);
            }
            _ => panic!("expected run"),
        }
    }

    #[test]
    fn duration_parsing() {
        assert_eq!(parse_duration_us("90").unwrap(), 90_000_000);
        assert_eq!(parse_duration_us("1:30").unwrap(), 90_000_000);
        assert_eq!(parse_duration_us("00:01:30.5").unwrap(), 90_500_000);
        assert_eq!(parse_duration_us("-5").unwrap(), -5_000_000);
        assert!(parse_duration_us("bogus").is_err());
        assert!(parse_duration_us("-1:00").is_ok()); // negative whole duration allowed (seek)
    }

    #[test]
    fn stream_spec_split() {
        assert_eq!(split_spec("c:v"), ("c", "v".to_string()));
        assert_eq!(split_spec("b:a:0"), ("b", "a:0".to_string()));
        assert_eq!(split_spec("y"), ("y", String::new()));
    }
}
