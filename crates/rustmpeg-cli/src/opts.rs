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
    /// Per-stream filter chains with their specifier preserved
    /// (`-vf`/`-af`/`-filter[:spec]`); [`Self::filters`] keeps the flat chain
    /// used by the existing transcode pipeline.
    pub filter_specs: SpecMap,
    /// Parsed `-map` arguments (see `ffmpeg_opt::parse_map_spec`).
    pub parsed_maps: Vec<crate::ffmpeg_opt::MapSpec>,
    /// `-attach` file names.
    pub attachments: Vec<String>,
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
    /// Global fftools variables (`ffmpeg_opt::GlobalOptions`): the local
    /// equivalent of the `ffmpeg_opt.c` globals, filled from the global group.
    pub globals: crate::ffmpeg_opt::GlobalOptions,
    /// `-dec <url>` loopback decoder inputs (the local CLI has no loopback
    /// decoder runtime, so the url is only recorded).
    pub decoder_inputs: Vec<String>,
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

/// Option metadata comes from the [`crate::ffmpeg_opt::OPTIONS`] table, the
/// single source of truth for names, argument arity, groups and specifiers
/// (the old hand-maintained subset lists were removed).
fn takes_arg(name: &str) -> Option<bool> {
    crate::ffmpeg_opt::takes_arg(name)
}

/// Canonicalize alt names to canonical names (ffmpeg_opt.c `OPT_HAS_CANON`).
/// Unknown names return `""` so callers can fall back to the raw option.
///
/// The codec family is folded onto `-c` for dispatch: the table canonical of
/// `-vcodec` is `codec` (the alternate spelling), while the parser's codec
/// arm is keyed on `c` (the canonical option that owns the field).
fn canonical(name: &str) -> &'static str {
    match name {
        "c" | "codec" | "acodec" | "vcodec" | "scodec" | "dcodec" => "c",
        _ => crate::ffmpeg_opt::canonical_name(name),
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

/// `ffmpeg.c` main() logs these two verbose lines on exit; after
/// `show_help()`/`show_version()` installed `log_callback_help` they reach
/// stdout regardless of the log level, which is why `-h`/`-version` end with
/// them in the oracle output.
fn exit_text_tail() -> &'static str {
    "\nExiting with exit code 0\n"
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
    // `--` terminates option parsing (cmdutils split_commandline `dashdash`).
    let mut dashdash = false;

    // Helper closures as fns via macros not possible; inline logic below.
    while i < args.len() {
        let raw = args[i].clone();
        i += 1;
        if raw == "--" && !dashdash {
            dashdash = true;
            continue;
        }
        if dashdash || !raw.starts_with('-') || raw == "-" {
            // positional: starts an output (upstream: parse_arg_function = opt_output_file)
            let mut out = cur_output.take().unwrap_or_default();
            out.url = raw;
            out.index = cmd.outputs.len();
            if let Some(inp) = cur_input.take() {
                merge_into_output(&mut out, inp);
            }
            if let Err(msg) =
                crate::ffmpeg_opt::validate_group_options(&out.options, crate::ffmpeg_opt::GroupKind::Output, &out.url)
            {
                return ParseOutcome::Error(msg, 1);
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
        let needs = match takes_arg(&lookup_name) {
            Some(v) => v,
            // Named group separators (`-i`, `-dec`) always take an argument.
            None if crate::ffmpeg_opt::group_separator(&lookup_name).is_some() => true,
            None => {
                // `opt_default()` AVOption passthrough: upstream accepts an
                // unknown `-key value` only when the key exists in one of the
                // libav* AVOption classes. The local class stand-in is
                // `AVOPTION_PASSTHROUGH`; `-bogusoption123` stays rejected.
                if crate::ffmpeg_opt::is_avoption_passthrough(&lookup_name) && i < args.len() {
                    true
                } else {
                    return unrecognized(&opt_full);
                }
            }
        };
        let _ = negated;

        // -h family: upstream consumes the next argv unconditionally for
        // OPT_EXIT options and hands it to show_help().
        if lookup_name == "h" || lookup_name == "help" || lookup_name == "-help" || lookup_name == "?" {
            // Consumed unconditionally like the C OPT_EXIT path; the parser
            // returns right after, so the index does not need updating.
            // `show_help()` splits `type=name` at '=' and passes the type to
            // show_help_default(): without an AVOption class tree only the
            // `Unknown help option '<type>'.` path can be reproduced.
            let topic: Option<String> = args
                .get(i)
                .map(|t| t.split('=').next().unwrap_or("").to_string());
            cmd.show_help = Some(topic.unwrap_or_default());
            return ParseOutcome::ExitText(
                format!("{}{}", help_text(cmd.show_help.as_deref()), exit_text_tail()),
                0,
            );
        }
        if lookup_name == "version" {
            cmd.show_version = true;
            return ParseOutcome::ExitText(format!("{}{}", version_text(), exit_text_tail()), 0);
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
                | "hwaccels"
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
        let canon_name = canonical(&lookup_name);
        let canon = if canon_name.is_empty() {
            lookup_name.clone()
        } else {
            canon_name.to_string()
        };

        match canon.as_str() {
            "hide_banner" => {
                cmd.hide_banner = value != "0";
                cmd.globals.hide_banner = cmd.hide_banner;
            }
            "y" => {
                cmd.overwrite = true;
                cmd.never_overwrite = false;
                cmd.globals.file_overwrite = true;
                cmd.globals.no_file_overwrite = false;
            }
            "n" => {
                cmd.never_overwrite = true;
                cmd.overwrite = false;
                cmd.globals.no_file_overwrite = true;
                cmd.globals.file_overwrite = false;
            }
            "v" | "loglevel" => {
                cmd.loglevel = Some(value.clone());
                cmd.globals.loglevel = Some(value);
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
                if let Err(msg) = crate::ffmpeg_opt::validate_group_options(
                    &nf.options,
                    crate::ffmpeg_opt::GroupKind::Input,
                    &nf.url,
                ) {
                    return ParseOutcome::Error(msg, 1);
                }
                cmd.inputs.push(nf);
            }
            "dec" => {
                // Loopback decoder group separator; no decoder runtime is
                // modelled locally, so the url is only recorded.
                cmd.decoder_inputs.push(value);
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
                // -acodec/-vcodec/-scodec/-dcodec are the media-typed forms of
                // -c (ffmpeg_opt.c opt_audio_codec etc. call
                // parse_option("codec:a")). An explicit :spec is only used
                // for the plain -c form.
                let media = match lookup_name.as_str() {
                    "acodec" => Some("a"),
                    "vcodec" => Some("v"),
                    "scodec" => Some("s"),
                    "dcodec" => Some("d"),
                    _ => None,
                };
                let key = if let Some(m) = media {
                    m.to_string()
                } else if !spec.is_empty() {
                    spec.clone()
                } else {
                    "s".to_string()
                };
                let out = cur_output.get_or_insert_with(OutputFile::default);
                let opt_key = if key == "s" {
                    "c".to_string()
                } else {
                    format!("c:{}", key)
                };
                out.options.insert(opt_key, value.clone());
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
            "map" => match crate::ffmpeg_opt::parse_map_spec(&value) {
                Ok(m) => {
                    let out = cur_output.get_or_insert_with(OutputFile::default);
                    out.parsed_maps.push(m);
                    out.maps.push(value);
                }
                Err(e) => return ParseOutcome::Error(format!("{}\n", e), 1),
            },
            "filter" => {
                // -vf/-af/-filter all accumulate into the flat chain used by
                // the pipeline; the specifier-preserving map keeps the
                // upstream `filter[:spec]` key for `opt_match_per_stream*`.
                let media = match lookup_name.as_str() {
                    "vf" => "v",
                    "af" => "a",
                    _ => "",
                };
                let key = match (media.is_empty(), spec.is_empty()) {
                    (true, true) => "filter".to_string(),
                    (true, false) => format!("filter:{}", spec),
                    (false, true) => format!("filter:{}", media),
                    (false, false) => format!("filter:{}:{}", media, spec),
                };
                let out = cur_output.get_or_insert_with(OutputFile::default);
                out.filter_specs.insert(key, value.clone());
                out.filters.push(value);
            }
            "filter_complex" => {
                cmd.globals.filtergraphs.push(value.clone());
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
                if crate::ffmpeg_opt::find_ff_option(&lookup_name).is_none() {
                    // AVOption passthrough (`opt_default()`): the name is a
                    // private option of a local demuxer/decoder, so it is
                    // attached to the current file group verbatim.
                    let key = if spec.is_empty() {
                        lookup_name.clone()
                    } else {
                        format!("{}:{}", lookup_name, spec)
                    };
                    if cur_input.is_some() && cur_output.is_none() {
                        cur_input.as_mut().unwrap().options.insert(key, value);
                    } else {
                        cur_output
                            .get_or_insert_with(OutputFile::default)
                            .options
                            .insert(key, value);
                    }
                } else {
                    match crate::ffmpeg_opt::apply_option(
                        &mut cmd,
                        &mut cur_input,
                        &mut cur_output,
                        &lookup_name,
                        &spec,
                        &value,
                    ) {
                        Ok(_) => {}
                        Err(e) if e == crate::ffmpeg_opt::EXIT_REQUESTED => {
                            return ParseOutcome::ExitText(String::new(), 0);
                        }
                        Err(e) => return ParseOutcome::Error(format!("{}\n", e), 1),
                    }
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
        "hwaccels" => "hwaccels",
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
    crate::ffmpeg_opt::show_help_default(topic)
}

/// Informational option text, delegated to the `opt_common` port.
pub fn listing_text(what: &str) -> String {
    crate::opt_common::listing_for(what).unwrap_or_default()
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
                assert_eq!(cmd.outputs[0].codecs.get("a").map(|s| s.as_str()), Some("pcm_s32le"), "{:?}", cmd.outputs[0]);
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
            ParseOutcome::ExitText(t, 0) => {
                assert!(t.contains("Advanced global options:"), "{}", t)
            }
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
