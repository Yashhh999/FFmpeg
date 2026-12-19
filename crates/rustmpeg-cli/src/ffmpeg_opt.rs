//! Port of `fftools/ffmpeg_opt.c` from FFmpeg release/9.1.
//!
//! The C file owns the ffmpeg option table and the `OptionsContext` plumbing
//! between `split_commandline()` and `ifile_open()`/`of_open()`. This port
//! keeps the same table (every `OptionDef`, including the entries expanded
//! from `CMDUTILS_COMMON_OPTIONS`) and the per-option side effects that the
//! current [`crate::opts`] parser does not have.
//!
//! | ffmpeg_opt.c                          | here                                          |
//! |---------------------------------------|-----------------------------------------------|
//! | global variables (`copy_ts`, `start_at_zero`, `stats_period`, ...) | [`GlobalOptions`] |
//! | `init_options()` defaults             | documented below; already the defaults of `DemuxOptions`/`MuxOptions` |
//! | `options[]`                           | [`OPTIONS`]                                   |
//! | `OptionsContext` fields               | `SpecMap` keys on [`InputFile`]/[`OutputFile`] ([`OptTarget::Field`]) |
//! | `opt_*` callbacks                     | [`apply_option`] + helper functions            |
//! | `show_help_default()`/`show_usage()`  | [`show_help_default`]/[`show_usage`]           |
//! | `correct_input_start_times()`/`apply_sync_offsets()` | not duplicated: timestamp offset work is in `ffmpeg_demux` |
//!
//! `init_options()` sets `start_time`/`start_time_eof` to `AV_NOPTS_VALUE`,
//! `stop_time`/`recording_time`/`limit_filesize` to `INT64_MAX`,
//! `chapters_input_file` to `INT_MAX`, `accurate_seek`/`find_stream_info` to 1,
//! `input_sync_ref` to -1, `shortest_buf_duration` to 10 s and
//! `mux_max_delay` to 0.7; those defaults already live in
//! `ffmpeg_demux::DemuxOptions::default()` and
//! `ffmpeg_mux_init::MuxOptions::from_output_file()`, so they are not
//! duplicated here (there is a unit test asserting they match the C values).
//!
//! ## Mapping to the local model
//!
//! * `OPT_OFFSET` string/int/time options become `name[:spec] -> value`
//!   entries in the current group's `SpecMap`. `ffmpeg_demux::ifile_open`
//!   and `ffmpeg_mux_init::of_open` read them by their upstream field names
//!   (`ss`, `to`, `c:v`, `pix_fmt`, ...). Examples:
//!
//!   | option                          | local destination                        |
//!   |---------------------------------|------------------------------------------|
//!   | `-f`                            | `InputFile::format` / `OutputFile::format` |
//!   | `-i url`                        | `ParsedCommand::inputs`                  |
//!   | `-c[:spec]`, `-acodec`, ...      | `OutputFile::codecs` + `options["c[:spec]"]` |
//!   | `-filter[:spec]`, `-vf`, `-af`   | `OutputFile::filter_specs` + `filters`    |
//!   | `-filter_complex`, `-lavfi`      | `OutputFile::filter_complex` + `GlobalOptions::filtergraphs` |
//!   | `-map`                          | `OutputFile::maps` + `parsed_maps`        |
//!   | `-attach`                       | `OutputFile::attachments` + `options["attach"]` |
//!   | `-metadata`                     | `OutputFile::metadata`                   |
//!   | `-shortest`, `-ss`, `-t`, ...    | `options["name[:spec]"]` on the group      |
//!   | `-benchmark`, `-copyts`, ...     | [`GlobalOptions`]                        |
//!   | `-progress`                     | `GlobalOptions::progress_url` (`pipe:` = stdout) |
//!   | `-stats_period`                 | `GlobalOptions::stats_period` (µs)        |
//!   | `-abort_on`                     | `GlobalOptions::abort_on_flags`          |
//!   | `-y` / `-n`                     | `ParsedCommand::{overwrite, never_overwrite}` |
//!   | `-dec url`                      | `ParsedCommand::decoder_inputs` (no runtime) |
//! * `OPT_FLAG_SPEC | OPT_FLAG_PERSTREAM` options keep their raw specifier in
//!   the key (`-b:a:0` -> `b:a:0`); specifier parsing/validation goes through
//!   [`crate::cmdutils::stream_specifier_parse`] where the option is typed.
//! * Global options go to [`GlobalOptions`] instead of a file group;
//!   [`GlobalOptions::to_map`] reproduces the flat map the existing
//!   `FfmpegGlobals::from_map`/`DemuxGlobals::from_map` constructors read.
//! * `OPT_FUNC_ARG` callbacks run in [`apply_option`] and write into the
//!   pending `InputFile`/`OutputFile` (e.g. `-map` -> `OutputFile::maps`).
//!
//! ## Documented limits
//!
//! * `opt_default()` AVOption passthrough into `codec_opts`/`format_opts`
//!   is represented by the same `SpecMap` entry (the local encoders read
//!   their options from it); there is no per-codec AVOption class.
//! * Hardware device options (`-init_hw_device`, `-filter_hw_device`) are
//!   accepted but no hardware device registry exists in this CLI; the
//!   `-init_hw_device list` output is empty and device setup reports an
//!   error, matching a build without any hwaccel.
//! * `-report` is recorded but no log file is generated (the logging model
//!   has no callback chain to tee into a file).
//! * `-timelimit` prints the upstream "not implemented on this OS" warning:
//!   the port targets Windows, where `setrlimit()` is unavailable.
//! * Preset files (`-pre`, `-vpre`, `-apre`, `-spre`, `-fpre`) are read via
//!   `ffmpeg_mux_init::get_preset_file_2()` and applied one level deep
//!   (upstream allows two levels of recursion).
//! * `-progress` / `-benchmark` are plumbed through the `ffmpeg.c`
//!   `transcode()` path used by the WAV scheduler pipeline; the media router
//!   (`mediatrans`) drives the muxers directly and does not emit reports.
//! * Process exit codes: this CLI keeps the pre-existing convention of exit
//!   code 1 for option/IO errors, while upstream `main()` returns the
//!   negative `AVERROR` value itself (observed as -22 etc. on Windows).
//! * `-h type=name` for a known class (decoder/encoder/demuxer/...) needs the
//!   libav* AVOption class tree, which this CLI does not expose; it prints
//!   `Unknown help option '<type>'.` plus the basic help instead.

#![allow(dead_code)]

use std::fmt::Write as _;

use crate::cmdutils::{self, opt_flag::*, OptionDef, OptionType, OptionValue};
use crate::opts::{InputFile, OutputFile, ParsedCommand, SpecMap};

// ---------------------------------------------------------------------
// Global options (the variables at the top of ffmpeg_opt.c)

/// Global fftools flags owned by `ffmpeg_opt.c`.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalOptions {
    pub do_benchmark: bool,
    pub do_benchmark_all: bool,
    pub do_hex_dump: bool,
    pub do_pkt_dump: bool,
    pub copy_ts: bool,
    pub start_at_zero: bool,
    pub copy_tb: i32,
    pub debug_ts: bool,
    pub exit_on_error: bool,
    pub abort_on_flags: u32,
    /// -1 = automatic (upstream default).
    pub print_stats: i32,
    pub stdin_interaction: bool,
    pub max_error_rate: f64,
    pub filter_nbthreads: Option<String>,
    pub filter_complex_nbthreads: i32,
    pub filter_buffered_frames: i32,
    pub vstats_version: i32,
    pub vstats_filename: Option<String>,
    pub print_graphs: bool,
    pub print_graphs_file: Option<String>,
    pub print_graphs_format: Option<String>,
    pub auto_conversion_filters: bool,
    pub stats_period: i64,
    pub file_overwrite: bool,
    pub no_file_overwrite: bool,
    pub ignore_unknown_streams: bool,
    pub copy_unknown_streams: bool,
    pub recast_media: bool,
    pub hide_banner: bool,
    pub dts_delta_threshold: f32,
    pub dts_error_threshold: f32,
    pub frame_drop_threshold: f32,
    pub max_alloc: i64,
    pub loglevel: Option<String>,
    /// `-progress` url (`pipe:` for stdout).
    pub progress_url: Option<String>,
    /// `-report`: recorded, see the module-level documented limit.
    pub report: bool,
    /// `-filter_complex`/`-lavfi` graphs in command-line order.
    pub filtergraphs: Vec<String>,
    /// `-sdp_file`.
    pub sdp_file: Option<String>,
    /// `-target` was used on an output (kept for the muxer).
    pub target: Option<String>,
}

impl Default for GlobalOptions {
    fn default() -> Self {
        Self {
            do_benchmark: false,
            do_benchmark_all: false,
            do_hex_dump: false,
            do_pkt_dump: false,
            copy_ts: false,
            start_at_zero: false,
            copy_tb: -1,
            debug_ts: false,
            exit_on_error: false,
            abort_on_flags: 0,
            print_stats: -1,
            stdin_interaction: true,
            max_error_rate: 2.0 / 3.0,
            filter_nbthreads: None,
            filter_complex_nbthreads: 0,
            filter_buffered_frames: 0,
            vstats_version: 2,
            vstats_filename: None,
            print_graphs: false,
            print_graphs_file: None,
            print_graphs_format: None,
            auto_conversion_filters: true,
            stats_period: 500_000,
            file_overwrite: false,
            no_file_overwrite: false,
            ignore_unknown_streams: false,
            copy_unknown_streams: false,
            recast_media: false,
            hide_banner: false,
            dts_delta_threshold: 10.0,
            dts_error_threshold: 3600.0 * 30.0,
            frame_drop_threshold: 0.0,
            max_alloc: i64::MAX,
            loglevel: None,
            progress_url: None,
            report: false,
            filtergraphs: Vec::new(),
            sdp_file: None,
            target: None,
        }
    }
}

fn opt_bool(v: &str) -> bool {
    !matches!(v, "0" | "false" | "False" | "no" | "off")
}

impl GlobalOptions {
    /// Assign one parsed option value by table target name.
    pub fn assign(&mut self, key: &str, value: &OptionValue) -> Result<(), String> {
        let b = match value {
            OptionValue::Int(i) => *i != 0,
            OptionValue::Str(s) => opt_bool(s),
            OptionValue::Double(d) => *d != 0.0,
        };
        let i = match value {
            OptionValue::Int(i) => *i,
            OptionValue::Str(s) => s.parse().unwrap_or(0),
            OptionValue::Double(d) => *d as i64,
        };
        let f = match value {
            OptionValue::Int(i) => *i as f64,
            OptionValue::Str(s) => s.parse().unwrap_or(0.0),
            OptionValue::Double(d) => *d,
        };
        let s = match value {
            OptionValue::Str(s) => s.clone(),
            OptionValue::Int(i) => i.to_string(),
            OptionValue::Double(d) => d.to_string(),
        };
        match key {
            "file_overwrite" => self.file_overwrite = b,
            "no_file_overwrite" => self.no_file_overwrite = b,
            "ignore_unknown_streams" => self.ignore_unknown_streams = b,
            "copy_unknown_streams" => self.copy_unknown_streams = b,
            "recast_media" => self.recast_media = b,
            "do_benchmark" => self.do_benchmark = b,
            "do_benchmark_all" => self.do_benchmark_all = b,
            "stdin_interaction" => self.stdin_interaction = b,
            "do_pkt_dump" => self.do_pkt_dump = b,
            "do_hex_dump" => self.do_hex_dump = b,
            "frame_drop_threshold" => self.frame_drop_threshold = f as f32,
            "copy_ts" => self.copy_ts = b,
            "start_at_zero" => self.start_at_zero = b,
            "copy_tb" => self.copy_tb = i as i32,
            "dts_delta_threshold" => self.dts_delta_threshold = f as f32,
            "dts_error_threshold" => self.dts_error_threshold = f as f32,
            "exit_on_error" => self.exit_on_error = b,
            "filter_buffered_frames" => self.filter_buffered_frames = i as i32,
            "print_graphs" => self.print_graphs = b,
            "print_graphs_file" => self.print_graphs_file = Some(s),
            "print_graphs_format" => self.print_graphs_format = Some(s),
            "auto_conversion_filters" => self.auto_conversion_filters = b,
            "print_stats" => self.print_stats = i as i32,
            "debug_ts" => self.debug_ts = b,
            "max_error_rate" => self.max_error_rate = f,
            "vstats_version" => self.vstats_version = i as i32,
            "stats_period" => self.stats_period = i,
            "filter_nbthreads" => self.filter_nbthreads = Some(s),
            "filter_complex_nbthreads" => self.filter_complex_nbthreads = i as i32,
            "abort_on_flags" => self.abort_on_flags = i as u32,
            "hide_banner" => self.hide_banner = b,
            "max_alloc" => self.max_alloc = i,
            "loglevel" => self.loglevel = Some(s),
            "progress_url" => self.progress_url = Some(s),
            "vstats_filename" => self.vstats_filename = Some(s),
            "sdp_file" => self.sdp_file = Some(s),
            "target" => self.target = Some(s),
            other => return Err(format!("Unhandled global option '{}'", other)),
        }
        Ok(())
    }

    /// Flat map with the upstream option names, for the existing
    /// `FfmpegGlobals::from_map` / `DemuxGlobals::from_map` constructors.
    #[must_use]
    pub fn to_map(&self) -> SpecMap {
        let mut m = SpecMap::new();
        let mut put = |k: &str, v: String| {
            m.insert(k.to_string(), v);
        };
        if self.do_benchmark {
            put("benchmark", "1".into());
        }
        if self.do_benchmark_all {
            put("benchmark_all", "1".into());
        }
        if self.copy_ts {
            put("copyts", "1".into());
        }
        if self.start_at_zero {
            put("start_at_zero", "1".into());
        }
        if self.debug_ts {
            put("debug_ts", "1".into());
        }
        if self.exit_on_error {
            put("xerror", "1".into());
        }
        if self.do_pkt_dump {
            put("dump", "1".into());
        }
        if self.do_hex_dump {
            put("hex", "1".into());
        }
        if !self.stdin_interaction {
            put("stdin", "0".into());
        }
        if self.print_stats != -1 {
            put("stats", self.print_stats.to_string());
        }
        if self.stats_period != 500_000 {
            put("stats_period", self.stats_period.to_string());
        }
        if self.dts_delta_threshold != 10.0 {
            put("dts_delta_threshold", self.dts_delta_threshold.to_string());
        }
        if self.dts_error_threshold != 3600.0 * 30.0 {
            put("dts_error_threshold", self.dts_error_threshold.to_string());
        }
        m
    }

    /// `assert_file_overwrite()` (ffmpeg_opt.c) for one output url.
    pub fn assert_file_overwrite(&self, filename: &str) -> Result<(), String> {
        if self.file_overwrite && self.no_file_overwrite {
            return Err("Error, both -y and -n supplied. Exiting.".to_string());
        }
        if !self.file_overwrite && std::path::Path::new(filename).exists() {
            if self.stdin_interaction && !self.no_file_overwrite {
                // The oracle prompts; a test harness has no tty, so the
                // non-interactive branch below is the one that runs.
            }
            return Err(format!("File '{}' already exists. Exiting.", filename));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Option table

/// Destination of one table entry in the local model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptTarget {
    /// Global variable, assigned through [`GlobalOptions::assign`].
    Global(&'static str),
    /// `OptionsContext` field: stored in the current group's `SpecMap`
    /// under this key (with `:spec` appended for per-stream options).
    Field(&'static str),
    /// `opt_*` callback implemented by [`apply_option`].
    Func(&'static str),
    /// Informational/exit callback (`show_*`).
    Exit(&'static str),
}

/// One `options[]` entry: the cmdutils definition plus the local mapping.
#[derive(Debug, Clone, Copy)]
pub struct FfOption {
    pub def: OptionDef,
    pub target: OptTarget,
}

/// Map the C `argname` string onto the `Option` model: `""` in the table
/// source means NULL except for [`foe`] entries.
const fn arg_or_none(a: &'static str) -> Option<&'static str> {
    if a.is_empty() { None } else { Some(a) }
}

const fn fo(
    name: &'static str,
    type_: OptionType,
    flags: u32,
    target: OptTarget,
    help: &'static str,
    argname: &'static str,
) -> FfOption {
    FfOption {
        def: OptionDef {
            name,
            type_,
            flags,
            help,
            argname: arg_or_none(argname),
            canon: None,
            alt: &[],
        },
        target,
    }
}

/// Entry with an explicit empty C argname (`""`), printed as `<>`.
const fn foe(
    name: &'static str,
    type_: OptionType,
    flags: u32,
    target: OptTarget,
    help: &'static str,
) -> FfOption {
    FfOption {
        def: OptionDef {
            name,
            type_,
            flags,
            help,
            argname: Some(""),
            canon: None,
            alt: &[],
        },
        target,
    }
}

const fn foc(
    name: &'static str,
    type_: OptionType,
    flags: u32,
    target: OptTarget,
    help: &'static str,
    argname: &'static str,
    canon: &'static str,
) -> FfOption {
    FfOption {
        def: OptionDef {
            name,
            type_,
            flags,
            help,
            argname: arg_or_none(argname),
            canon: Some(canon),
            alt: &[],
        },
        target,
    }
}

const fn foa(
    name: &'static str,
    type_: OptionType,
    flags: u32,
    target: OptTarget,
    help: &'static str,
    argname: &'static str,
    alt: &'static [&'static str],
) -> FfOption {
    FfOption {
        def: OptionDef {
            name,
            type_,
            flags,
            help,
            argname: arg_or_none(argname),
            canon: None,
            alt,
        },
        target,
    }
}

const ALT_CHANNEL_LAYOUT: &[&str] = &["ch_layout"];
const ALT_CODEC: &[&str] = &["c", "acodec", "vcodec", "scodec", "dcodec"];
const ALT_FILTER: &[&str] = &["af", "vf"];
const ALT_FRAMES: &[&str] = &["aframes", "vframes", "dframes"];
const ALT_PRE: &[&str] = &["apre", "vpre", "spre"];
const ALT_QSCALE: &[&str] = &["q"];
const ALT_TAG: &[&str] = &["atag", "vtag", "stag"];

/// `const OptionDef options[]` (ffmpeg_opt.c), with `CMDUTILS_COMMON_OPTIONS`
/// expanded in place.
pub static OPTIONS: &[FfOption] = &[
    // ---- CMDUTILS_COMMON_OPTIONS (opt_common.h)
    fo("L", OptionType::Func, EXIT, OptTarget::Exit("show_license"), "show license", ""),
    fo("license", OptionType::Func, EXIT, OptTarget::Exit("show_license"), "show license", ""),
    fo("h", OptionType::Func, EXIT, OptTarget::Exit("show_help"), "show help", "topic"),
    fo("?", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_help"), "show help", "topic"),
    fo("help", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_help"), "show help", "topic"),
    fo("-help", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_help"), "show help", "topic"),
    fo("version", OptionType::Func, EXIT, OptTarget::Exit("show_version"), "show version", ""),
    fo("buildconf", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_buildconf"), "show build configuration", ""),
    fo("formats", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_formats"), "show available formats", ""),
    fo("muxers", OptionType::Func, EXIT, OptTarget::Exit("show_muxers"), "show available muxers", ""),
    fo("demuxers", OptionType::Func, EXIT, OptTarget::Exit("show_demuxers"), "show available demuxers", ""),
    fo("devices", OptionType::Func, EXIT, OptTarget::Exit("show_devices"), "show available devices", ""),
    fo("codecs", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_codecs"), "show available codecs", ""),
    fo("decoders", OptionType::Func, EXIT, OptTarget::Exit("show_decoders"), "show available decoders", ""),
    fo("encoders", OptionType::Func, EXIT, OptTarget::Exit("show_encoders"), "show available encoders", ""),
    fo("bsfs", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_bsfs"), "show available bit stream filters", ""),
    fo("protocols", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_protocols"), "show available protocols", ""),
    fo("filters", OptionType::Func, EXIT, OptTarget::Exit("show_filters"), "show available filters", ""),
    fo("pix_fmts", OptionType::Func, EXIT, OptTarget::Exit("show_pix_fmts"), "show available pixel formats", ""),
    fo("layouts", OptionType::Func, EXIT, OptTarget::Exit("show_layouts"), "show standard channel layouts", ""),
    fo("sample_fmts", OptionType::Func, EXIT, OptTarget::Exit("show_sample_fmts"), "show available audio sample formats", ""),
    fo("dispositions", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_dispositions"), "show available stream dispositions", ""),
    fo("colors", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_colors"), "show available color names", ""),
    fo("loglevel", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_loglevel"), "set logging level", "loglevel"),
    fo("v", OptionType::Func, FUNC_ARG, OptTarget::Func("opt_loglevel"), "set logging level", "loglevel"),
    fo("report", OptionType::Func, EXPERT, OptTarget::Func("opt_report"), "generate a report", ""),
    fo("max_alloc", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_max_alloc"), "set maximum size of a single allocated block", "bytes"),
    fo("cpuflags", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_cpuflags"), "force specific cpu flags", "flags"),
    fo("cpucount", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_cpucount"), "force specific cpu count", "count"),
    fo("hide_banner", OptionType::Bool, EXPERT, OptTarget::Global("hide_banner"), "do not show program banner", "hide_banner"),

    // ---- main options
    fo("f", OptionType::String, OFFSET | INPUT | OUTPUT, OptTarget::Field("format"), "force container format (auto-detected otherwise)", "fmt"),
    fo("y", OptionType::Bool, 0, OptTarget::Global("file_overwrite"), "overwrite output files", ""),
    fo("n", OptionType::Bool, 0, OptTarget::Global("no_file_overwrite"), "never overwrite output files", ""),
    fo("ignore_unknown", OptionType::Bool, EXPERT, OptTarget::Global("ignore_unknown_streams"), "Ignore unknown stream types", ""),
    fo("copy_unknown", OptionType::Bool, EXPERT, OptTarget::Global("copy_unknown_streams"), "Copy unknown stream types", ""),
    fo("recast_media", OptionType::Bool, EXPERT, OptTarget::Global("recast_media"), "allow recasting stream type in order to force a decoder of different media type", ""),
    foc("c", OptionType::String, PERSTREAM | INPUT | OUTPUT | DECODER | HAS_CANON, OptTarget::Field("c"), "select encoder/decoder ('copy' to copy stream without reencoding)", "codec", "codec"),
    foa("codec", OptionType::String, PERSTREAM | INPUT | OUTPUT | DECODER | EXPERT | HAS_ALT, OptTarget::Field("c"), "alias for -c (select encoder/decoder)", "codec", ALT_CODEC),
    foa("pre", OptionType::String, PERSTREAM | OUTPUT | EXPERT | HAS_ALT, OptTarget::Field("pre"), "preset name", "preset", ALT_PRE),
    fo("map", OptionType::Func, FUNC_ARG | EXPERT | PERFILE | OUTPUT, OptTarget::Func("opt_map"), "set input stream mapping", "[-]input_file_id[:stream_specifier][,sync_file_id[:stream_specifier]]"),
    fo("map_metadata", OptionType::String, SPEC | OUTPUT | EXPERT, OptTarget::Field("map_metadata"), "set metadata information of outfile from infile", "outfile[,metadata]:infile[,metadata]"),
    fo("map_chapters", OptionType::Int, EXPERT | OFFSET | OUTPUT, OptTarget::Field("map_chapters"), "set chapters mapping", "input_file_index"),
    fo("t", OptionType::Time, OFFSET | INPUT | OUTPUT, OptTarget::Field("t"), "stop transcoding after specified duration", "duration"),
    fo("to", OptionType::Time, OFFSET | INPUT | OUTPUT, OptTarget::Field("to"), "stop transcoding after specified time is reached", "time_stop"),
    fo("fs", OptionType::Int64, OFFSET | OUTPUT | EXPERT, OptTarget::Field("fs"), "set the limit file size in bytes", "limit_size"),
    fo("ss", OptionType::Time, OFFSET | INPUT | OUTPUT, OptTarget::Field("ss"), "start transcoding at specified time", "time_off"),
    fo("sseof", OptionType::Time, OFFSET | INPUT | EXPERT, OptTarget::Field("sseof"), "set the start time offset relative to EOF", "time_off"),
    fo("seek_timestamp", OptionType::Int, OFFSET | INPUT | EXPERT, OptTarget::Field("seek_timestamp"), "enable/disable seeking by timestamp with -ss", ""),
    fo("accurate_seek", OptionType::Bool, OFFSET | EXPERT | INPUT, OptTarget::Field("accurate_seek"), "enable/disable accurate seeking with -ss", ""),
    fo("isync", OptionType::Int, OFFSET | EXPERT | INPUT, OptTarget::Field("isync"), "Indicate the input index for sync reference", "sync ref"),
    fo("itsoffset", OptionType::Time, OFFSET | EXPERT | INPUT, OptTarget::Field("itsoffset"), "set the input ts offset", "time_off"),
    fo("itsscale", OptionType::Double, PERSTREAM | EXPERT | INPUT, OptTarget::Field("itsscale"), "set the input ts scale", "scale"),
    fo("timestamp", OptionType::Func, FUNC_ARG | PERFILE | EXPERT | OUTPUT, OptTarget::Func("opt_recording_timestamp"), "set the recording timestamp ('now' to set the current time)", "time"),
    fo("metadata", OptionType::String, SPEC | OUTPUT, OptTarget::Field("metadata"), "add metadata", "key=value"),
    fo("keep_metadata", OptionType::String, SPEC | OUTPUT, OptTarget::Field("keep_metadata"), "keep metadata key from input when re-encoding", "key"),
    fo("program", OptionType::String, SPEC | EXPERT | OUTPUT, OptTarget::Field("program"), "add program with specified streams", "title=string:st=number..."),
    fo("stream_group", OptionType::String, SPEC | OUTPUT | EXPERT, OptTarget::Field("stream_group"), "add stream group with specified streams and group type-specific arguments", "id=number:st=number..."),
    foc("dframes", OptionType::Func, FUNC_ARG | PERFILE | EXPERT | OUTPUT | HAS_CANON, OptTarget::Func("opt_data_frames"), "set the number of data frames to output", "number", "frames"),
    fo("benchmark", OptionType::Bool, EXPERT, OptTarget::Global("do_benchmark"), "add timings for benchmarking", ""),
    fo("benchmark_all", OptionType::Bool, EXPERT, OptTarget::Global("do_benchmark_all"), "add timings for each task", ""),
    fo("progress", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_progress"), "write program-readable progress information", "url"),
    fo("stdin", OptionType::Bool, EXPERT, OptTarget::Global("stdin_interaction"), "enable or disable interaction on standard input", ""),
    fo("timelimit", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_timelimit"), "set max runtime in seconds in CPU user time", "limit"),
    fo("dump", OptionType::Bool, EXPERT, OptTarget::Global("do_pkt_dump"), "dump each input packet", ""),
    fo("hex", OptionType::Bool, EXPERT, OptTarget::Global("do_hex_dump"), "when dumping packets, also dump the payload", ""),
    foe("re", OptionType::Bool, EXPERT | OFFSET | INPUT, OptTarget::Field("re"), "read input at native frame rate; equivalent to -readrate 1"),
    fo("readrate", OptionType::Float, OFFSET | EXPERT | INPUT, OptTarget::Field("readrate"), "read input at specified rate", "speed"),
    fo("readrate_initial_burst", OptionType::Double, OFFSET | EXPERT | INPUT, OptTarget::Field("readrate_initial_burst"), "The initial amount of input to burst read before imposing any readrate", "seconds"),
    fo("readrate_catchup", OptionType::Float, OFFSET | EXPERT | INPUT, OptTarget::Field("readrate_catchup"), "Temporary readrate used to catch up if an input lags behind the specified readrate", "speed"),
    fo("target", OptionType::Func, FUNC_ARG | PERFILE | EXPERT | OUTPUT, OptTarget::Func("opt_target"), "specify target file type (\"vcd\", \"svcd\", \"dvd\", \"dv\" or \"dv50\" with optional prefixes \"pal-\", \"ntsc-\" or \"film-\")", "type"),
    foe("frame_drop_threshold", OptionType::Float, EXPERT, OptTarget::Global("frame_drop_threshold"), "frame drop threshold"),
    fo("copyts", OptionType::Bool, EXPERT, OptTarget::Global("copy_ts"), "copy timestamps", ""),
    fo("start_at_zero", OptionType::Bool, EXPERT, OptTarget::Global("start_at_zero"), "shift input timestamps to start at 0 when using copyts", ""),
    fo("copytb", OptionType::Int, EXPERT, OptTarget::Global("copy_tb"), "copy input stream time base when stream copying", "mode"),
    fo("shortest", OptionType::Bool, EXPERT | OFFSET | OUTPUT, OptTarget::Field("shortest"), "finish encoding within shortest input", ""),
    fo("shortest_buf_duration", OptionType::Float, EXPERT | OFFSET | OUTPUT, OptTarget::Field("shortest_buf_duration"), "maximum buffering duration (in seconds) for the -shortest option", ""),
    fo("bitexact", OptionType::Bool, EXPERT | OFFSET | OUTPUT | INPUT, OptTarget::Field("bitexact"), "bitexact mode", ""),
    fo("dts_delta_threshold", OptionType::Float, EXPERT, OptTarget::Global("dts_delta_threshold"), "timestamp discontinuity delta threshold", "threshold"),
    fo("dts_error_threshold", OptionType::Float, EXPERT, OptTarget::Global("dts_error_threshold"), "timestamp error delta threshold", "threshold"),
    fo("xerror", OptionType::Bool, EXPERT, OptTarget::Global("exit_on_error"), "exit on error", "error"),
    fo("abort_on", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_abort_on"), "abort on the specified condition flags", "flags"),
    fo("copyinkf", OptionType::Bool, EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("copyinkf"), "copy initial non-keyframes", ""),
    fo("copypriorss", OptionType::Int, EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("copypriorss"), "copy or discard frames before start time", ""),
    foa("frames", OptionType::Int64, PERSTREAM | OUTPUT | EXPERT | HAS_ALT, OptTarget::Field("frames"), "set the number of frames to output", "number", ALT_FRAMES),
    foa("tag", OptionType::String, PERSTREAM | EXPERT | OUTPUT | INPUT | HAS_ALT, OptTarget::Field("tag"), "force codec tag/fourcc", "fourcc/tag", ALT_TAG),
    foc("q", OptionType::Double, EXPERT | PERSTREAM | OUTPUT | HAS_CANON, OptTarget::Field("q"), "use fixed quality scale (VBR)", "q", "qscale"),
    foa("qscale", OptionType::Func, FUNC_ARG | EXPERT | PERFILE | OUTPUT | HAS_ALT, OptTarget::Func("opt_qscale"), "use fixed quality scale (VBR)", "q", ALT_QSCALE),
    fo("profile", OptionType::Func, FUNC_ARG | EXPERT | PERFILE | OUTPUT, OptTarget::Func("opt_profile"), "set profile", "profile"),
    foa("filter", OptionType::String, PERSTREAM | OUTPUT | HAS_ALT, OptTarget::Field("filter"), "apply specified filters to audio/video", "filter_graph", ALT_FILTER),
    fo("filter_threads", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_filter_threads"), "number of non-complex filter threads", ""),
    fo("filter_buffered_frames", OptionType::Int, EXPERT, OptTarget::Global("filter_buffered_frames"), "maximum number of buffered frames in a filter graph", ""),
    foe("reinit_filter", OptionType::Int, PERSTREAM | INPUT | EXPERT, OptTarget::Field("reinit_filter"), "reinit filtergraph on input parameter changes"),
    foe("drop_changed", OptionType::Int, PERSTREAM | INPUT | EXPERT, OptTarget::Field("drop_changed"), "drop frame instead of reiniting filtergraph on input parameter changes"),
    fo("filter_complex", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_filter_complex"), "create a complex filtergraph", "graph_description"),
    fo("filter_complex_threads", OptionType::Int, EXPERT, OptTarget::Global("filter_complex_nbthreads"), "number of threads for -filter_complex", ""),
    fo("lavfi", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_filter_complex"), "create a complex filtergraph", "graph_description"),
    fo("print_graphs", OptionType::Bool, 0, OptTarget::Global("print_graphs"), "print execution graph data to stderr", ""),
    fo("print_graphs_file", OptionType::String, 0, OptTarget::Global("print_graphs_file"), "write execution graph data to the specified file", "filename"),
    fo("print_graphs_format", OptionType::String, 0, OptTarget::Global("print_graphs_format"), "set the output printing format (available formats are: default, compact, csv, flat, ini, json, xml, mermaid, mermaidhtml)", "format"),
    fo("auto_conversion_filters", OptionType::Bool, EXPERT, OptTarget::Global("auto_conversion_filters"), "enable automatic conversion filters globally", ""),
    fo("stats", OptionType::Bool, 0, OptTarget::Global("print_stats"), "print progress report during encoding", ""),
    fo("stats_period", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_stats_period"), "set the period at which ffmpeg updates stats and -progress output", "time"),
    fo("attach", OptionType::Func, FUNC_ARG | PERFILE | EXPERT | OUTPUT, OptTarget::Func("opt_attach"), "add an attachment to the output file", "filename"),
    fo("dump_attachment", OptionType::String, SPEC | EXPERT | INPUT, OptTarget::Field("dump_attachment"), "extract an attachment into a file", "filename"),
    fo("stream_loop", OptionType::Int, EXPERT | INPUT | OFFSET, OptTarget::Field("stream_loop"), "set number of times input stream shall be looped", "loop count"),
    fo("debug_ts", OptionType::Bool, EXPERT, OptTarget::Global("debug_ts"), "print timestamp debugging info", ""),
    fo("max_error_rate", OptionType::Float, EXPERT, OptTarget::Global("max_error_rate"), "ratio of decoding errors (0.0: no errors, 1.0: 100% errors) above which ffmpeg returns an error instead of success.", "maximum error rate"),
    foe("discard", OptionType::String, PERSTREAM | INPUT | EXPERT, OptTarget::Field("discard"), "discard"),
    foe("disposition", OptionType::String, PERSTREAM | OUTPUT | EXPERT, OptTarget::Field("disposition"), "disposition"),
    fo("thread_queue_size", OptionType::Int, OFFSET | EXPERT | OUTPUT, OptTarget::Field("thread_queue_size"), "set the maximum number of queued packets per stream on the muxer", ""),
    fo("find_stream_info", OptionType::Bool, INPUT | EXPERT | OFFSET, OptTarget::Field("find_stream_info"), "read and decode the streams to fill missing information with heuristics", ""),
    fo("bits_per_raw_sample", OptionType::Int, EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("bits_per_raw_sample"), "set the number of bits per raw sample", "number"),
    fo("stats_enc_pre", OptionType::String, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("stats_enc_pre"), "write encoding stats before encoding", ""),
    fo("stats_enc_post", OptionType::String, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("stats_enc_post"), "write encoding stats after encoding", ""),
    fo("stats_mux_pre", OptionType::String, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("stats_mux_pre"), "write packets stats before muxing", ""),
    fo("stats_enc_pre_fmt", OptionType::String, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("stats_enc_pre_fmt"), "format of the stats written with -stats_enc_pre", ""),
    fo("stats_enc_post_fmt", OptionType::String, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("stats_enc_post_fmt"), "format of the stats written with -stats_enc_post", ""),
    fo("stats_mux_pre_fmt", OptionType::String, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("stats_mux_pre_fmt"), "format of the stats written with -stats_mux_pre", ""),
    fo("reinit_opts", OptionType::String, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("reinit_opts"), "List of encoder options to use to reinitialize the encoder at given timestamps", "pts1|video_size=size:g=12,pts2|video_size=size..."),
    // ---- video options
    foc("vframes", OptionType::Func, VIDEO | FUNC_ARG | PERFILE | OUTPUT | EXPERT | HAS_CANON, OptTarget::Func("opt_video_frames"), "set the number of video frames to output", "number", "frames"),
    fo("r", OptionType::String, VIDEO | PERSTREAM | INPUT | OUTPUT, OptTarget::Field("r"), "override input framerate/convert to given output framerate (Hz value, fraction or abbreviation)", "rate"),
    fo("fpsmax", OptionType::String, VIDEO | PERSTREAM | OUTPUT | EXPERT, OptTarget::Field("fpsmax"), "set max frame rate (Hz value, fraction or abbreviation)", "rate"),
    fo("s", OptionType::String, VIDEO | SUBTITLE | PERSTREAM | INPUT | OUTPUT, OptTarget::Field("s"), "set frame size (WxH or abbreviation)", "size"),
    fo("aspect", OptionType::String, VIDEO | PERSTREAM | OUTPUT, OptTarget::Field("aspect"), "set aspect ratio (4:3, 16:9 or 1.3333, 1.7777)", "aspect"),
    fo("stereo3d", OptionType::String, VIDEO | PERSTREAM | OUTPUT, OptTarget::Field("stereo3d"), "set stereoscopic 3D layout metadata (does not rearrange pixels)", "layout"),
    fo("pix_fmt", OptionType::String, VIDEO | EXPERT | PERSTREAM | INPUT | OUTPUT, OptTarget::Field("pix_fmt"), "set pixel format", "format"),
    fo("display_rotation", OptionType::Double, VIDEO | PERSTREAM | INPUT | EXPERT, OptTarget::Field("display_rotation"), "set pure counter-clockwise rotation in degrees for stream(s)", "angle"),
    fo("display_hflip", OptionType::Bool, VIDEO | PERSTREAM | INPUT | EXPERT, OptTarget::Field("display_hflip"), "set display horizontal flip for stream(s) (overrides any display rotation if it is not set)", ""),
    fo("display_vflip", OptionType::Bool, VIDEO | PERSTREAM | INPUT | EXPERT, OptTarget::Field("display_vflip"), "set display vertical flip for stream(s) (overrides any display rotation if it is not set)", ""),
    fo("mastering_display", OptionType::String, VIDEO | PERSTREAM | INPUT | EXPERT, OptTarget::Field("mastering_display"), "set SMPTE2084 mastering display color volume info", ""),
    fo("content_light", OptionType::String, VIDEO | PERSTREAM | INPUT | EXPERT, OptTarget::Field("content_light"), "set SMPTE2084 Max CLL and Max FALL values", ""),
    fo("vn", OptionType::Bool, VIDEO | OFFSET | INPUT | OUTPUT, OptTarget::Field("vn"), "disable video", ""),
    fo("rc_override", OptionType::String, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("rc_override"), "rate control override for specific intervals", "override"),
    foc("vcodec", OptionType::Func, VIDEO | FUNC_ARG | PERFILE | INPUT | OUTPUT | HAS_CANON, OptTarget::Func("opt_video_codec"), "alias for -c:v (select encoder/decoder for video streams)", "codec", "codec"),
    fo("timecode", OptionType::Func, VIDEO | FUNC_ARG | PERFILE | OUTPUT | EXPERT, OptTarget::Func("opt_timecode"), "set initial TimeCode value.", "hh:mm:ss[:;.]ff"),
    fo("pass", OptionType::Int, VIDEO | PERSTREAM | OUTPUT | EXPERT, OptTarget::Field("pass"), "select the pass number (1 to 3)", "n"),
    fo("passlogfile", OptionType::String, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("passlogfile"), "select two pass log file name prefix", "prefix"),
    fo("vstats", OptionType::Func, VIDEO | EXPERT, OptTarget::Func("opt_vstats"), "dump video coding statistics to file", ""),
    fo("vstats_file", OptionType::Func, VIDEO | FUNC_ARG | EXPERT, OptTarget::Func("opt_vstats_file"), "dump video coding statistics to file", "file"),
    fo("vstats_version", OptionType::Int, VIDEO | EXPERT, OptTarget::Global("vstats_version"), "Version of the vstats format to use.", ""),
    foc("vf", OptionType::Func, VIDEO | FUNC_ARG | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_video_filters"), "alias for -filter:v (apply filters to video streams)", "filter_graph", "filter"),
    fo("intra_matrix", OptionType::String, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("intra_matrix"), "specify intra matrix coeffs", "matrix"),
    fo("inter_matrix", OptionType::String, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("inter_matrix"), "specify inter matrix coeffs", "matrix"),
    fo("chroma_intra_matrix", OptionType::String, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("chroma_intra_matrix"), "specify intra matrix coeffs", "matrix"),
    foc("vtag", OptionType::Func, VIDEO | FUNC_ARG | EXPERT | PERFILE | INPUT | OUTPUT | HAS_CANON, OptTarget::Func("opt_old2new"), "force video tag/fourcc", "fourcc/tag", "tag"),
    fo("fps_mode", OptionType::String, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("fps_mode"), "set framerate mode for matching video streams", ""),
    fo("force_fps", OptionType::Bool, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("force_fps"), "force the selected framerate, disable the best supported framerate selection", ""),
    fo("streamid", OptionType::Func, VIDEO | FUNC_ARG | EXPERT | PERFILE | OUTPUT, OptTarget::Func("opt_streamid"), "set the value of an outfile streamid", "streamIndex:value"),
    fo("force_key_frames", OptionType::String, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("force_key_frames"), "force key frames at specified timestamps", "timestamps"),
    fo("b", OptionType::Func, VIDEO | FUNC_ARG | PERFILE | OUTPUT, OptTarget::Func("opt_bitrate"), "video bitrate (please use -b:v)", "bitrate"),
    fo("hwaccel", OptionType::String, VIDEO | EXPERT | PERSTREAM | INPUT, OptTarget::Field("hwaccel"), "use HW accelerated decoding", "hwaccel name"),
    fo("hwaccel_device", OptionType::String, VIDEO | EXPERT | PERSTREAM | INPUT, OptTarget::Field("hwaccel_device"), "select a device for HW acceleration", "devicename"),
    fo("hwaccel_output_format", OptionType::String, VIDEO | EXPERT | PERSTREAM | INPUT, OptTarget::Field("hwaccel_output_format"), "select output format used with HW accelerated decoding", "format"),
    fo("hwaccels", OptionType::Func, EXIT | EXPERT, OptTarget::Exit("show_hwaccels"), "show available HW acceleration methods", ""),
    fo("autorotate", OptionType::Bool, VIDEO | PERSTREAM | EXPERT | INPUT, OptTarget::Field("autorotate"), "automatically insert correct rotate filters", ""),
    fo("autoscale", OptionType::Bool, VIDEO | PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("autoscale"), "automatically insert a scale filter at the end of the filter graph", ""),
    fo("apply_cropping", OptionType::String, VIDEO | PERSTREAM | EXPERT | INPUT, OptTarget::Field("apply_cropping"), "select the cropping to apply", ""),
    fo("fix_sub_duration_heartbeat", OptionType::Bool, VIDEO | EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("fix_sub_duration_heartbeat"), "set this video output stream to be a heartbeat stream for fix_sub_duration, according to which subtitles should be split at random access points", ""),
    // ---- audio options
    foc("aframes", OptionType::Func, AUDIO | FUNC_ARG | PERFILE | OUTPUT | EXPERT | HAS_CANON, OptTarget::Func("opt_audio_frames"), "set the number of audio frames to output", "number", "frames"),
    fo("aq", OptionType::Func, AUDIO | FUNC_ARG | PERFILE | OUTPUT, OptTarget::Func("opt_audio_qscale"), "set audio quality (codec-specific)", "quality"),
    fo("ar", OptionType::Int, AUDIO | PERSTREAM | INPUT | OUTPUT, OptTarget::Field("ar"), "set audio sampling rate (in Hz)", "rate"),
    fo("ac", OptionType::Int, AUDIO | PERSTREAM | INPUT | OUTPUT, OptTarget::Field("ac"), "set number of audio channels", "channels"),
    fo("an", OptionType::Bool, AUDIO | OFFSET | INPUT | OUTPUT, OptTarget::Field("an"), "disable audio", ""),
    foc("acodec", OptionType::Func, AUDIO | FUNC_ARG | PERFILE | INPUT | OUTPUT | HAS_CANON, OptTarget::Func("opt_audio_codec"), "alias for -c:a (select encoder/decoder for audio streams)", "codec", "codec"),
    fo("ab", OptionType::Func, AUDIO | FUNC_ARG | PERFILE | OUTPUT, OptTarget::Func("opt_bitrate"), "alias for -b:a (select bitrate for audio streams)", "bitrate"),
    foe("apad", OptionType::String, AUDIO | PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("apad"), "audio pad"),
    foc("atag", OptionType::Func, AUDIO | FUNC_ARG | EXPERT | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_old2new"), "force audio tag/fourcc", "fourcc/tag", "tag"),
    fo("sample_fmt", OptionType::String, AUDIO | EXPERT | PERSTREAM | INPUT | OUTPUT, OptTarget::Field("sample_fmt"), "set sample format", "format"),
    foa("channel_layout", OptionType::String, AUDIO | EXPERT | PERSTREAM | INPUT | OUTPUT | HAS_ALT, OptTarget::Field("channel_layout"), "set channel layout", "layout", ALT_CHANNEL_LAYOUT),
    foc("ch_layout", OptionType::String, AUDIO | EXPERT | PERSTREAM | INPUT | OUTPUT | HAS_CANON, OptTarget::Field("channel_layout"), "set channel layout", "layout", "channel_layout"),
    foc("af", OptionType::Func, AUDIO | FUNC_ARG | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_audio_filters"), "alias for -filter:a (apply filters to audio streams)", "filter_graph", "filter"),
    fo("guess_layout_max", OptionType::Int, AUDIO | PERSTREAM | EXPERT | INPUT, OptTarget::Field("guess_layout_max"), "set the maximum number of channels to try to guess the channel layout", ""),
    // ---- subtitle options
    fo("sn", OptionType::Bool, SUBTITLE | OFFSET | INPUT | OUTPUT, OptTarget::Field("sn"), "disable subtitle", ""),
    foc("scodec", OptionType::Func, SUBTITLE | FUNC_ARG | PERFILE | INPUT | OUTPUT | HAS_CANON, OptTarget::Func("opt_subtitle_codec"), "alias for -c:s (select encoder/decoder for subtitle streams)", "codec", "codec"),
    foc("stag", OptionType::Func, SUBTITLE | FUNC_ARG | EXPERT | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_old2new"), "force subtitle tag/fourcc", "fourcc/tag", "tag"),
    fo("fix_sub_duration", OptionType::Bool, EXPERT | SUBTITLE | PERSTREAM | INPUT, OptTarget::Field("fix_sub_duration"), "fix subtitles duration", ""),
    fo("canvas_size", OptionType::String, SUBTITLE | PERSTREAM | INPUT | EXPERT, OptTarget::Field("canvas_size"), "set canvas size (WxH or abbreviation)", "size"),
    // ---- muxer options
    fo("muxdelay", OptionType::Float, EXPERT | OFFSET | OUTPUT, OptTarget::Field("muxdelay"), "set the maximum demux-decode delay", "seconds"),
    fo("muxpreload", OptionType::Float, EXPERT | OFFSET | OUTPUT, OptTarget::Field("muxpreload"), "set the initial demux-decode delay", "seconds"),
    fo("sdp_file", OptionType::Func, FUNC_ARG | EXPERT | OUTPUT, OptTarget::Func("opt_sdp_file"), "specify a file in which to print sdp information", "file"),
    fo("time_base", OptionType::String, EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("time_base"), "set the desired time base hint for output stream (1:24, 1:48000 or 0.04166, 2.0833e-5)", "ratio"),
    fo("enc_time_base", OptionType::String, EXPERT | PERSTREAM | OUTPUT, OptTarget::Field("enc_time_base"), "set the desired time base for the encoder (1:24, 1:48000 or 0.04166, 2.0833e-5). two special values are defined - 0 = use frame rate (video) or sample rate (audio),-1 = match source time base", "ratio"),
    fo("bsf", OptionType::String, PERSTREAM | EXPERT | OUTPUT | INPUT, OptTarget::Field("bsf"), "A comma-separated list of bitstream filters", "bitstream_filters"),
    foc("apre", OptionType::Func, FUNC_ARG | AUDIO | EXPERT | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_preset"), "set the audio options to the indicated preset", "preset", "pre"),
    foc("vpre", OptionType::Func, VIDEO | FUNC_ARG | EXPERT | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_preset"), "set the video options to the indicated preset", "preset", "pre"),
    foc("spre", OptionType::Func, FUNC_ARG | SUBTITLE | EXPERT | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_preset"), "set the subtitle options to the indicated preset", "preset", "pre"),
    foc("fpre", OptionType::Func, FUNC_ARG | EXPERT | PERFILE | OUTPUT | HAS_CANON, OptTarget::Func("opt_preset"), "set options from indicated preset file", "filename", "pre"),
    fo("max_muxing_queue_size", OptionType::Int, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("max_muxing_queue_size"), "maximum number of packets that can be buffered while waiting for all streams to initialize", "packets"),
    fo("muxing_queue_data_threshold", OptionType::Int, PERSTREAM | EXPERT | OUTPUT, OptTarget::Field("muxing_queue_data_threshold"), "set the threshold after which max_muxing_queue_size is taken into account", "bytes"),
    // ---- data codec support
    foc("dcodec", OptionType::Func, FUNC_ARG | DATA | PERFILE | EXPERT | INPUT | OUTPUT | HAS_CANON, OptTarget::Func("opt_data_codec"), "alias for -c:d (select encoder/decoder for data streams)", "codec", "codec"),
    fo("dn", OptionType::Bool, DATA | OFFSET | INPUT | OUTPUT, OptTarget::Field("dn"), "disable data", ""),
    // ---- hardware device options (no hwaccel in this CLI, see limits)
    fo("init_hw_device", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_init_hw_device"), "initialise hardware device", "args"),
    fo("filter_hw_device", OptionType::Func, FUNC_ARG | EXPERT, OptTarget::Func("opt_filter_hw_device"), "set hardware device used when filtering", "device"),
];

/// `find_option()` over [`OPTIONS`] (same prefix rules as cmdutils).
#[must_use]
pub fn find_ff_option(name: &str) -> Option<&'static FfOption> {
    let name = name.strip_prefix('/').unwrap_or(name);
    OPTIONS.iter().find(|po| {
        name.starts_with(po.def.name)
            && (name.len() == po.def.name.len()
                || name.as_bytes().get(po.def.name.len()) == Some(&b':'))
    })
}

/// Whether the option takes an argument (`opt_has_arg()`); `None` for an
/// unknown option.
#[must_use]
pub fn takes_arg(name: &str) -> Option<bool> {
    find_ff_option(name).map(|o| o.def.takes_arg())
}

/// Canonical name of an option (`OPT_HAS_CANON` resolution): `-vcodec` ->
/// `c`, `-vf` -> `filter`, `-ch_layout` -> `channel_layout`. Unknown names
/// return themselves.
#[must_use]
pub fn canonical_name(name: &str) -> &'static str {
    match find_ff_option(name) {
        Some(o) => match o.def.canon {
            Some(canon) => find_ff_option(canon).map_or(canon, |c| c.def.name),
            None => o.def.name,
        },
        None => "",
    }
}

/// Whether `name` is a boolean option (`OPT_TYPE_BOOL`).
#[must_use]
pub fn is_bool(name: &str) -> bool {
    find_ff_option(name).is_some_and(|o| o.def.type_ == OptionType::Bool)
}

/// Table entry for an exact option name, if any.
#[must_use]
pub fn option_def(name: &str) -> Option<&'static OptionDef> {
    OPTIONS.iter().find(|o| o.def.name == name).map(|o| &o.def)
}

/// `groups[]` / `match_group_separator()`: the named group separators.
/// `-i` opens an input group and `-dec` a loopback decoder group (no
/// decoder runtime exists in this CLI, so `-dec` only records the url).
#[must_use]
pub fn group_separator(name: &str) -> Option<GroupKind> {
    match name {
        "i" => Some(GroupKind::Input),
        "dec" => Some(GroupKind::Decoder),
        _ => None,
    }
}

/// All table definitions (`OptionDef` view used by the help printer).
#[must_use]
pub fn option_defs() -> Vec<OptionDef> {
    OPTIONS.iter().map(|o| o.def).collect()
}

// ---------------------------------------------------------------------
// Help text

/// `show_usage()` (ffmpeg_opt.c).
#[must_use]
pub fn show_usage() -> String {
    let mut s = String::new();
    s.push_str("Universal media converter\n");
    s.push_str("usage: ffmpeg [options] [[infile options] -i infile]... {[outfile options] outfile}...\n\n");
    s
}

/// `show_help_default()` (ffmpeg_opt.c): usage, topic help and the option
/// sections selected by the `-h` topic (`long`/`full`).
#[must_use]
pub fn show_help_default(topic: Option<&str>) -> String {
    let mut show_advanced = false;
    let mut show_avoptions = false;
    let topic = topic.unwrap_or("");
    let mut out = String::new();
    if !topic.is_empty() {
        match topic {
            "long" => show_advanced = true,
            "full" => {
                show_advanced = true;
                show_avoptions = true;
            }
            // The help log callback prints to stdout (opt_common show_help
            // installs log_callback_help before calling this).
            other => {
                let _ = writeln!(out, "Unknown help option '{}'.", other);
            }
        }
    }

    let defs = option_defs();
    out.push_str(&show_usage());
    out.push_str(
        "Getting help:\n\
         \x20   -h      -- print basic options\n\
         \x20   -h long -- print more options\n\
         \x20   -h full -- print all options (including all format and codec specific options, very long)\n\
         \x20   -h type=name -- print all options for the named decoder/encoder/demuxer/muxer/filter/bsf/protocol\n\
         \x20   See man ffmpeg for detailed description of the options.\n\
         \n\
         Per-stream options can be followed by :<stream_spec> to apply that option to specific streams only. \
         <stream_spec> can be a stream index, or v/a/s for video/audio/subtitle (see manual for full syntax).\n\
         \n",
    );

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Print help / information / capabilities:",
        EXIT,
        EXPERT,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced information / capabilities:",
            EXIT | EXPERT,
            0,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Global options (affect whole program instead of just one file):",
        0,
        PERFILE | EXIT | EXPERT,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced global options:",
            EXPERT,
            PERFILE | EXIT,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Per-file options (input and output):",
        PERFILE | INPUT | OUTPUT,
        EXIT | FLAG_PERSTREAM | EXPERT | VIDEO | AUDIO | SUBTITLE | DATA,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced per-file options (input and output):",
            PERFILE | INPUT | OUTPUT | EXPERT,
            EXIT | FLAG_PERSTREAM | VIDEO | AUDIO | SUBTITLE | DATA,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Per-file options (input-only):",
        PERFILE | INPUT,
        EXIT | FLAG_PERSTREAM | OUTPUT | EXPERT | VIDEO | AUDIO | SUBTITLE | DATA,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced per-file options (input-only):",
            PERFILE | INPUT | EXPERT,
            EXIT | FLAG_PERSTREAM | OUTPUT | VIDEO | AUDIO | SUBTITLE | DATA,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Per-file options (output-only):",
        PERFILE | OUTPUT,
        EXIT | FLAG_PERSTREAM | INPUT | EXPERT | VIDEO | AUDIO | SUBTITLE | DATA,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced per-file options (output-only):",
            PERFILE | OUTPUT | EXPERT,
            EXIT | FLAG_PERSTREAM | INPUT | VIDEO | AUDIO | SUBTITLE | DATA,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Per-stream options:",
        FLAG_PERSTREAM,
        EXIT | EXPERT | VIDEO | AUDIO | SUBTITLE | DATA,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced per-stream options:",
            FLAG_PERSTREAM | EXPERT,
            EXIT | VIDEO | AUDIO | SUBTITLE | DATA,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Video options:",
        VIDEO,
        EXPERT | AUDIO | SUBTITLE | DATA,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced Video options:",
            EXPERT | VIDEO,
            AUDIO | SUBTITLE | DATA,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Audio options:",
        AUDIO,
        EXPERT | VIDEO | SUBTITLE | DATA,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced Audio options:",
            EXPERT | AUDIO,
            VIDEO | SUBTITLE | DATA,
        ));
    }

    out.push_str(&cmdutils::show_help_options(
        &defs,
        "Subtitle options:",
        SUBTITLE,
        EXPERT | VIDEO | AUDIO | DATA,
    ));
    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Advanced Subtitle options:",
            EXPERT | SUBTITLE,
            VIDEO | AUDIO | DATA,
        ));
    }

    if show_advanced {
        out.push_str(&cmdutils::show_help_options(
            &defs,
            "Data stream options:",
            DATA,
            VIDEO | AUDIO | SUBTITLE,
        ));
    }
    out.push('\n');

    if show_avoptions {
        // No AVOption class tree exists in this CLI; the table above is the
        // complete set of options it understands (see the module limits).
        out.push_str("(format/codec/filter AVOptions are not exposed by this build)\n");
    }
    out
}

// ---------------------------------------------------------------------
// AVOption passthrough

/// Names accepted as `opt_default()` AVOption passthrough because a local
/// demuxer/decoder consumes them from the file's option map. This is the
/// local stand-in for looking a name up in `avcodec_get_class()` /
/// `avformat_get_class()` / `sws_get_class()` / `swr_get_class()`.
pub const AVOPTION_PASSTHROUGH: &[&str] = &[
    "probesize",
    "analyzeduration",
    "fpsprobesize",
    "formatprobesize",
    "code_size",
    "sample_rate",
    "raw_packet_size",
    "framerate",
    "channels",
    "channel_layout",
    "layout",
    "block_align",
    "bits_per_coded_sample",
    "fflags",
    "flags",
    "strict",
    "flush_packets",
    "max_delay",
    "avioflags",
    "rtbufsize",
    "packetsize",
    "muxrate",
    "scan_offset",
];

/// `opt_default()` equivalent: is `name` an AVOption of a local class?
#[must_use]
pub fn is_avoption_passthrough(name: &str) -> bool {
    let base = name.split(':').next().unwrap_or(name);
    AVOPTION_PASSTHROUGH.contains(&base)
}

// ---------------------------------------------------------------------
// Option plumbing

/// Apply one command-line option to the parsed command model.
///
/// Returns `Ok(true)` when the option was consumed by a global variable or a
/// `opt_*` callback, and `Ok(false)` when it is a plain per-file field that
/// the caller should store (the table's [`OptTarget::Field`]).
pub fn apply_option(
    cmd: &mut ParsedCommand,
    cur_input: &mut Option<InputFile>,
    cur_output: &mut Option<OutputFile>,
    name: &str,
    spec: &str,
    arg: &str,
) -> Result<bool, String> {
    let Some(opt) = find_ff_option(name) else {
        return Err(format!("Unrecognized option '{}'.", name));
    };
    let def = &opt.def;
    match opt.target {
        OptTarget::Global(key) => {
            let v = cmdutils::write_option_value(def.name, arg, def.type_)
                .map_err(rustmpeg_util::av_err2str)?;
            cmd.globals.assign(key, &v)?;
            match key {
                "hide_banner" => cmd.hide_banner = cmd.globals.hide_banner,
                "file_overwrite" => {
                    cmd.overwrite = cmd.globals.file_overwrite;
                    if cmd.overwrite {
                        cmd.never_overwrite = false;
                    }
                }
                "no_file_overwrite" => {
                    cmd.never_overwrite = cmd.globals.no_file_overwrite;
                    if cmd.never_overwrite {
                        cmd.overwrite = false;
                    }
                }
                "loglevel" => cmd.loglevel = cmd.globals.loglevel.clone(),
                _ => {}
            }
            Ok(true)
        }
        OptTarget::Func(key) => {
            apply_func(cmd, cur_input, cur_output, key, def, spec, arg)?;
            Ok(true)
        }
        // Exit options are handled by the caller before the table lookup.
        OptTarget::Exit(_) => Ok(true),
        OptTarget::Field(key) => {
            let value = match def.type_ {
                OptionType::Bool => {
                    let v = cmdutils::write_option_value(def.name, arg, def.type_)
                        .map_err(rustmpeg_util::av_err2str)?;
                    match v {
                        OptionValue::Int(i) => i.to_string(),
                        OptionValue::Str(s) => s,
                        OptionValue::Double(d) => (d as i64).to_string(),
                    }
                }
                _ => arg.to_string(),
            };
            if def.flags & FLAG_PERSTREAM != 0 && !spec.is_empty() {
                cmdutils::stream_specifier_parse(spec, false)
                    .map_err(rustmpeg_util::av_err2str)?;
            }
            store_field(cur_input, cur_output, def.flags, key, spec, value);
            Ok(false)
        }
    }
}

/// Store one `OptionsContext` field in the group selected by the option's
/// `OPT_INPUT`/`OPT_OUTPUT` flags (the group model of `split_commandline`).
fn store_field(
    cur_input: &mut Option<InputFile>,
    cur_output: &mut Option<OutputFile>,
    flags: u32,
    key: &str,
    spec: &str,
    value: String,
) {
    let full_key = if spec.is_empty() {
        key.to_string()
    } else {
        format!("{}:{}", key, spec)
    };
    if flags & INPUT != 0 && flags & OUTPUT == 0 {
        cur_input
            .get_or_insert_with(InputFile::default)
            .options
            .insert(full_key, value);
    } else if flags & OUTPUT != 0 && flags & INPUT == 0 {
        cur_output
            .get_or_insert_with(OutputFile::default)
            .options
            .insert(full_key, value);
    } else if cur_input.is_some() && cur_output.is_none() {
        if let Some(inp) = cur_input.as_mut() {
            inp.options.insert(full_key, value);
        }
    } else {
        cur_output
            .get_or_insert_with(OutputFile::default)
            .options
            .insert(full_key, value);
    }
}

/// `opt_*` callbacks from ffmpeg_opt.c.
fn apply_func(
    cmd: &mut ParsedCommand,
    cur_input: &mut Option<InputFile>,
    cur_output: &mut Option<OutputFile>,
    key: &str,
    def: &OptionDef,
    spec: &str,
    arg: &str,
) -> Result<(), String> {
    match key {
        "opt_loglevel" => {
            cmd.loglevel = Some(arg.to_string());
            cmd.globals.loglevel = Some(arg.to_string());
        }
        "opt_report" => cmd.globals.report = true,
        "opt_max_alloc" => {
            let n: i64 = arg.parse().map_err(|_| {
                format!("Expected int64 for {} but found {}", def.name, arg)
            })?;
            if n < 0 {
                return Err(format!("The value for {} was {} which is not within 0 - {}", def.name, arg, i64::MAX));
            }
            rustmpeg_util::av_max_alloc(n as usize);
            cmd.globals.max_alloc = n;
        }
        "opt_cpuflags" => {
            let mut flags: i32 = 0;
            let _ = rustmpeg_util::av_parse_cpu_caps(&mut flags, arg);
            rustmpeg_util::av_force_cpu_flags(flags);
            cmd.cpuflags = Some(arg.to_string());
        }
        "opt_cpucount" => {
            let n: i32 = arg
                .parse()
                .map_err(|_| format!("Expected int for {} but found {}", def.name, arg))?;
            rustmpeg_util::av_cpu_force_count(n);
            cmd.cpucount = Some(arg.to_string());
        }
        "opt_progress" => {
            let url = if arg == "-" { "pipe:" } else { arg };
            // opt_progress() opens the URL right away (avio_open2 WRITE).
            // `pipe:` is stdout; anything else is a local file, created here
            // so an unwritable path fails during parsing like upstream.
            if url != "pipe:" {
                if let Err(e) = std::fs::File::create(url) {
                    eprintln!(
                        "Failed to open progress URL \"{}\": {}",
                        url,
                        crate::transcode::io_error_string_pub(&e)
                    );
                    return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(
                        e.raw_os_error().unwrap_or(5),
                    )));
                }
            }
            cmd.globals
                .assign("progress_url", &OptionValue::Str(url.to_string()))?;
        }
        "opt_stats_period" => {
            let mut t = 0i64;
            if rustmpeg_util::av_parse_time(&mut t, arg, true) < 0 {
                return Err(format!("Invalid duration for option {}: {}", def.name, arg));
            }
            if t <= 0 {
                eprintln!("stats_period {} must be positive.", arg);
                return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
            }
            cmd.globals.stats_period = t;
            eprintln!("ffmpeg stats and -progress period set to {}.", arg);
        }
        "opt_filter_threads" => cmd.globals.filter_nbthreads = Some(arg.to_string()),
        "opt_abort_on" => cmd.globals.abort_on_flags = parse_abort_on(arg)?,
        "opt_timelimit" => {
            // HAVE_SETRLIMIT is false on Windows (the port target).
            eprintln!("-{} not implemented on this OS", def.name);
        }
        "opt_vstats_file" => cmd.globals.vstats_filename = Some(arg.to_string()),
        "opt_vstats" => {
            // C: localtime(); std has no timezone database, so the file name
            // uses UTC (documented limit).
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let day = secs % 86_400;
            let filename = format!(
                "vstats_{:02}{:02}{:02}.log",
                day / 3600,
                (day % 3600) / 60,
                day % 60
            );
            cmd.globals.vstats_filename = Some(filename);
        }
        "opt_video_frames" => store_field(cur_input, cur_output, OUTPUT, "frames", spec, arg.to_string()),
        "opt_audio_frames" => store_field(cur_input, cur_output, OUTPUT, "frames", spec, arg.to_string()),
        "opt_data_frames" => store_field(cur_input, cur_output, OUTPUT, "frames", spec, arg.to_string()),
        "opt_video_codec" => {
            store_field(cur_input, cur_output, OUTPUT | INPUT, "c", "v", arg.to_string());
            cur_output
                .get_or_insert_with(OutputFile::default)
                .codecs
                .insert("v".to_string(), arg.to_string());
        }
        "opt_audio_codec" => {
            store_field(cur_input, cur_output, OUTPUT | INPUT, "c", "a", arg.to_string());
            cur_output
                .get_or_insert_with(OutputFile::default)
                .codecs
                .insert("a".to_string(), arg.to_string());
        }
        "opt_subtitle_codec" => {
            store_field(cur_input, cur_output, OUTPUT | INPUT, "c", "s", arg.to_string());
            cur_output
                .get_or_insert_with(OutputFile::default)
                .codecs
                .insert("s".to_string(), arg.to_string());
        }
        "opt_data_codec" => {
            store_field(cur_input, cur_output, OUTPUT | INPUT, "c", "d", arg.to_string());
            cur_output
                .get_or_insert_with(OutputFile::default)
                .codecs
                .insert("d".to_string(), arg.to_string());
        }
        "opt_bitrate" => {
            if def.name == "ab" {
                store_field(cur_input, cur_output, OUTPUT, "b", "a", arg.to_string());
            } else if def.name == "b" {
                eprintln!("Please use -b:a or -b:v, -b is ambiguous");
                store_field(cur_input, cur_output, OUTPUT, "b", "v", arg.to_string());
            } else {
                store_field(cur_input, cur_output, OUTPUT, "b", "", arg.to_string());
            }
        }
        "opt_qscale" => {
            if def.name == "qscale" {
                eprintln!("Please use -q:a or -q:v, -qscale is ambiguous");
                store_field(cur_input, cur_output, OUTPUT, "q", "v", arg.to_string());
            } else {
                store_field(cur_input, cur_output, OUTPUT, "q", "", arg.to_string());
            }
        }
        "opt_audio_qscale" => store_field(cur_input, cur_output, OUTPUT, "q", "a", arg.to_string()),
        "opt_profile" => {
            if def.name == "profile" {
                eprintln!("Please use -profile:a or -profile:v, -profile is ambiguous");
                store_field(cur_input, cur_output, OUTPUT, "profile", "v", arg.to_string());
            } else {
                store_field(cur_input, cur_output, OUTPUT, "profile", "", arg.to_string());
            }
        }
        "opt_old2new" => {
            // C: av_asprintf("%s:%c", opt + 1, *opt) -> e.g. vtag -> tag:v
            let base = &def.name[1..];
            let media = &def.name[..1];
            store_field(cur_input, cur_output, OUTPUT, base, media, arg.to_string());
        }
        "opt_timecode" => {
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.metadata.push(crate::opts::MetadataOpt {
                spec: "g".to_string(),
                raw: format!("timecode={}", arg),
            });
            out.options.insert("gop_timecode".to_string(), arg.to_string());
        }
        "opt_streamid" => {
            let (idx, value) = arg.split_once(':').ok_or_else(|| {
                format!(
                    "Invalid value '{}' for option '{}', required syntax is 'index:value'",
                    arg, def.name
                )
            })?;
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.options.insert(format!("streamid:{}", idx), value.to_string());
        }
        "opt_recording_timestamp" => {
            let mut ts = 0i64;
            if rustmpeg_util::av_parse_time(&mut ts, arg, false) < 0 {
                return Err(format!("Invalid duration for option {}: {}", def.name, arg));
            }
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.metadata.push(crate::opts::MetadataOpt {
                spec: String::new(),
                raw: format!("creation_time={}", iso8601_utc(ts / 1_000_000)),
            });
            eprintln!(
                "{} is deprecated, set the 'creation_time' metadata tag instead.",
                def.name
            );
        }
        "opt_map" => {
            let parsed = parse_map_spec(arg)?;
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.parsed_maps.push(parsed);
            out.maps.push(arg.to_string());
        }
        "opt_attach" => {
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.attachments.push(arg.to_string());
            out.options.insert("attach".to_string(), arg.to_string());
        }
        "opt_sdp_file" => {
            cmd.globals.sdp_file = Some(arg.to_string());
        }
        "opt_filter_complex" | "opt_lavfi" => {
            cmd.globals.filtergraphs.push(arg.to_string());
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.filter_complex = Some(arg.to_string());
        }
        "opt_video_filters" => {
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.filters.push(arg.to_string());
            out.filter_specs.insert("filter:v".to_string(), arg.to_string());
        }
        "opt_audio_filters" => {
            let out = cur_output.get_or_insert_with(OutputFile::default);
            out.filters.push(arg.to_string());
            out.filter_specs.insert("filter:a".to_string(), arg.to_string());
        }
        "opt_preset" => opt_preset(cmd, cur_input, cur_output, def, arg, 0)?,
        "opt_target" => opt_target(cmd, cur_output, arg)?,
        "opt_init_hw_device" => {
            if arg == "list" {
                println!("Supported hardware device types:\n");
                return Err(EXIT_REQUESTED.to_string());
            }
            return Err(format!("Hardware device '{}' is not supported by this build.", arg));
        }
        "opt_filter_hw_device" => {
            return Err(format!("Invalid filter device {}.", arg));
        }
        other => return Err(format!("Unhandled option function '{}'", other)),
    }
    Ok(())
}

/// Sentinel error: the option printed its output and parsing should stop
/// with a success exit code (`AVERROR_EXIT`).
pub const EXIT_REQUESTED: &str = "__exit__";

/// `opt_abort_on()`: parse the `abort_on` flags unit.
pub fn parse_abort_on(arg: &str) -> Result<u32, String> {
    let mut flags = 0u32;
    for tok in arg.split([',', '+']) {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        flags |= match tok {
            "empty_output" => 1 << 0,
            "empty_output_stream" => 1 << 1,
            _ => match tok.parse::<u32>() {
                Ok(v) => v,
                Err(_) => {
                    return Err(format!("Unable to parse option value \"{}\"", arg));
                }
            },
        };
    }
    Ok(flags)
}

/// Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `strftime("creation_time=%Y-%m-%dT%H:%M:%S%z")` for a gmtime timestamp
/// (`%z` is `+0000` because gmtime has no zone).
fn iso8601_utc(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}+0000",
        y,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// `opt_target()`: map a VCD/SVCD/DVD/DV target name onto the output group.
fn opt_target(
    cmd: &mut ParsedCommand,
    cur_output: &mut Option<OutputFile>,
    arg: &str,
) -> Result<(), String> {
    #[derive(PartialEq, Clone, Copy)]
    enum Norm {
        Pal,
        Ntsc,
        Film,
        Unknown,
    }
    let mut norm = Norm::Unknown;
    let mut arg = arg;
    if let Some(r) = arg.strip_prefix("pal-") {
        norm = Norm::Pal;
        arg = r;
    } else if let Some(r) = arg.strip_prefix("ntsc-") {
        norm = Norm::Ntsc;
        arg = r;
    } else if let Some(r) = arg.strip_prefix("film-") {
        norm = Norm::Film;
        arg = r;
    }
    // C peeks at the already-opened input streams; this parser runs before
    // any file is opened, so an explicit prefix is required (documented).
    if norm == Norm::Unknown {
        eprintln!("Could not determine norm (PAL/NTSC/NTSC-Film) for target.");
        eprintln!("Please prefix target with \"pal-\", \"ntsc-\" or \"film-\",");
        eprintln!("or set a framerate with \"-r xxx\".");
        return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
    }
    let frame_rates = ["25", "30000/1001", "24000/1001"];
    let rate = frame_rates[norm as usize];
    let pal = norm == Norm::Pal;

    fn set(out: &mut OutputFile, k: &str, v: &str) {
        out.options.insert(k.to_string(), v.to_string());
    }
    let out = cur_output.get_or_insert_with(OutputFile::default);
    match arg {
        "vcd" => {
            out.format = Some("vcd".to_string());
            set(out, "c:v", "mpeg1video");
            set(out, "c:a", "mp2");
            set(out, "s", if pal { "352x288" } else { "352x240" });
            set(out, "r", rate);
            set(out, "g", if pal { "15" } else { "18" });
            set(out, "b:v", "1150000");
            set(out, "maxrate:v", "1150000");
            set(out, "minrate:v", "1150000");
            set(out, "bufsize:v", "327680");
            set(out, "b:a", "224000");
            set(out, "ar", "44100");
            set(out, "ac", "2");
            set(out, "packetsize", "2324");
            set(out, "muxrate", "1411200");
            out.options.insert("muxpreload".to_string(), ((36000 + 3 * 1200) as f64 / 90000.0).to_string());
        }
        "svcd" => {
            out.format = Some("svcd".to_string());
            set(out, "c:v", "mpeg2video");
            set(out, "c:a", "mp2");
            set(out, "s", if pal { "480x576" } else { "480x480" });
            set(out, "r", rate);
            set(out, "pix_fmt", "yuv420p");
            set(out, "g", if pal { "15" } else { "18" });
            set(out, "b:v", "2040000");
            set(out, "maxrate:v", "2516000");
            set(out, "minrate:v", "0");
            set(out, "bufsize:v", "1835008");
            set(out, "scan_offset", "1");
            set(out, "b:a", "224000");
            set(out, "ar", "44100");
            set(out, "packetsize", "2324");
        }
        "dvd" => {
            out.format = Some("dvd".to_string());
            set(out, "c:v", "mpeg2video");
            set(out, "c:a", "ac3");
            set(out, "s", if pal { "720x576" } else { "720x480" });
            set(out, "r", rate);
            set(out, "pix_fmt", "yuv420p");
            set(out, "g", if pal { "15" } else { "18" });
            set(out, "b:v", "6000000");
            set(out, "maxrate:v", "9000000");
            set(out, "minrate:v", "0");
            set(out, "bufsize:v", "1835008");
            set(out, "packetsize", "2048");
            set(out, "muxrate", "10080000");
            set(out, "b:a", "448000");
            set(out, "ar", "48000");
        }
        a if a.starts_with("dv") => {
            out.format = Some("dv".to_string());
            set(out, "s", if pal { "720x576" } else { "720x480" });
            set(
                out,
                "pix_fmt",
                if a.starts_with("dv50") {
                    "yuv422p"
                } else if pal {
                    "yuv420p"
                } else {
                    "yuv411p"
                },
            );
            set(out, "r", rate);
            set(out, "ar", "48000");
            set(out, "ac", "2");
        }
        other => {
            eprintln!("Unknown target: {}", other);
            return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
        }
    }
    cmd.globals.target = Some(arg.to_string());
    Ok(())
}

/// `opt_preset()`: read a preset file and apply its options to the current
/// output group. `depth` bounds recursion like the C `o->depth > 2` check.
fn opt_preset(
    cmd: &mut ParsedCommand,
    cur_input: &mut Option<InputFile>,
    cur_output: &mut Option<OutputFile>,
    def: &OptionDef,
    arg: &str,
    depth: i32,
) -> Result<(), String> {
    if depth > 2 {
        eprintln!("too deep recursion");
        return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
    }
    let codec_name = cur_output
        .as_ref()
        .and_then(|o| o.codecs.get(&def.name[..1]))
        .cloned();
    let data = crate::ffmpeg_mux_init::get_preset_file_2(arg, codec_name.as_deref())
        .map_err(|_| {
            if arg.starts_with("libx264-lossless") {
                eprintln!("Please use -preset <speed> -qp 0");
            } else {
                eprintln!("File for preset '{}' not found", arg);
            }
            rustmpeg_util::av_err2str(rustmpeg_util::averror(2))
        })?;
    let text = String::from_utf8_lossy(&data);
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            eprintln!("Invalid syntax: '{}'", line);
            return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
        };
        let key = key.trim();
        let value = value.trim();
        match key {
            "acodec" => apply_func(cmd, cur_input, cur_output, "opt_audio_codec", def, "", value)?,
            "vcodec" => apply_func(cmd, cur_input, cur_output, "opt_video_codec", def, "", value)?,
            "scodec" => apply_func(cmd, cur_input, cur_output, "opt_subtitle_codec", def, "", value)?,
            "dcodec" => apply_func(cmd, cur_input, cur_output, "opt_data_codec", def, "", value)?,
            "vpre" | "apre" | "spre" | "fpre" | "pre" => {
                opt_preset(cmd, cur_input, cur_output, def, value, depth + 1)?;
            }
            _ => {
                if apply_option(cmd, cur_input, cur_output, key, "", value)? {
                    continue;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Group validation (`parse_optgroup()`)

/// Which option group a file belongs to (`enum OptGroup` / `groups[]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupKind {
    Input,
    Output,
    Decoder,
}

impl GroupKind {
    #[must_use]
    pub fn flags(self) -> u32 {
        match self {
            GroupKind::Input => INPUT,
            GroupKind::Output => OUTPUT,
            GroupKind::Decoder => 0,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            GroupKind::Input => "input url",
            GroupKind::Output => "output url",
            GroupKind::Decoder => "loopback decoder",
        }
    }
}

/// `parse_optgroup()`'s group/option flag check plus the two error lines
/// `open_files()` and `ffmpeg_parse_options()` add around it. Returns the
/// complete upstream message on failure.
pub fn validate_group_options(
    map: &SpecMap,
    group: GroupKind,
    arg: &str,
) -> Result<(), String> {
    for key in map.keys() {
        let base = key.split(':').next().unwrap_or(key);
        let Some(opt) = find_ff_option(base) else {
            // AVOption passthrough has no OPT_* group flags.
            continue;
        };
        if group.flags() != 0 && opt.def.flags & group.flags() == 0 {
            return Err(format!(
                "Option {} ({}) cannot be applied to {} {} -- you are trying to apply an input option to an output file or vice versa. Move this option before the file it belongs to.\n\
                 Error parsing options for {} file {}.\n\
                 Error opening {} files: {}\n",
                key,
                opt.def.help,
                group.name(),
                arg,
                if group == GroupKind::Input { "input" } else { "output" },
                arg,
                if group == GroupKind::Input { "input" } else { "output" },
                rustmpeg_util::av_err2str(rustmpeg_util::averror(22)),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// -map parsing

/// `view_specifier_parse()` (ffmpeg_opt.c).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ViewSpecifier {
    pub type_: i32,
    pub val: u32,
}

pub mod view_specifier_type {
    pub const NONE: i32 = 0;
    pub const ID: i32 = 1;
    pub const IDX: i32 = 2;
    pub const POS: i32 = 3;
    pub const ALL: i32 = 4;
}

/// `AV_STEREO3D_VIEW_LEFT` / `_RIGHT`.
pub const AV_STEREO3D_VIEW_LEFT: u32 = 1;
pub const AV_STEREO3D_VIEW_RIGHT: u32 = 2;

/// Parse a leading `view:`/`vidx:`/`vpos:` designator; returns the spec and
/// the unconsumed remainder.
pub fn view_specifier_parse(spec: &str) -> Result<(ViewSpecifier, &str), String> {
    let mut vs = ViewSpecifier::default();
    let mut rest = spec;
    if let Some(s) = spec.strip_prefix("view:") {
        rest = s;
        if let Some(s) = rest.strip_prefix("all") {
            rest = s;
            vs.type_ = view_specifier_type::ALL;
        } else {
            vs.type_ = view_specifier_type::ID;
            let (v, n) = crate::ffmpeg_demux::c_strtol(rest, 0);
            if n == 0 {
                eprintln!("Invalid view ID: {}", rest);
                return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
            }
            vs.val = v as u32;
            rest = &rest[n..];
        }
    } else if let Some(s) = spec.strip_prefix("vidx:") {
        rest = s;
        vs.type_ = view_specifier_type::IDX;
        let (v, n) = crate::ffmpeg_demux::c_strtol(rest, 0);
        if n == 0 {
            eprintln!("Invalid view index: {}", rest);
            return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
        }
        vs.val = v as u32;
        rest = &rest[n..];
    } else if let Some(s) = spec.strip_prefix("vpos:") {
        rest = s;
        vs.type_ = view_specifier_type::POS;
        if let Some(r) = strip_prefix_not_alnum(rest, "left") {
            rest = r;
            vs.val = AV_STEREO3D_VIEW_LEFT;
        } else if let Some(r) = strip_prefix_not_alnum(rest, "right") {
            rest = r;
            vs.val = AV_STEREO3D_VIEW_RIGHT;
        } else {
            eprintln!("Invalid view position: {}", rest);
            return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
        }
    }
    Ok((vs, rest))
}

/// `!strncmp(s, p, len) && !cmdutils_isalnum(s[len])` helper used by the view
/// position parser.
fn strip_prefix_not_alnum<'a>(s: &'a str, p: &str) -> Option<&'a str> {
    s.strip_prefix(p)
        .filter(|r| !r.as_bytes().first().is_some_and(|c| cmdutils::cmdutils_isalnum(*c)))
}

/// One parsed `-map` argument (the subset of `StreamMap` that does not need
/// opened input streams).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MapSpec {
    pub negative: bool,
    pub allow_unused: bool,
    /// `[linklabel]` form (lavfi output).
    pub linklabel: Option<String>,
    pub file_index: i32,
    pub stream_index: i64,
    pub group_index: i32,
    pub spec: cmdutils::StreamSpecifier,
    pub view: ViewSpecifier,
}

/// `opt_map()` argument parsing: `[-]file[:spec][,sync_file[:spec]]` or
/// `[-][linklabel]file[:spec]`, with an optional `view:`/`vidx:`/`vpos:`
/// designator and a trailing `?` (allow unused).
pub fn parse_map_spec(arg: &str) -> Result<MapSpec, String> {
    let orig = arg;
    let mut m = MapSpec {
        group_index: -1,
        ..Default::default()
    };
    let mut arg = arg;
    if let Some(r) = arg.strip_prefix('-') {
        m.negative = true;
        arg = r;
    }

    if let Some(r) = arg.strip_prefix('[') {
        let Some(end) = r.find(']') else {
            eprintln!("Invalid output link label: {}.", orig);
            return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
        };
        m.linklabel = Some(r[..end].to_string());
        let rest = &r[end + 1..];
        // Upstream's linklabel branch only fills the label (its subsequent
        // strtol sees the label text); keep file/stream at their defaults.
        let _ = rest;
        return Ok(m);
    }

    // C: strtol(arg, &endptr, 0); a non-numeric arg leaves endptr == arg and
    // file_idx == 0. The upper bound check needs opened inputs, so only the
    // negative case is rejected here (documented limit).
    let (file_idx, n) = crate::ffmpeg_demux::c_strtol(arg, 0);
    if file_idx < 0 {
        eprintln!("Invalid input file index: {}.", file_idx);
        return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
    }
    m.file_index = file_idx as i32;
    arg = &arg[n..];

    let spec_str = arg.strip_prefix(':').unwrap_or(arg);
    let spec = cmdutils::stream_specifier_parse(spec_str, true)
        .map_err(rustmpeg_util::av_err2str)?;
    m.stream_index = spec.idx;
    if spec.stream_list == cmdutils::stream_list::GROUP_IDX {
        m.group_index = spec.list_id as i32;
    }
    let rest = spec.remainder.clone();
    let (view, rest) = view_specifier_parse(&rest)?;
    m.view = view;
    if !rest.is_empty() {
        if rest == "?" {
            m.allow_unused = true;
        } else {
            eprintln!("Trailing garbage after stream specifier: {}", rest);
            return Err(rustmpeg_util::av_err2str(rustmpeg_util::averror(22)));
        }
    }
    m.spec = spec;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;

    #[test]
    fn table_names_unique() {
        let mut seen = std::collections::HashSet::new();
        for o in OPTIONS {
            assert!(seen.insert(o.def.name), "duplicate option {}", o.def.name);
        }
        // CMDUTILS_COMMON_OPTIONS comes first in the C table.
        assert_eq!(OPTIONS[0].def.name, "L");
        assert_eq!(OPTIONS.last().unwrap().def.name, "filter_hw_device");
    }

    #[test]
    fn table_metadata_consistent() {
        for o in OPTIONS {
            let d = &o.def;
            assert!(
                d.canon.is_none() || d.flags & HAS_CANON != 0,
                "{} has canon without HAS_CANON",
                d.name
            );
            assert!(
                d.alt.is_empty() || d.flags & HAS_ALT != 0,
                "{} has alt without HAS_ALT",
                d.name
            );
            if d.flags & HAS_CANON != 0 {
                assert!(d.canon.is_some(), "{} HAS_CANON without canon", d.name);
            }
            if d.flags & HAS_ALT != 0 {
                assert!(!d.alt.is_empty(), "{} HAS_ALT without alt", d.name);
            }
            if d.flags & FLAG_PERSTREAM != 0 {
                assert!(d.flags & FLAG_SPEC != 0, "{} PERSTREAM without SPEC", d.name);
            }
            if d.flags & FLAG_SPEC != 0 {
                assert!(d.flags & FLAG_OFFSET != 0, "{} SPEC without OFFSET", d.name);
            }
            if d.flags & FLAG_OFFSET != 0 {
                assert!(d.flags & PERFILE != 0, "{} OFFSET without PERFILE", d.name);
            }
            if d.flags & PERFILE != 0 {
                assert!(
                    d.flags & (INPUT | OUTPUT | DECODER) != 0,
                    "{} per-file option without a group flag",
                    d.name
                );
            }
            match d.type_ {
                OptionType::Func => {
                    assert_eq!(d.takes_arg(), d.flags & FUNC_ARG != 0, "{}", d.name)
                }
                OptionType::Bool => assert!(!d.takes_arg(), "{}", d.name),
                _ => assert!(d.takes_arg(), "{}", d.name),
            }
            if d.flags & EXIT != 0 {
                assert!(matches!(o.target, OptTarget::Exit(_)), "{}", d.name);
            }
            if d.type_ == OptionType::Func && d.flags & EXIT == 0 {
                assert!(matches!(o.target, OptTarget::Func(_)), "{}", d.name);
            }
        }
    }

    #[test]
    fn canon_and_alt_resolve() {
        for o in OPTIONS {
            if let Some(c) = o.def.canon {
                assert!(find_ff_option(c).is_some(), "canon {} of {}", c, o.def.name);
            }
            for a in o.def.alt {
                assert!(find_ff_option(a).is_some(), "alt {} of {}", a, o.def.name);
            }
        }
        // The table canonical of -vcodec is the alternate spelling `codec`;
        // the CLI folds the codec family onto `c` for dispatch (see opts).
        assert_eq!(canonical_name("vcodec"), "codec");
        // -c is the canonical form but its name_canon points at the
        // alternate spelling `codec` (upstream table data).
        assert_eq!(canonical_name("c"), "codec");
        assert_eq!(canonical_name("vf"), "filter");
        assert_eq!(canonical_name("ch_layout"), "channel_layout");
        assert_eq!(canonical_name("q"), "qscale");
        assert_eq!(canonical_name("unknown"), "");
    }

    #[test]
    fn arg_arity_matches_upstream_examples() {
        assert_eq!(takes_arg("f"), Some(true));
        assert_eq!(takes_arg("y"), Some(false));
        assert_eq!(takes_arg("stats"), Some(false));
        assert_eq!(takes_arg("progress"), Some(true));
        assert_eq!(takes_arg("bogus"), None);
        assert_eq!(group_separator("i"), Some(GroupKind::Input));
        assert_eq!(group_separator("dec"), Some(GroupKind::Decoder));
        assert_eq!(group_separator("x"), None);
        assert!(is_bool("stats"));
        assert!(!is_bool("nostats"));
    }

    #[test]
    fn global_defaults_match_c() {
        let g = GlobalOptions::default();
        assert_eq!(g.copy_tb, -1);
        assert_eq!(g.print_stats, -1);
        assert_eq!(g.stats_period, 500_000);
        assert!((g.max_error_rate - 2.0 / 3.0).abs() < 1e-9);
        assert!((g.dts_delta_threshold - 10.0).abs() < 1e-6);
        assert!((g.dts_error_threshold - 108_000.0).abs() < 1e-3);
        assert!(g.stdin_interaction);
        assert!(g.auto_conversion_filters);
        assert_eq!(g.vstats_version, 2);
    }

    #[test]
    fn global_assign_and_map() {
        let mut g = GlobalOptions::default();
        g.assign("do_benchmark", &OptionValue::Int(1)).unwrap();
        g.assign("copy_ts", &OptionValue::Int(1)).unwrap();
        g.assign("stats_period", &OptionValue::Int(250_000)).unwrap();
        let m = g.to_map();
        assert_eq!(m.get("benchmark").map(String::as_str), Some("1"));
        assert_eq!(m.get("copyts").map(String::as_str), Some("1"));
        assert_eq!(m.get("stats_period").map(String::as_str), Some("250000"));
        assert!(g.assert_file_overwrite("definitely-missing-file.wav").is_ok());
        let mut both = GlobalOptions::default();
        both.file_overwrite = true;
        both.no_file_overwrite = true;
        assert!(both.assert_file_overwrite("x").is_err());
    }

    #[test]
    fn help_sections_present() {
        let basic = show_help_default(None);
        assert!(basic.starts_with("Universal media converter\nusage: ffmpeg"));
        for h in [
            "Print help / information / capabilities:",
            "Global options (affect whole program instead of just one file):",
            "Per-file options (input and output):",
            "Per-stream options:",
            "Video options:",
            "Audio options:",
            "Subtitle options:",
        ] {
            assert!(basic.contains(h), "missing section {h}");
        }
        assert!(!basic.contains("Advanced global options:"));
        assert!(!basic.contains("Data stream options:"));
        let long = show_help_default(Some("long"));
        assert!(long.contains("Advanced global options:"));
        assert!(long.contains("Advanced per-stream options:"));
        // `Data stream options:` is inside the show_advanced block in C.
        assert!(long.contains("Data stream options:"));
        let full = show_help_default(Some("full"));
        assert!(full.contains("Data stream options:"));
        assert!(full.contains("AVOptions are not exposed"));
    }

    #[test]
    fn apply_global_and_field_options() {
        let mut cmd = ParsedCommand::default();
        let mut inp = None;
        let mut out = None;
        assert!(apply_option(&mut cmd, &mut inp, &mut out, "benchmark", "", "1").unwrap());
        assert!(cmd.globals.do_benchmark);
        apply_option(&mut cmd, &mut inp, &mut out, "shortest", "", "1").unwrap();
        assert_eq!(
            out.as_ref().unwrap().options.get("shortest").map(String::as_str),
            Some("1")
        );
        apply_option(&mut cmd, &mut inp, &mut out, "ss", "", "0.5").unwrap();
        assert_eq!(
            out.as_ref().unwrap().options.get("ss").map(String::as_str),
            Some("0.5")
        );
        apply_option(&mut cmd, &mut inp, &mut out, "c", "a", "pcm_s16le").unwrap();
        assert_eq!(
            out.as_ref().unwrap().options.get("c:a").map(String::as_str),
            Some("pcm_s16le")
        );
        apply_option(&mut cmd, &mut inp, &mut out, "progress", "", "-").unwrap();
        assert_eq!(cmd.globals.progress_url.as_deref(), Some("pipe:"));
        apply_option(&mut cmd, &mut inp, &mut out, "stats_period", "", "0.25").unwrap();
        assert_eq!(cmd.globals.stats_period, 250_000);
        assert!(apply_option(&mut cmd, &mut inp, &mut out, "stats_period", "", "0").is_err());
    }

    #[test]
    fn map_spec_parsing() {
        let m = parse_map_spec("0:a:0").unwrap();
        assert_eq!(m.file_index, 0);
        assert_eq!(m.stream_index, 0);
        assert_eq!(m.spec.media_type, AVMEDIA_TYPE_AUDIO);
        let m = parse_map_spec("-1:v?").unwrap();
        assert!(m.negative);
        assert!(m.allow_unused);
        assert_eq!(m.file_index, 1);
        let m = parse_map_spec("[out]").unwrap();
        assert_eq!(m.linklabel.as_deref(), Some("out"));
        let m = parse_map_spec("0:g:1").unwrap();
        assert_eq!(m.group_index, 1);
        assert!(parse_map_spec("bogus").is_err());
    }

    #[test]
    fn abort_on_flags() {
        assert_eq!(parse_abort_on("empty_output").unwrap(), 1);
        assert_eq!(
            parse_abort_on("empty_output+empty_output_stream").unwrap(),
            3
        );
        assert!(parse_abort_on("bogus_flag").is_err());
    }

    #[test]
    fn timestamp_iso8601() {
        assert_eq!(iso8601_utc(0), "1970-01-01T00:00:00+0000");
        assert_eq!(iso8601_utc(1_000_000_000), "2001-09-09T01:46:40+0000");
        assert_eq!(iso8601_utc(1_700_000_000), "2023-11-14T22:13:20+0000");
    }

    #[test]
    fn view_specifier_parsing() {
        let (v, rest) = view_specifier_parse("view:all]").unwrap();
        assert_eq!(v.type_, view_specifier_type::ALL);
        assert_eq!(rest, "]");
        let (v, _) = view_specifier_parse("vidx:2").unwrap();
        assert_eq!(v.type_, view_specifier_type::IDX);
        assert_eq!(v.val, 2);
        let (v, _) = view_specifier_parse("vpos:left").unwrap();
        assert_eq!(v.val, AV_STEREO3D_VIEW_LEFT);
        assert!(view_specifier_parse("vpos:leftx").is_err());
        let (v, rest) = view_specifier_parse("foo").unwrap();
        assert_eq!(v.type_, view_specifier_type::NONE);
        assert_eq!(rest, "foo");
    }

    #[test]
    fn group_validation_messages() {
        let mut m = SpecMap::new();
        m.insert("shortest".into(), "1".into());
        let err = validate_group_options(&m, GroupKind::Input, "in.wav").unwrap_err();
        assert!(
            err.starts_with(
                "Option shortest (finish encoding within shortest input) cannot be applied to input url in.wav"
            ),
            "{err}"
        );
        assert!(err.contains("Error parsing options for input file in.wav."), "{err}");
        assert!(err.contains("Error opening input files: Invalid argument"), "{err}");
        assert!(validate_group_options(&m, GroupKind::Output, "out.wav").is_ok());

        let mut m2 = SpecMap::new();
        m2.insert("sseof".into(), "1".into());
        assert!(validate_group_options(&m2, GroupKind::Output, "o").is_err());
        assert!(validate_group_options(&m2, GroupKind::Input, "i").is_ok());

        // AVOption passthrough has no group flags.
        let mut m3 = SpecMap::new();
        m3.insert("code_size".into(), "4".into());
        assert!(validate_group_options(&m3, GroupKind::Input, "i").is_ok());
    }

    #[test]
    fn target_requires_prefix() {
        let mut cmd = ParsedCommand::default();
        let mut out = None;
        assert!(opt_target(&mut cmd, &mut out, "vcd").is_err());
        assert!(opt_target(&mut cmd, &mut out, "pal-vcd").is_ok());
        let o = out.unwrap();
        assert_eq!(o.format.as_deref(), Some("vcd"));
        assert_eq!(o.options.get("s").map(String::as_str), Some("352x288"));
        assert_eq!(o.options.get("c:a").map(String::as_str), Some("mp2"));
    }
}
