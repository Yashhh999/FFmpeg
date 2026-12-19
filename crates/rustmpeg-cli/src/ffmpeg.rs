//! Port of `fftools/ffmpeg.c` from FFmpeg release/9.1.
//!
//! In 9.1 `ffmpeg.c` is the process-level shell around the scheduler: it
//! owns the global flags, the progress report and the `transcode()` main
//! loop, while `transcode_step()`/`process_input()`/`process_output()` have
//! moved into the scheduler threads (`ffmpeg_demux.c`, `ffmpeg_dec.c`,
//! `ffmpeg_filter.c`, `ffmpeg_enc.c`, `ffmpeg_mux.c`). Those files are
//! already ported (or ported in `ffmpeg_mux.rs`) synchronously in this CLI,
//! so this module keeps the same structure with a scheduler stand-in:
//!
//! | ffmpeg.c                             | here                                         |
//! |--------------------------------------|----------------------------------------------|
//! | `main()`                            | `main.rs` + `opts.rs` + `transcode.rs`        |
//! | `Scheduler *sch`                    | [`TranscodeScheduler`] trait, [`SyncScheduler`] |
//! | `sch_alloc/start/wait/stop/free`     | [`TranscodeScheduler`] methods               |
//! | `transcode()`                       | [`transcode`]                                |
//! | `transcode_step()`                  | scheduler threads: the per-file ports       |
//! | `process_input()`/`process_output()`| `ffmpeg_demux` / `ffmpeg_mux` synchronous loops |
//! | `print_report()`                    | [`print_report`] + [`format_report`]          |
//! | `print_stream_maps()`               | [`print_stream_maps`]                        |
//! | `ost_iter()`/`ist_iter()`           | [`ost_iter`]/[`ist_iter`] over local objects |
//! | `progress_avio`                     | [`ProgressOutput`] (file sink)               |
//! | `update_benchmark()`                | [`update_benchmark`]                         |
//! | `get_benchmark_time_stamps()`       | [`get_benchmark_time_stamps`] (user/sys 0)   |
//! | `getmaxrss()`                       | [`getmaxrss`] (0: no portable API)            |
//! | `check_avoptions_used()`            | already in `ffmpeg_mux_init` (not duplicated) |
//! | `frame_data()`/`packet_data()`      | `FrameData` is carried explicitly (`ffmpeg_enc`) |
//! | `term_init()`/`term_exit()`          | not modelled: no signal handlers in std Rust  |
//! | `read_key()`/tty handling           | [`read_key`] always reports no key            |
//! | `ffmpeg_cleanup()`                  | RAII; the observable log lines are kept where used |
//!
//! Ported literally: `print_report()`'s formatting and state machine (as
//! [`format_report`]), `print_stream_maps()`, the `transcode()` control
//! flow, `ost_iter()`/`ist_iter()`, the benchmark helpers and the key
//! handling switch.
//!
//! ## Documented limits
//!
//! * `check_keyboard_interaction()` is ported but [`read_key`] never returns
//!   a key: a synchronous CLI has no terminal polling, and the oracle
//!   harness runs with `-nostdin`-like semantics.
//! * `getmaxrss()` returns 0 (upstream does the same when the platform
//!   query is unavailable).
//! * `get_benchmark_time_stamps()` has no user/sys CPU time in std Rust;
//!   both are reported as 0 and the real time comes from the wall clock.
//! * `frame_data_ensure()` has no counterpart: the local `AVPacket` has no
//!   `opaque_ref`, so `FrameData` travels as separate values.

// The ported fftools API surface is intentionally larger than the current
// binary call sites (upstream keeps the same split between always-present
// helpers and conditionally used ones).
#![allow(dead_code)]

use std::fmt::Write as _;

use rustmpeg_codec_core::codec_desc::avcodec_get_name;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational, av_rescale_q, averror};

use crate::ffmpeg_demux::{AV_TIME_BASE, AV_TIME_BASE_Q, DemuxGlobals, Demuxer};
use crate::ffmpeg_enc::FF_QP2LAMBDA;
use crate::ffmpeg_filter::FilterGraph;
use crate::ffmpeg_mux::{MuxQueue, format_g, muxer_thread, of_filesize, of_write_trailer};
use crate::ffmpeg_mux_init::Muxer;
use crate::opts::SpecMap;

/// `FFMPEG_ERROR_RATE_EXCEEDED` (ffmpeg.h): `FFERRTAG('E','R','E','D')`.
pub const FFMPEG_ERROR_RATE_EXCEEDED: i32 = rustmpeg_util::error::fferrtag(b'E', b'R', b'E', b'D');

/// `AVERROR_EXIT` (libavutil/error.h).
const AVERROR_EXIT: i32 = rustmpeg_util::error::AVERROR_EXIT;

/// `av_gettime_relative()` analogue: microseconds from the wall clock.
/// Only differences between samples are used.
#[must_use]
pub fn now_us() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_micros() as i64,
        Err(_) => 0,
    }
}

/// Global fftools flags read by the `ffmpeg.c` port.
#[derive(Debug, Clone)]
pub struct FfmpegGlobals {
    /// `-stats` / `-nostats`; -1 = auto (upstream default).
    pub print_stats: i32,
    /// Report period in microseconds (`-stats_period`, default 0.5 s).
    pub stats_period: i64,
    pub stdin_interaction: bool,
    /// `-abort_on` flags.
    pub abort_on_flags: u32,
    pub do_benchmark: bool,
    pub do_benchmark_all: bool,
    pub copy_ts: bool,
    pub debug_ts: bool,
    pub exit_on_error: bool,
    /// `received_nb_signals`: incremented by the signal handler upstream.
    pub received_nb_signals: i32,
    /// `transcode_init_done`.
    pub transcode_init_done: bool,
    /// Emit AV_LOG_VERBOSE lines (the CLI has no log-level model).
    pub verbose: bool,
}

impl Default for FfmpegGlobals {
    fn default() -> Self {
        Self {
            print_stats: -1,
            stats_period: 500_000,
            stdin_interaction: false,
            abort_on_flags: 0,
            do_benchmark: false,
            do_benchmark_all: false,
            copy_ts: false,
            debug_ts: false,
            exit_on_error: false,
            received_nb_signals: 0,
            transcode_init_done: false,
            verbose: false,
        }
    }
}

fn opt_bool(v: &str) -> bool {
    !matches!(v, "0" | "false" | "False" | "no" | "off")
}

impl FfmpegGlobals {
    /// Fill the globals from a parsed option map (the local parser stores
    /// global options on the surrounding file group, like
    /// `DemuxGlobals::from_map`).
    #[must_use]
    pub fn from_map(m: &SpecMap) -> Self {
        let mut g = Self::default();
        if let Some(v) = m.get("stats") {
            g.print_stats = i32::from(opt_bool(v));
        }
        if let Some(v) = m.get("stats_period") {
            let mut t = 0i64;
            if rustmpeg_util::av_parse_time(&mut t, v, true) >= 0 {
                g.stats_period = t;
            }
        }
        if let Some(v) = m.get("stdin") {
            g.stdin_interaction = opt_bool(v);
        }
        if let Some(v) = m.get("benchmark") {
            g.do_benchmark = opt_bool(v);
        }
        if let Some(v) = m.get("benchmark_all") {
            g.do_benchmark_all = opt_bool(v);
        }
        if let Some(v) = m.get("copyts") {
            g.copy_ts = opt_bool(v);
        }
        if let Some(v) = m.get("debug_ts") {
            g.debug_ts = opt_bool(v);
        }
        if let Some(v) = m.get("xerror") {
            g.exit_on_error = opt_bool(v);
        }
        g
    }
}

/// `BenchmarkTimeStamps` (ffmpeg.c).
#[derive(Debug, Clone, Copy, Default)]
pub struct BenchmarkTimeStamps {
    pub real_usec: i64,
    pub user_usec: i64,
    pub sys_usec: i64,
}

/// `get_benchmark_time_stamps()`: std Rust has no process CPU time, so the
/// user/sys stamps are 0 (upstream does the same without `getrusage`).
#[must_use]
pub fn get_benchmark_time_stamps() -> BenchmarkTimeStamps {
    BenchmarkTimeStamps {
        real_usec: now_us(),
        user_usec: 0,
        sys_usec: 0,
    }
}

/// `getmaxrss()`: no portable API in std Rust (upstream returns 0 when the
/// platform query is unavailable).
#[must_use]
pub fn getmaxrss() -> i64 {
    0
}

/// `update_benchmark()`: log stage timings when `-benchmark_all` is set.
pub fn update_benchmark(
    globals: &FfmpegGlobals,
    current_time: &mut BenchmarkTimeStamps,
    label: Option<&str>,
) {
    if globals.do_benchmark_all {
        let t = get_benchmark_time_stamps();
        if let Some(label) = label {
            eprintln!(
                "bench: {:8} user {:8} sys {:8} real {} ",
                t.user_usec - current_time.user_usec,
                t.sys_usec - current_time.sys_usec,
                t.real_usec - current_time.real_usec,
                label
            );
        }
        *current_time = t;
    }
}

/// State kept in the static variables of `print_report()` (last interval,
/// first report, `copy_ts_first_pts`).
#[derive(Debug, Clone)]
pub struct ReportState {
    pub last_time: i64,
    pub first_report: bool,
    pub copy_ts_first_pts: i64,
}

impl Default for ReportState {
    fn default() -> Self {
        Self {
            last_time: -1,
            first_report: true,
            copy_ts_first_pts: AV_NOPTS_VALUE,
        }
    }
}

/// The two `AVBPrint` buffers `print_report()` builds.
#[derive(Debug, Clone, Default)]
pub struct ReportLine {
    pub buf: String,
    pub buf_script: String,
}

/// `ost_iter()`: walk output streams across all muxers.
pub fn ost_iter(muxers: &[Muxer], prev: Option<(usize, usize)>) -> Option<(usize, usize)> {
    let (mut of_idx, mut ost_idx) = match prev {
        Some((of, ost)) => (of, ost + 1),
        None => (0, 0),
    };
    while of_idx < muxers.len() {
        if ost_idx < muxers[of_idx].of.nb_streams {
            return Some((of_idx, ost_idx));
        }
        of_idx += 1;
        ost_idx = 0;
    }
    None
}

/// `ist_iter()`: walk input streams across all input files.
pub fn ist_iter(inputs: &[Demuxer], prev: Option<(usize, usize)>) -> Option<(usize, usize)> {
    let (mut if_idx, mut ist_idx) = match prev {
        Some((f, s)) => (f, s + 1),
        None => (0, 0),
    };
    while if_idx < inputs.len() {
        if ist_idx < inputs[if_idx].f.nb_streams {
            return Some((if_idx, ist_idx));
        }
        if_idx += 1;
        ist_idx = 0;
    }
    None
}

/// `print_report()` body: build the status line and the `-progress` script
/// buffer. Returns None when the report interval has not elapsed.
pub fn format_report(
    is_last_report: bool,
    timer_start: i64,
    cur_time: i64,
    pts_in: i64,
    globals: &FfmpegGlobals,
    muxers: &[Muxer],
    state: &mut ReportState,
    progress_active: bool,
) -> Option<ReportLine> {
    let total_size = muxers.first().map_or(-1, of_filesize);

    if globals.print_stats == 0 && !is_last_report && !progress_active {
        return None;
    }

    if !is_last_report {
        if state.last_time == -1 {
            state.last_time = cur_time;
        }
        let nb_output_files = muxers.len();
        let nb_output_dumped = muxers.iter().filter(|m| m.header_written).count();
        if ((cur_time - state.last_time) < globals.stats_period && !state.first_report)
            || (state.first_report && nb_output_dumped < nb_output_files)
        {
            return None;
        }
        state.last_time = cur_time;
    }

    // C: float t = (cur_time-timer_start) / 1000000.0;
    let t: f32 = ((cur_time - timer_start) as f64 / 1_000_000.0) as f32;

    let mut vid = false;
    let mut buf = String::new();
    let mut buf_script = String::new();
    let mut nb_frames_dup: u64 = 0;
    let mut nb_frames_drop: u64 = 0;

    let mut prev = None;
    while let Some((of_idx, ost_idx)) = ost_iter(muxers, prev) {
        let ost = &muxers[of_idx].of.streams[ost_idx].ost;
        let q: f32 = if ost.enc.is_some() {
            ost.quality as f32 / FF_QP2LAMBDA as f32
        } else {
            -1.0
        };

        if vid && ost.type_ == AVMEDIA_TYPE_VIDEO {
            let _ = write!(buf, "q={:2.1} ", q);
            let _ = writeln!(buf_script, "stream_{}_{}_q={:.1}", ost.file, ost.index, q);
        }
        if !vid && ost.type_ == AVMEDIA_TYPE_VIDEO {
            let frame_number = ost.packets_written;
            let fps: f32 = if t > 1.0 {
                frame_number as f32 / t
            } else {
                0.0
            };
            // C: fps=%3.*f with precision (fps < 9.95).
            let fps_str = if fps < 9.95 {
                format!("{fps:3.1}")
            } else {
                format!("{fps:3.0}")
            };
            let _ = write!(buf, "frame={frame_number:5} fps={fps_str} q={q:3.1} ");
            let _ = writeln!(buf_script, "frame={frame_number}");
            let _ = writeln!(buf_script, "fps={fps:.2}");
            let _ = writeln!(buf_script, "stream_{}_{}_q={:.1}", ost.file, ost.index, q);
            if is_last_report {
                buf.push('L');
            }

            if let Some(fref) = ost.filter {
                if let Some(fg) = muxers[of_idx].filtergraphs.get(fref.fg) {
                    if let Some(ofp) = fg.outputs.get(fref.idx) {
                        nb_frames_dup = ofp.nb_frames_dup;
                        nb_frames_drop = ofp.nb_frames_drop;
                    }
                }
            }

            vid = true;
        }
        prev = Some((of_idx, ost_idx));
    }

    let mut pts = pts_in;
    if globals.copy_ts {
        if state.copy_ts_first_pts == AV_NOPTS_VALUE && pts > 1 {
            state.copy_ts_first_pts = pts;
        }
        if state.copy_ts_first_pts != AV_NOPTS_VALUE {
            pts -= state.copy_ts_first_pts;
        }
    }

    // FFABS64U
    let abs_pts = pts.unsigned_abs();
    let us = (abs_pts % AV_TIME_BASE as u64) as i64;
    let secs = (abs_pts / AV_TIME_BASE as u64 % 60) as i32;
    let mins = (abs_pts / AV_TIME_BASE as u64 / 60 % 60) as i32;
    let hours = abs_pts / AV_TIME_BASE as u64 / 3600;
    let hours_sign = if pts < 0 { "-" } else { "" };

    let bitrate = if pts != AV_NOPTS_VALUE && pts != 0 && total_size >= 0 {
        total_size as f64 * 8.0 / (pts as f64 / 1000.0)
    } else {
        -1.0
    };
    let speed = if pts != AV_NOPTS_VALUE && t != 0.0 {
        pts as f64 / AV_TIME_BASE as f64 / t as f64
    } else {
        -1.0
    };

    if total_size < 0 {
        buf.push_str("size=N/A time=");
    } else {
        let _ = write!(buf, "size={:8.0}KiB time=", total_size as f64 / 1024.0);
    }
    if pts == AV_NOPTS_VALUE {
        buf.push_str("N/A ");
    } else {
        let _ = write!(
            buf,
            "{}{:02}:{:02}:{:02}.{:02} ",
            hours_sign,
            hours,
            mins,
            secs,
            (100 * us) / AV_TIME_BASE
        );
    }

    if bitrate < 0.0 {
        buf.push_str("bitrate=N/A");
        buf_script.push_str("bitrate=N/A\n");
    } else {
        let _ = write!(buf, "bitrate={bitrate:6.1}kbits/s");
        let _ = writeln!(buf_script, "bitrate={bitrate:6.1}kbits/s");
    }

    if total_size < 0 {
        buf_script.push_str("total_size=N/A\n");
    } else {
        let _ = writeln!(buf_script, "total_size={total_size}");
    }
    if pts == AV_NOPTS_VALUE {
        buf_script.push_str("out_time_us=N/A\n");
        buf_script.push_str("out_time_ms=N/A\n");
        buf_script.push_str("out_time=N/A\n");
    } else {
        let _ = writeln!(buf_script, "out_time_us={pts}");
        let _ = writeln!(buf_script, "out_time_ms={pts}");
        let _ = writeln!(
            buf_script,
            "out_time={}{:02}:{:02}:{:02}.{:06}",
            hours_sign, hours, mins, secs, us
        );
    }

    if nb_frames_dup != 0 || nb_frames_drop != 0 {
        let _ = write!(buf, " dup={nb_frames_dup} drop={nb_frames_drop}");
    }
    let _ = writeln!(buf_script, "dup_frames={nb_frames_dup}");
    let _ = writeln!(buf_script, "drop_frames={nb_frames_drop}");

    if speed < 0.0 {
        buf.push_str(" speed=N/A");
        buf_script.push_str("speed=N/A\n");
    } else {
        let s = format_g(speed, 3);
        let _ = write!(buf, " speed={s:>4}x");
        let _ = writeln!(buf_script, "speed={s:>4}x");
    }

    let secs_t = t as i32;
    let ms = ((t - secs_t as f32) * 1000.0) as i32;
    let mut mins_t = secs_t / 60;
    let secs_t2 = secs_t % 60;
    let hours_t = mins_t / 60;
    mins_t %= 60;
    let _ = write!(
        buf,
        " elapsed={}:{:02}:{:02}.{:02}",
        hours_t,
        mins_t,
        secs_t2,
        ms / 10
    );

    state.first_report = false;

    Some(ReportLine { buf, buf_script })
}

/// `progress_avio` stand-in: writes the `-progress` script to a file.
#[derive(Debug, Default)]
pub struct ProgressOutput {
    path: Option<String>,
    pending: String,
    opened: bool,
}

impl ProgressOutput {
    #[must_use]
    pub fn new(path: Option<String>) -> Self {
        Self {
            path,
            pending: String::new(),
            opened: false,
        }
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.path.is_some()
    }

    fn write(&mut self, s: &str) {
        self.pending.push_str(s);
    }

    /// `avio_flush()`: append the pending script to the progress file.
    fn flush(&mut self) -> Result<(), i32> {
        let Some(path) = &self.path else {
            self.pending.clear();
            return Ok(());
        };
        if path == "pipe:" || path == "-" {
            // `-progress -` / `-progress pipe:`: the AVIOContext is stdout.
            use std::io::Write as _;
            let mut out = std::io::stdout();
            let res = out
                .write_all(self.pending.as_bytes())
                .and_then(|()| out.flush());
            self.pending.clear();
            return res.map_err(|_| averror(5));
        }
        let res = if self.opened {
            use std::io::Write as _;
            std::fs::OpenOptions::new()
                .append(true)
                .open(path)
                .and_then(|mut f| f.write_all(self.pending.as_bytes()))
        } else {
            self.opened = true;
            std::fs::write(path, self.pending.as_bytes())
        };
        self.pending.clear();
        res.map_err(|_| averror(5))
    }
}

/// `print_report()`: emit the status line and the progress script.
pub fn print_report(
    is_last_report: bool,
    timer_start: i64,
    cur_time: i64,
    pts: i64,
    globals: &FfmpegGlobals,
    muxers: &[Muxer],
    state: &mut ReportState,
    mut progress: Option<&mut ProgressOutput>,
) {
    let progress_active = progress.as_ref().is_some_and(|p| p.is_active());
    let Some(line) = format_report(
        is_last_report,
        timer_start,
        cur_time,
        pts,
        globals,
        muxers,
        state,
        progress_active,
    ) else {
        return;
    };

    if globals.print_stats != 0 || is_last_report {
        let end = if is_last_report { '\n' } else { '\r' };
        eprint!("{}    {}", line.buf, end);
    }

    if let Some(progress) = progress.as_mut() {
        let mut script = line.buf_script;
        script.push_str(if is_last_report {
            "progress=end\n"
        } else {
            "progress=continue\n"
        });
        progress.write(&script);
        let _ = progress.flush();
    }
}

/// `print_stream_maps()`: list filtergraph edges and stream mapping.
pub fn print_stream_maps(inputs: &[Demuxer], muxers: &[Muxer]) {
    eprintln!("Stream mapping:");

    // The C code has one global filtergraphs array; the local model stores
    // graphs on their output file, so flatten them for the printer.
    let filtergraphs: Vec<&FilterGraph> =
        muxers.iter().flat_map(|m| m.filtergraphs.iter()).collect();
    let nb_filtergraphs = filtergraphs.len();

    let mut prev = None;
    while let Some((if_idx, ist_idx)) = ist_iter(inputs, prev) {
        let ist = &inputs[if_idx].f.streams[ist_idx].ist;
        for j in 0..ist.nb_filters {
            let Some(fref) = ist.filters.get(j).copied() else {
                continue;
            };
            let Some(fg) = filtergraphs.get(fref.fg) else {
                continue;
            };
            if !fg.is_simple {
                eprint!(
                    "  Stream #{}:{} ({}) -> {}",
                    ist.file,
                    ist.index,
                    ist.dec.map_or("?", |d| d.name),
                    fg.inputs.get(fref.idx).map_or("", |i| i.name.as_str())
                );
                if nb_filtergraphs > 1 {
                    eprint!(" (graph {})", fref.fg);
                }
                eprintln!();
            }
        }
        prev = Some((if_idx, ist_idx));
    }

    let mut prev = None;
    while let Some((of_idx, ost_idx)) = ost_iter(muxers, prev) {
        let ost = &muxers[of_idx].of.streams[ost_idx].ost;
        if let Some(att) = &ost.attachment_filename {
            // an attached file
            eprintln!("  File {} -> Stream #{}:{}", att, ost.file, ost.index);
            prev = Some((of_idx, ost_idx));
            continue;
        }

        if let Some(fref) = ost.filter {
            if let Some(fg) = filtergraphs.get(fref.fg) {
                if !fg.is_simple {
                    eprint!(
                        "  {}",
                        fg.outputs.get(fref.idx).map_or("", |o| o.name.as_str())
                    );
                    if nb_filtergraphs > 1 {
                        eprint!(" (graph {})", fref.fg);
                    }
                    let enc_name = ost
                        .enc
                        .as_ref()
                        .and_then(|e| e.enc_ctx.as_ref())
                        .map_or("?", |p| avcodec_get_name(p.codec_id));
                    eprintln!(" -> Stream #{}:{} ({})", ost.file, ost.index, enc_name);
                    prev = Some((of_idx, ost_idx));
                    continue;
                }
            }
        }

        let (ist_file, ist_index) = match ost.ist {
            Some(r) => (
                r.file,
                inputs
                    .get(r.file)
                    .and_then(|d| d.f.streams.get(r.stream))
                    .map_or(0, |ds| ds.ist.index),
            ),
            None => (0, 0),
        };
        eprint!(
            "  Stream #{}:{} -> #{}:{}",
            ist_file, ist_index, ost.file, ost.index
        );
        if let Some(enc) = &ost.enc {
            let in_codec_name = match ost.ist {
                Some(r) => inputs
                    .get(r.file)
                    .and_then(|d| d.f.streams.get(r.stream))
                    .and_then(|ds| ds.ist.dec)
                    .map_or("?", |d| d.name),
                None => "?",
            };
            let decoder_name = in_codec_name;
            let out_codec_name = enc
                .enc_ctx
                .as_ref()
                .map_or("?", |p| avcodec_get_name(p.codec_id));
            let encoder_name = out_codec_name;
            eprint!(
                " ({} ({}) -> {} ({}))",
                in_codec_name,
                if decoder_name == in_codec_name {
                    "native"
                } else {
                    decoder_name
                },
                out_codec_name,
                if encoder_name == out_codec_name {
                    "native"
                } else {
                    encoder_name
                }
            );
        } else {
            eprint!(" (copy)");
        }
        eprintln!();
        prev = Some((of_idx, ost_idx));
    }
}

/// `read_key()`: keyboard polling is not modelled in the synchronous CLI.
/// Always "no key" (the same value upstream sees without a terminal).
pub fn read_key() -> i32 {
    -1
}

/// `check_keyboard_interaction()`: the key switch is ported, but
/// [`read_key`] never produces a key. `last_time` is the C static.
pub fn check_keyboard_interaction(cur_time: i64, last_time: &mut i64) -> i32 {
    let key = if cur_time - *last_time >= 100_000 {
        *last_time = cur_time;
        read_key()
    } else {
        -1
    };
    if key == 'q' as i32 {
        eprintln!("\n\n[q] command received. Exiting.\n");
        return AVERROR_EXIT;
    }
    if key == '+' as i32 {
        // av_log_set_level(av_log_get_level()+10)
    }
    if key == '-' as i32 {
        // av_log_set_level(av_log_get_level()-10)
    }
    if key == 'c' as i32 || key == 'C' as i32 {
        eprintln!("\nEnter command: <target>|all <time>|-1 <command>[ <argument>]");
        // set_tty_echo()/read_key() command line: not modelled.
    }
    if key == '?' as i32 {
        eprintln!(
            "key    function\n\
             ?      show this help\n\
             +      increase verbosity\n\
             -      decrease verbosity\n\
             c      Send command to first matching filter supporting it\n\
             C      Send/Queue command to all matching filters\n\
             h      dump packets/hex press to cycle through the 3 states\n\
             q      quit\n\
             s      Show QP histogram\n"
        );
    }
    0
}

/// Scheduler stand-in used by [`transcode`].
pub trait TranscodeScheduler {
    /// `sch_start()`.
    fn start(&mut self, _muxers: &mut [Muxer]) -> Result<(), i32> {
        Ok(())
    }
    /// `sch_wait()`: run one scheduler iteration for at most `timeout_us`
    /// and return true when all threads finished. `transcode_ts` is the
    /// progress timestamp in `AV_TIME_BASE_Q`.
    fn wait(&mut self, muxers: &mut [Muxer], timeout_us: i64, transcode_ts: &mut i64) -> bool;
    /// `sch_stop()`.
    fn stop(&mut self, _muxers: &mut [Muxer], _transcode_ts: &mut i64) -> i32 {
        0
    }
}

/// Synchronous scheduler: the mux "thread" drains a pre-filled
/// [`MuxQueue`], the demux/encode/filter work having already been performed
/// by the caller.
pub struct SyncScheduler {
    pub queue: MuxQueue,
    pub globals: DemuxGlobals,
    done: bool,
    last_ret: i32,
}

impl SyncScheduler {
    #[must_use]
    pub fn new(queue: MuxQueue, globals: DemuxGlobals) -> Self {
        Self {
            queue,
            globals,
            done: false,
            last_ret: 0,
        }
    }
}

impl TranscodeScheduler for SyncScheduler {
    fn wait(&mut self, muxers: &mut [Muxer], _timeout_us: i64, transcode_ts: &mut i64) -> bool {
        if self.done {
            return true;
        }
        self.last_ret = muxer_thread(muxers, &mut self.queue, transcode_ts, &self.globals);
        self.done = self.last_ret < 0 || self.queue.is_done();
        self.done
    }

    fn stop(&mut self, _muxers: &mut [Muxer], _transcode_ts: &mut i64) -> i32 {
        self.last_ret
    }
}

/// `transcode()` (ffmpeg.c): print the stream map, start the scheduler,
/// report progress until it finishes, then write the trailers and the final
/// report.
pub fn transcode<S: TranscodeScheduler>(
    sch: &mut S,
    muxers: &mut [Muxer],
    inputs: &[Demuxer],
    globals: &mut FfmpegGlobals,
    report: &mut ReportState,
    mut progress: Option<&mut ProgressOutput>,
) -> i32 {
    print_stream_maps(inputs, muxers);

    globals.transcode_init_done = true;

    let mut ret = match sch.start(muxers) {
        Ok(()) => 0,
        Err(e) => return e,
    };

    if globals.stdin_interaction {
        eprintln!("Press [q] to stop, [?] for help");
    }

    let timer_start = now_us();
    let mut transcode_ts: i64 = 0;
    let mut last_time = 0i64;

    while !sch.wait(muxers, globals.stats_period, &mut transcode_ts) {
        let cur_time = now_us();

        if globals.received_nb_signals > 0 {
            break;
        }

        // if 'q' pressed, exits
        if globals.stdin_interaction && check_keyboard_interaction(cur_time, &mut last_time) < 0 {
            break;
        }

        // dump report by using the output first video and audio streams
        print_report(
            false,
            timer_start,
            cur_time,
            transcode_ts,
            globals,
            muxers,
            report,
            progress.as_deref_mut(),
        );
    }

    ret = crate::ffmpeg_demux::err_merge(ret, sch.stop(muxers, &mut transcode_ts));

    // write the trailer if needed
    for i in 0..muxers.len() {
        let err = of_write_trailer(&mut muxers[i], globals.abort_on_flags, globals.verbose);
        ret = crate::ffmpeg_demux::err_merge(ret, err);
    }

    // dump report by using the first video and audio streams
    print_report(
        true,
        timer_start,
        now_us(),
        transcode_ts,
        globals,
        muxers,
        report,
        progress,
    );

    ret
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg_mux_init::{MuxStream, OutputStream};

    fn audio_muxer(data: u64) -> Muxer {
        let mut mux = Muxer::new(0);
        mux.fc.new_stream().codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let mut ost = OutputStream::new(0, 0, AVMEDIA_TYPE_AUDIO);
        ost.packets_written = 3;
        let mut ms = MuxStream::new(ost, "out#0".to_string());
        ms.data_size_mux = data;
        mux.of.streams.push(ms);
        mux.of.nb_streams = 1;
        mux.header_written = true;
        mux.last_filesize = data as i64;
        mux
    }

    #[test]
    fn final_report_audio_only_matches_upstream_format() {
        let mux = audio_muxer(1024);
        let mut state = ReportState::default();
        let globals = FfmpegGlobals::default();
        // t = 2s exactly
        let line = format_report(
            true,
            0,
            2_000_000,
            1_000_000,
            &globals,
            std::slice::from_ref(&mux),
            &mut state,
            false,
        )
        .unwrap();
        assert_eq!(
            line.buf,
            "size=       1KiB time=00:00:01.00 bitrate=   8.2kbits/s speed= 0.5x elapsed=0:00:02.00"
        );
        assert_eq!(
            line.buf_script,
            "bitrate=   8.2kbits/s\ntotal_size=1024\nout_time_us=1000000\nout_time_ms=1000000\nout_time=00:00:01.000000\ndup_frames=0\ndrop_frames=0\nspeed= 0.5x\n"
        );
    }

    #[test]
    fn report_interval_skips_early_reports() {
        let mux = audio_muxer(0);
        let mut state = ReportState::default();
        let globals = FfmpegGlobals::default();
        // First report is only emitted once the output was dumped; it is,
        // so a report at t=0 is allowed (last_time starts at cur_time).
        assert!(
            format_report(
                false,
                0,
                0,
                0,
                &globals,
                std::slice::from_ref(&mux),
                &mut state,
                false
            )
            .is_some()
        );
        // Next report within stats_period is skipped.
        assert!(
            format_report(
                false,
                0,
                100_000,
                0,
                &globals,
                std::slice::from_ref(&mux),
                &mut state,
                false
            )
            .is_none()
        );
        // After the period it is emitted again.
        assert!(
            format_report(
                false,
                0,
                600_000,
                0,
                &globals,
                std::slice::from_ref(&mux),
                &mut state,
                false
            )
            .is_some()
        );
    }

    #[test]
    fn print_stats_zero_suppresses_non_final_reports() {
        let mux = audio_muxer(0);
        let mut state = ReportState::default();
        let mut globals = FfmpegGlobals::default();
        globals.print_stats = 0;
        assert!(
            format_report(
                false,
                0,
                0,
                0,
                &globals,
                std::slice::from_ref(&mux),
                &mut state,
                false
            )
            .is_none()
        );
        assert!(
            format_report(
                true,
                0,
                0,
                0,
                &globals,
                std::slice::from_ref(&mux),
                &mut state,
                false
            )
            .is_some()
        );
    }

    #[test]
    fn nopts_report_uses_na_fields() {
        let mux = audio_muxer(0);
        let mut state = ReportState::default();
        let globals = FfmpegGlobals::default();
        let line = format_report(
            true,
            0,
            0,
            AV_NOPTS_VALUE,
            &globals,
            std::slice::from_ref(&mux),
            &mut state,
            false,
        )
        .unwrap();
        assert!(line.buf.contains("time=N/A"), "{}", line.buf);
        assert!(line.buf.contains("bitrate=N/A"), "{}", line.buf);
        assert!(line.buf_script.contains("out_time=N/A\n"));
        assert!(line.buf_script.contains("total_size=0\n"));
    }

    #[test]
    fn video_stream_adds_frame_fps_fields() {
        let mut mux = Muxer::new(0);
        mux.fc.new_stream().codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        let mut ost = OutputStream::new(0, 0, AVMEDIA_TYPE_VIDEO);
        ost.packets_written = 5;
        mux.of
            .streams
            .push(MuxStream::new(ost, "out#0".to_string()));
        mux.of.nb_streams = 1;
        mux.header_written = true;
        mux.last_filesize = 2048;
        let mut state = ReportState::default();
        let globals = FfmpegGlobals::default();
        // t = 2s, 5 frames -> fps = 2.5 -> printed with one decimal
        let line = format_report(
            true,
            0,
            2_000_000,
            1_000_000,
            &globals,
            std::slice::from_ref(&mux),
            &mut state,
            false,
        )
        .unwrap();
        assert!(
            line.buf.starts_with("frame=    5 fps=2.5 q=-1.0 L"),
            "{}",
            line.buf
        );
        assert!(
            line.buf_script
                .starts_with("frame=5\nfps=2.50\nstream_0_0_q=-1.0\n")
        );
    }

    #[test]
    fn ost_iter_walks_all_files() {
        let mut m1 = Muxer::new(0);
        m1.of.streams.push(MuxStream::new(
            OutputStream::new(0, 0, AVMEDIA_TYPE_AUDIO),
            "a".into(),
        ));
        m1.of.nb_streams = 1;
        let mut m2 = Muxer::new(1);
        m2.of.streams.push(MuxStream::new(
            OutputStream::new(1, 0, AVMEDIA_TYPE_VIDEO),
            "v".into(),
        ));
        m2.of.nb_streams = 1;
        let muxers = vec![m1, m2];
        let mut got = Vec::new();
        let mut prev = None;
        while let Some(p) = ost_iter(&muxers, prev) {
            got.push(p);
            prev = Some(p);
        }
        assert_eq!(got, vec![(0, 0), (1, 0)]);
    }

    #[test]
    fn transcode_runs_mux_thread_and_writes_trailer() {
        use crate::ffmpeg_mux::MuxQueue;
        use crate::ffmpeg_mux_init::{Muxer, mux_format_flags};
        use rustmpeg_formats_wav::WavMuxer;

        let mut mux = Muxer::new(0);
        mux.fc.url = "out.wav".into();
        mux.fc.format_name = "wav".into();
        mux.of.url = "out.wav".into();
        mux.format_name = "wav".into();
        mux.format_flags = mux_format_flags("wav");
        {
            let st = mux.fc.new_stream();
            st.time_base = AVRational::new(1, 8000);
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S16LE;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.block_align = 2;
        }
        let mut ost = OutputStream::new(0, 0, AVMEDIA_TYPE_AUDIO);
        ost.st = 0;
        let mut ms = MuxStream::new(ost, "out#0".into());
        ms.par_in = mux.fc.streams[0].codecpar.clone();
        mux.of.streams.push(ms);
        mux.of.nb_streams = 1;
        mux.sch_stream_idx = vec![0];
        mux.nb_sch_stream_idx = 1;
        mux.mux = Some(Box::new(WavMuxer::new()));
        mux.pb = Some(rustmpeg_format_core::avio::MemoryIo::new_writable());
        assert_eq!(crate::ffmpeg_mux::mux_check_init(&mut mux), 0);

        let mut queue = MuxQueue::new(1);
        let mut pkt = rustmpeg_util::AVPacket::new(&[7u8; 160]);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 80;
        pkt.time_base = AVRational::new(1, 8000);
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        queue.push_packet(0, pkt, crate::ffmpeg_enc::FrameData::default());
        queue.set_eof();

        let mut sched = SyncScheduler::new(queue, DemuxGlobals::default());
        let mut globals = FfmpegGlobals::default();
        let mut state = ReportState::default();
        let mut muxers = vec![mux];
        let ret = transcode(&mut sched, &mut muxers, &[], &mut globals, &mut state, None);
        assert_eq!(ret, 0);
        assert_eq!(muxers[0].of.streams[0].ost.packets_written, 1);
        let bytes = muxers[0].pb.as_ref().unwrap().as_bytes();
        assert_eq!(&bytes[..4], b"RIFF");
    }
}
