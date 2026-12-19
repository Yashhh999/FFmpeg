//! Filter batch 55: tremolo, adenorm, aphaser, apulsator and
//! volumedetect (wave-166).
//!
//! Clean-room ports of `libavfilter/af_tremolo.c` (`CONFIG_TREMOLO_FILTER`),
//! `libavfilter/af_adenorm.c` (`CONFIG_ADENORM_FILTER`),
//! `libavfilter/af_aphaser.c` (`CONFIG_APHASER_FILTER`),
//! `libavfilter/af_apulsator.c` (`CONFIG_APULSATOR_FILTER`) and
//! `libavfilter/af_volumedetect.c` (`CONFIG_VOLUMEDETECT_FILTER`) against
//! FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `tremolo`, `adenorm`, `aphaser`,
//! `apulsator` and `volumedetect`. All are deterministic scalar C once
//! `-cpuflags 0` disables SIMD and `-filter_threads 1` forces a single job;
//! none needs a GPU, an external library, a neural-network backend or a
//! codec. Every source was confirmed at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: `vibrato` (its delay line is
//! `av_malloc`-ed and read before being written, so the C output depends on
//! uninitialized heap memory - verified: inserting `asetnsamples` changes the
//! reference bytes), `compensationdelay` and `crystalizer` (already ported in
//! `filters54.rs` by a concurrent batch), `whisper` (external model),
//! `lv2`/`ladspa`/`bs2b`/`rubberband` (external libraries) and the
//! `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi` wrappers (GPU).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `tremolo`:
//!   - `f` (double, default 5.0, range 0.1..20000).
//!   - `d` (double, default 0.5, range 0..1).
//!   - Positional: `f d`.
//! * `adenorm`:
//!   - `level` (double, default -351, range -451..-90).
//!   - `type` (int, default `dc`=0, range 0..3, unit `type`): `dc`=0,
//!     `ac`=1, `square`=2, `pulse`=3.
//!   - Positional: `level type`.
//! * `aphaser`:
//!   - `in_gain` (double, default 0.4, range 0..1).
//!   - `out_gain` (double, default 0.74, range 0..1e9).
//!   - `delay` (double, default 3, range 0..5).
//!   - `decay` (double, default 0.4, range 0..0.99).
//!   - `speed` (double, default 0.5, range 0.1..2).
//!   - `type` (int, default `triangular`=1, range 0..1, unit `type`):
//!     `triangular`/`t`=1, `sinusoidal`/`s`=0.
//!   - Positional: `in_gain out_gain delay decay speed type`.
//! * `apulsator`:
//!   - `level_in` (double, default 1, range 0.015625..64).
//!   - `level_out` (double, default 1, range 0.015625..64).
//!   - `mode` (int, default `sine`=0, range 0..4, unit `mode`): `sine`=0,
//!     `triangle`=1, `square`=2, `sawup`=3, `sawdown`=4.
//!   - `amount` (double, default 1, range 0..1).
//!   - `offset_l` (double, default 0, range 0..1).
//!   - `offset_r` (double, default 0.5, range 0..1).
//!   - `width` (double, default 1, range 0..2).
//!   - `timing` (int, default `hz`=2, range 0..2, unit `timing`): `bpm`=0,
//!     `ms`=1, `hz`=2.
//!   - `bpm` (double, default 120, range 30..300).
//!   - `ms` (int, default 500, range 10..2000).
//!   - `hz` (double, default 2, range 0.01..100).
//!   - Positional: `level_in level_out mode amount offset_l offset_r width
//!     timing bpm ms hz`.
//! * `volumedetect`: no options.
//!
//! All option values are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: numeric options are range-checked as doubles before
//! `llrint`, and named unit constants are accepted before the numeric
//! form.
//!
//! # Accepted formats
//!
//! * `tremolo`: `AV_SAMPLE_FMT_DBL` (`FILTER_SINGLE_SAMPLEFMT`), any channel
//!   count.
//! * `adenorm`: `AV_SAMPLE_FMT_FLTP`, `AV_SAMPLE_FMT_DBLP`, any channel
//!   count.
//! * `aphaser`: `AV_SAMPLE_FMT_DBL`, `DBLP`, `FLT`, `FLTP`, `S32`, `S32P`,
//!   `S16`, `S16P`, any channel count.
//! * `apulsator`: `AV_SAMPLE_FMT_DBL` and `AV_CHANNEL_LAYOUT_STEREO` only.
//! * `volumedetect`: `AV_SAMPLE_FMT_S16`, `AV_SAMPLE_FMT_S16P`, any channel
//!   count.
//!
//! The sample-format and channel-count constraints are advertised on the
//! [`FilterPad`] lists; a mismatching frame is rejected with `EINVAL` (the
//! C graph would have auto-inserted `aformat`/`aresample`, which is the
//! CLI's job in this crate too).
//!
//! # Port notes / limits
//!
//! * [`VolumeDetectFilter`] is metadata-only (`AVFILTER_FLAG_METADATA_ONLY`):
//!   the frame is forwarded untouched and the histogram is accumulated in
//!   [`VolumeDetectFilter::histogram`]. [`VolumeDetectFilter::log_lines`]
//!   reproduces the exact INFO strings `uninit` prints (`n_samples`,
//!   `mean_volume`, `max_volume`, `histogram_<n>db`), including the
//!   `av_log2` sample shift for huge inputs and the `(int)` truncation of
//!   the per-bin dB index.
//! * `aphaser` inlines the `WAVE_SIN`/`WAVE_TRI` integer-table path of
//!   `libavfilter/generate_wave_table.c` (a helper shared with other
//!   filters; its own registry entry stays PENDING). `modulation_buffer` is
//!   fully written by the generator, `delay_buffer` starts zeroed
//!   (`av_calloc`).
//! * `aphaser`'s `init()` clipping warnings and `apulsator`'s runtime
//!   `process_command` are not modelled (this crate applies options at
//!   configure time).
//! * `tremolo`/`apulsator` divide by options at configure time; a link
//!   without a sample rate is rejected with `EINVAL` (upstream would divide
//!   by zero and read out of bounds).
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//! * Channel counts above 8 are supported through `AVFrame.extended_buf`
//!   for planar formats, matching C `extended_data`.
//!
//! # Skipped template paths
//!
//! None of the five sources has a template or per-architecture DSP file:
//! every one is scalar C. The skipped upstream code is framework-level only:
//!
//! * all five: `query_formats` negotiation (advertised as pad lists), slice
//!   threading (`ff_filter_execute` splits channels; with one job the result
//!   is the sequential loop), `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.
//! * `af_tremolo.c`, `af_apulsator.c`, `af_aphaser.c`, `af_adenorm.c`: the
//!   `filter_frame` writability dance is ported with `av_frame_is_writable`,
//!   but the sample source is snapshotted before the output plane is
//!   written (same bytes, no aliasing).
//! * `af_volumedetect.c`: nothing beyond the graph's metadata-only flag and
//!   the log callbacks (the strings are reproduced by
//!   [`VolumeDetectFilter::log_lines`]).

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
    clippy::comparison_chain,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::eq_op,
    clippy::excessive_precision,
    clippy::semicolon_if_nothing_returned,
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::neg_multiply,
    clippy::assign_op_pattern,
    clippy::manual_midpoint,
    clippy::if_not_else,
    clippy::modulo_one,
    clippy::single_match_else,
    clippy::manual_clamp,
    clippy::unnecessary_literal_bound
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP,
    AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32,
    AV_SAMPLE_FMT_S32P,
};
use rustmpeg_util::{av_frame_is_writable, AVBuffer, AVFrame, AVRational};
use std::f64::consts::{LN_10, PI};

const EINVAL: i32 = -22;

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

/// `AV_OPT_TYPE_INT` value parsing: `opt.c` range-checks the parsed double
/// and then stores `llrint(value)`.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_DOUBLE`: range-check and store the double.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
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

/// `av_clipd_c` = `FFMIN(FFMAX(a, amin), amax)` (NaN maps to `amin`).
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    let a = if a > amin { a } else { amin };
    if a < amax { a } else { amax }
}

/// `av_log2` for `unsigned`: floor(log2(x)), 0 for x == 0.
fn av_log2_u64(x: u64) -> i32 {
    if x == 0 {
        0
    } else {
        x.ilog2() as i32
    }
}

/// C `lrint` on this host: round to nearest, ties to even.
fn lrint(x: f64) -> i64 {
    x.round_ties_even() as i64
}

// ---------------------------------------------------------- audio frames

fn bps_of(fmt: i32) -> usize {
    av_get_bytes_per_sample(fmt).max(0) as usize
}

fn fmt_planar(fmt: i32) -> bool {
    av_sample_fmt_is_planar(fmt)
}

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 {
        f.channels as usize
    } else if link.channels > 0 {
        link.channels as usize
    } else {
        0
    }
}

fn sample_rate_of(f: &AVFrame, link: &Link) -> i32 {
    if f.sample_rate > 0 {
        f.sample_rate
    } else {
        link.sample_rate
    }
}

fn tb_of(f: &AVFrame, link: &Link) -> AVRational {
    if f.time_base.den != 0 {
        f.time_base
    } else {
        link.time_base
    }
}

fn planes_of(fmt: i32, channels: usize) -> usize {
    if fmt_planar(fmt) {
        channels
    } else {
        1
    }
}

/// Link/format parameters an audio output frame is allocated with
/// (`ff_get_audio_buffer(outlink, nb_samples)`).
#[derive(Clone, Copy, Debug)]
struct AudioParams {
    format: i32,
    channels: usize,
    channel_layout: u64,
    sample_rate: i32,
    time_base: AVRational,
}

impl AudioParams {
    fn from_frame(frame: &AVFrame, link: &Link) -> Self {
        Self {
            format: frame.format,
            channels: channels_of(frame, link),
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(frame, link),
            time_base: tb_of(frame, link),
        }
    }

    /// Allocate a zeroed audio frame of `ns` samples.
    fn alloc(&self, ns: usize) -> AVFrame {
        let bps = bps_of(self.format);
        let mut out = AVFrame::new();
        out.format = self.format;
        out.channels = self.channels as i32;
        out.channel_layout = self.channel_layout;
        out.sample_rate = self.sample_rate;
        out.time_base = self.time_base;
        out.nb_samples = ns as i32;
        if fmt_planar(self.format) {
            for ch in 0..self.channels {
                let buf = vec![0u8; ns * bps];
                if ch < 8 {
                    out.linesize[ch] = buf.len() as i32;
                    out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
                } else {
                    out.extended_buf.push(AVBuffer::from_bytes(&buf));
                    out.extended_data_offset.push(0);
                }
            }
        } else {
            let buf = vec![0u8; ns * self.channels * bps];
            out.linesize[0] = buf.len() as i32;
            out.buf[0] = Some(AVBuffer::from_bytes(&buf));
        }
        out
    }
}

/// `av_frame_copy_props` subset for audio frames.
fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.pkt_dts = src.pkt_dts;
    dst.pkt_duration = src.pkt_duration;
    dst.duration = src.duration;
    dst.time_base = src.time_base;
    dst.flags = src.flags;
    dst.channel_layout = src.channel_layout;
    dst.ch_layout = src.ch_layout.clone();
    dst.sample_rate = src.sample_rate;
    dst.channels = src.channels;
    dst.format = src.format;
}

/// Snapshot every active plane of a frame (used before writing an output
/// that may alias the input when C would process in place).
fn snapshot_planes(f: &AVFrame, planes: usize) -> Vec<Vec<u8>> {
    (0..planes).map(|p| f.plane(p).to_vec()).collect()
}

/// Build an output frame: the input itself when writable, else a fresh
/// buffer with the C `av_frame_copy_props`.
fn output_frame(frame: AVFrame, p: &AudioParams) -> (AVFrame, bool) {
    if av_frame_is_writable(&frame) != 0 {
        (frame, true)
    } else {
        let ns = frame.nb_samples.max(0) as usize;
        let mut out = p.alloc(ns);
        copy_props(&mut out, &frame);
        (out, false)
    }
}

fn read_i16(s: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([s[i * 2], s[i * 2 + 1]])
}

fn write_i16(s: &mut [u8], i: usize, v: i16) {
    s[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
}

fn read_i32(s: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn write_i32(s: &mut [u8], i: usize, v: i32) {
    s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_f32(s: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn write_f32(s: &mut [u8], i: usize, v: f32) {
    s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_f64(s: &[u8], i: usize) -> f64 {
    f64::from_le_bytes([
        s[i * 8],
        s[i * 8 + 1],
        s[i * 8 + 2],
        s[i * 8 + 3],
        s[i * 8 + 4],
        s[i * 8 + 5],
        s[i * 8 + 6],
        s[i * 8 + 7],
    ])
}

fn write_f64(s: &mut [u8], i: usize, v: f64) {
    s[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}

// -------------------------------------------------------- wave generation

/// `enum WaveType` of `generate_wave_table.h`.
pub const WAVE_SIN: i32 = 0;
pub const WAVE_TRI: i32 = 1;
pub const WAVE_NB: i32 = 2;

/// `ff_generate_wave_table()` for the `AV_SAMPLE_FMT_S32` table used by
/// `aphaser` (the DBL/FLT/S16 outputs of the shared helper are unused here).
fn generate_wave_table_s32(
    wave_type: i32,
    table: &mut [i32],
    min: f64,
    max: f64,
    phase: f64,
) {
    let table_size = table.len() as u32;
    // uint32_t phase_offset = phase / M_PI / 2 * table_size + 0.5;
    let phase_offset = (phase / PI / 2.0 * f64::from(table_size) + 0.5) as u32;
    for i in 0..table_size {
        let point = i.wrapping_add(phase_offset) % table_size;
        let mut d = match wave_type {
            WAVE_SIN => ((f64::from(point) / f64::from(table_size) * 2.0 * PI).sin() + 1.0) / 2.0,
            _ => {
                // WAVE_TRI
                let mut d = f64::from(point) * 2.0 / f64::from(table_size);
                match (4 * point) / table_size {
                    0 => d += 0.5,
                    1 | 2 => d = 1.5 - d,
                    3 => d -= 1.5,
                    _ => {}
                }
                d
            }
        };
        d = d * (max - min) + min;
        // AV_SAMPLE_FMT_S32: d += d < 0 ? -0.5 : 0.5; then (int32_t)d.
        table[i as usize] = (d + if d < 0.0 { -0.5 } else { 0.5 }) as i32;
    }
}

// ================================================================ tremolo

/// `af_tremolo.c`: amplitude modulation by a sine table (packed double).
pub struct TremoloFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `f` (default 5.0, 0.1..20000).
    pub freq: f64,
    /// `d` (default 0.5, 0..1).
    pub depth: f64,
    /// `s->table` (one full modulation period, `lrint(sr/freq + 0.5)` entries).
    pub table: Vec<f64>,
    index: usize,
    configured: bool,
}

impl TremoloFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBL])],
            out_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBL])],
            freq: 5.0,
            depth: 0.5,
            table: Vec::new(),
            index: 0,
            configured: false,
        };
        walk_opts(args, &["f", "d"], |key, val| {
            match key {
                "f" => f.freq = parse_double_opt(val, 0.1, 20000.0)?,
                "d" => f.depth = parse_double_opt(val, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        let sr = f64::from(link.sample_rate);
        // config_input: table_size = lrint(sample_rate / freq + 0.5)
        let table_size = lrint(sr / self.freq + 0.5);
        if table_size <= 0 {
            return Err(EINVAL);
        }
        let offset = 1.0 - self.depth / 2.0;
        self.table = Vec::with_capacity(table_size as usize);
        for i in 0..table_size {
            let mut env = self.freq * i as f64 / sr;
            env = (2.0 * PI * ((env + 0.25) % 1.0)).sin();
            self.table.push(env * (1.0 - offset.abs()) + offset);
        }
        self.index = 0;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for TremoloFilter {
    fn name(&self) -> &str {
        "tremolo"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_DBL {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels == 0 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src = snapshot_planes(&frame, 1);
        let (mut out, _in_place) = output_frame(frame, &p);
        let dst = out.plane_mut(0);
        let table_size = self.table.len();
        for n in 0..ns {
            let mult = self.table[self.index];
            for c in 0..channels {
                let v = read_f64(&src[0], n * channels + c) * mult;
                write_f64(dst, n * channels + c, v);
            }
            self.index += 1;
            if self.index >= table_size {
                self.index = 0;
            }
        }
        Ok(out)
    }
}

// ================================================================ adenorm

/// `type` unit constants of `af_adenorm.c`.
pub const ADENORM_DC: i32 = 0;
pub const ADENORM_AC: i32 = 1;
pub const ADENORM_SQ: i32 = 2;
pub const ADENORM_PS: i32 = 3;

/// `af_adenorm.c`: add an extremely low-level noise/offset to defeat
/// denormals (planar float/double).
pub struct ADenormFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `level` in dB (default -351, -451..-90).
    pub level_db: f64,
    /// `type` (default `dc`=0, 0..3).
    pub type_: i32,
    /// `s->level` = `exp(level_db / 20 * ln(10))`, recomputed per frame.
    pub level: f64,
    /// Total samples fed so far (`s->in_samples`), drives the ac/square/
    /// pulse patterns.
    pub in_samples: i64,
    configured: bool,
}

impl ADenormFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
            )],
            level_db: -351.0,
            type_: ADENORM_DC,
            level: 0.0,
            in_samples: 0,
            configured: false,
        };
        let types: &[(&str, i64)] = &[("dc", 0), ("ac", 1), ("square", 2), ("pulse", 3)];
        walk_opts(args, &["level", "type"], |key, val| {
            match key {
                "level" => f.level_db = parse_double_opt(val, -451.0, -90.0)?,
                "type" => f.type_ = parse_int_named(val, types, 0.0, 3.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO || (link.format != AV_SAMPLE_FMT_FLTP && link.format != AV_SAMPLE_FMT_DBLP)
        {
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for ADenormFilter {
    fn name(&self) -> &str {
        "adenorm"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_FLTP && frame.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src = snapshot_planes(&frame, channels);
        let (mut out, _in_place) = output_frame(frame, &p);
        // filter_frame: s->level = exp(s->level_db / 20. * M_LN10);
        self.level = (self.level_db / 20.0 * LN_10).exp();
        let n0 = self.in_samples;
        if out.format == AV_SAMPLE_FMT_FLTP {
            let dc = self.level as f32;
            for ch in 0..channels {
                let dst = out.plane_mut(ch);
                for n in 0..ns {
                    let s = read_f32(&src[ch], n);
                    let g = (n0 + n as i64) & 1 != 0;
                    let v = match self.type_ {
                        ADENORM_AC => s + dc * if g { -1.0 } else { 1.0 },
                        ADENORM_SQ => {
                            s + dc * if ((n0 + n as i64) >> 8) & 1 != 0 { -1.0 } else { 1.0 }
                        }
                        ADENORM_PS => {
                            s + dc * if (n0 + n as i64) & 255 != 0 { 0.0 } else { 1.0 }
                        }
                        _ => s + dc,
                    };
                    write_f32(dst, n, v);
                }
            }
        } else {
            let dc = self.level;
            for ch in 0..channels {
                let dst = out.plane_mut(ch);
                for n in 0..ns {
                    let s = read_f64(&src[ch], n);
                    let g = (n0 + n as i64) & 1 != 0;
                    let v = match self.type_ {
                        ADENORM_AC => s + dc * if g { -1.0 } else { 1.0 },
                        ADENORM_SQ => {
                            s + dc * if ((n0 + n as i64) >> 8) & 1 != 0 { -1.0 } else { 1.0 }
                        }
                        ADENORM_PS => {
                            s + dc * if (n0 + n as i64) & 255 != 0 { 0.0 } else { 1.0 }
                        }
                        _ => s + dc,
                    };
                    write_f64(dst, n, v);
                }
            }
        }
        self.in_samples += ns as i64;
        Ok(out)
    }
}

// ================================================================ aphaser

/// `af_aphaser.c`: phaser with a modulated delay line. Accepts every 8-bit
/// integer or float sample format (packed and planar).
pub struct APhaserFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `in_gain` (default 0.4, 0..1).
    pub in_gain: f64,
    /// `out_gain` (default 0.74, 0..1e9).
    pub out_gain: f64,
    /// `delay` in milliseconds (default 3, 0..5).
    pub delay: f64,
    /// `decay` (default 0.4, 0..0.99).
    pub decay: f64,
    /// `speed` (default 0.5, 0.1..2).
    pub speed: f64,
    /// `type` (default `triangular`=1, 0..1).
    pub type_: i32,
    /// `s->delay_buffer_length`.
    pub delay_buffer_length: usize,
    delay_buffer: Vec<f64>,
    /// `s->modulation_buffer_length`.
    pub modulation_buffer_length: usize,
    /// Generated `WAVE_SIN`/`WAVE_TRI` integer modulation table.
    pub modulation_buffer: Vec<i32>,
    delay_pos: i32,
    modulation_pos: i32,
    configured: bool,
}

/// C `MOD(a, b)` macro: `((a) >= (b)) ? (a) - (b) : (a)`.
fn c_mod(a: i32, b: i32) -> i32 {
    if a >= b {
        a - b
    } else {
        a
    }
}

impl APhaserFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let fmts = [
            AV_SAMPLE_FMT_DBL,
            AV_SAMPLE_FMT_DBLP,
            AV_SAMPLE_FMT_FLT,
            AV_SAMPLE_FMT_FLTP,
            AV_SAMPLE_FMT_S32,
            AV_SAMPLE_FMT_S32P,
            AV_SAMPLE_FMT_S16,
            AV_SAMPLE_FMT_S16P,
        ];
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &fmts)],
            out_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &fmts)],
            in_gain: 0.4,
            out_gain: 0.74,
            delay: 3.0,
            decay: 0.4,
            speed: 0.5,
            type_: WAVE_TRI,
            delay_buffer_length: 0,
            delay_buffer: Vec::new(),
            modulation_buffer_length: 0,
            modulation_buffer: Vec::new(),
            delay_pos: 0,
            modulation_pos: 0,
            configured: false,
        };
        let types: &[(&str, i64)] = &[("triangular", 1), ("t", 1), ("sinusoidal", 0), ("s", 0)];
        walk_opts(
            args,
            &["in_gain", "out_gain", "delay", "decay", "speed", "type"],
            |key, val| {
                match key {
                    "in_gain" => f.in_gain = parse_double_opt(val, 0.0, 1.0)?,
                    "out_gain" => f.out_gain = parse_double_opt(val, 0.0, 1e9)?,
                    "delay" => f.delay = parse_double_opt(val, 0.0, 5.0)?,
                    "decay" => f.decay = parse_double_opt(val, 0.0, 0.99)?,
                    "speed" => f.speed = parse_double_opt(val, 0.1, 2.0)?,
                    "type" => f.type_ = parse_int_named(val, types, 0.0, 1.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO || link.sample_rate <= 0 || link.channels <= 0 {
            return Err(EINVAL);
        }
        let channels = link.channels as usize;
        // config_output: delay_buffer_length = delay * 0.001 * sr + 0.5
        let len = (self.delay * 0.001 * f64::from(link.sample_rate) + 0.5) as i32;
        if len <= 0 {
            return Err(EINVAL);
        }
        self.delay_buffer_length = len as usize;
        self.delay_buffer = vec![0.0; self.delay_buffer_length * channels];
        self.modulation_buffer_length =
            (f64::from(link.sample_rate) / self.speed + 0.5) as i32 as usize;
        if self.modulation_buffer_length == 0 {
            return Err(EINVAL);
        }
        self.modulation_buffer = vec![0i32; self.modulation_buffer_length];
        generate_wave_table_s32(
            self.type_,
            &mut self.modulation_buffer,
            1.0,
            self.delay_buffer_length as f64,
            PI / 2.0,
        );
        self.delay_pos = 0;
        self.modulation_pos = 0;
        self.configured = true;
        Ok(())
    }

    /// Read one sample of `fmt` from a plane as a double.
    fn read_val(fmt: i32, s: &[u8], i: usize) -> f64 {
        match fmt {
            AV_SAMPLE_FMT_DBL | AV_SAMPLE_FMT_DBLP => read_f64(s, i),
            AV_SAMPLE_FMT_FLT | AV_SAMPLE_FMT_FLTP => f64::from(read_f32(s, i)),
            AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S16P => f64::from(read_i16(s, i)),
            _ => f64::from(read_i32(s, i)),
        }
    }

    /// The C `output` expression of each `PHASER*` instantiation, written
    /// back with the C conversion to the destination type.
    fn write_val(fmt: i32, s: &mut [u8], i: usize, v: f64, out_gain: f64) {
        match fmt {
            AV_SAMPLE_FMT_DBL | AV_SAMPLE_FMT_DBLP => write_f64(s, i, v * out_gain),
            AV_SAMPLE_FMT_FLT | AV_SAMPLE_FMT_FLTP => write_f32(s, i, (v * out_gain) as f32),
            AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S16P => {
                write_i16(s, i, av_clipd(v * out_gain, -32768.0, 32767.0) as i16);
            }
            _ => write_i32(
                s,
                i,
                av_clipd(v * out_gain, -2147483648.0, 2147483647.0) as i32,
            ),
        }
    }
}

impl FilterInstance for APhaserFilter {
    fn name(&self) -> &str {
        "aphaser"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        let fmt = frame.format;
        if !matches!(
            fmt,
            AV_SAMPLE_FMT_DBL
                | AV_SAMPLE_FMT_DBLP
                | AV_SAMPLE_FMT_FLT
                | AV_SAMPLE_FMT_FLTP
                | AV_SAMPLE_FMT_S32
                | AV_SAMPLE_FMT_S32P
                | AV_SAMPLE_FMT_S16
                | AV_SAMPLE_FMT_S16P
        ) {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels == 0 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let planar = fmt_planar(fmt);
        let src = snapshot_planes(&frame, planes_of(fmt, channels));
        let (mut out, _in_place) = output_frame(frame, &p);
        let len = self.delay_buffer_length;
        let modlen = self.modulation_buffer_length;
        let in_gain = self.in_gain;
        let decay = self.decay;
        let out_gain = self.out_gain;
        let mut delay_pos = self.delay_pos;
        let mut modulation_pos = self.modulation_pos;
        if planar {
            for ch in 0..channels {
                let base = ch * len;
                // PHASER_PLANAR: the positions are locals initialized from
                // the context inside the per-channel loop, so every channel
                // starts at the same place; the context keeps the values of
                // the last channel.
                delay_pos = self.delay_pos;
                modulation_pos = self.modulation_pos;
                for i in 0..ns {
                    let idx = c_mod(
                        delay_pos.wrapping_add(self.modulation_buffer[modulation_pos as usize]),
                        len as i32,
                    ) as usize;
                    let v = Self::read_val(fmt, &src[ch], i) * in_gain
                        + self.delay_buffer[base + idx] * decay;
                    modulation_pos = c_mod(modulation_pos + 1, modlen as i32);
                    delay_pos = c_mod(delay_pos + 1, len as i32);
                    self.delay_buffer[base + delay_pos as usize] = v;
                    let dst = out.plane_mut(ch);
                    Self::write_val(fmt, dst, i, v, out_gain);
                }
            }
        } else {
            for i in 0..ns {
                let pos = c_mod(
                    delay_pos.wrapping_add(self.modulation_buffer[modulation_pos as usize]),
                    len as i32,
                ) as usize
                    * channels;
                delay_pos = c_mod(delay_pos + 1, len as i32);
                let npos = delay_pos as usize * channels;
                for c in 0..channels {
                    let v = Self::read_val(fmt, &src[0], i * channels + c) * in_gain
                        + self.delay_buffer[pos + c] * decay;
                    self.delay_buffer[npos + c] = v;
                    let dst = out.plane_mut(0);
                    Self::write_val(fmt, dst, i * channels + c, v, out_gain);
                }
                modulation_pos = c_mod(modulation_pos + 1, modlen as i32);
            }
        }
        self.delay_pos = delay_pos;
        self.modulation_pos = modulation_pos;
        Ok(out)
    }
}

// ============================================================== apulsator

/// `mode` unit constants of `af_apulsator.c`.
pub const APULSATOR_SINE: i32 = 0;
pub const APULSATOR_TRIANGLE: i32 = 1;
pub const APULSATOR_SQUARE: i32 = 2;
pub const APULSATOR_SAWUP: i32 = 3;
pub const APULSATOR_SAWDOWN: i32 = 4;

/// `timing` unit constants of `af_apulsator.c`.
pub const APULSATOR_UNIT_BPM: i32 = 0;
pub const APULSATOR_UNIT_MS: i32 = 1;
pub const APULSATOR_UNIT_HZ: i32 = 2;

/// `SimpleLFO` of `af_apulsator.c`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimpleLfo {
    pub phase: f64,
    pub freq: f64,
    pub offset: f64,
    pub amount: f64,
    pub pwidth: f64,
    pub mode: i32,
    pub srate: i32,
}

impl SimpleLfo {
    /// `lfo_advance()`: `phase = fabs(phase + count * freq / srate)`, wrapped
    /// into [0, 1) with `fmod` once it reaches 1.
    pub fn advance(&mut self, count: u32) {
        self.phase = (self.phase + f64::from(count) * self.freq / f64::from(self.srate)).abs();
        if self.phase >= 1.0 {
            self.phase %= 1.0;
        }
    }

    /// `lfo_get_value()`: one LFO sample scaled by `amount`.
    pub fn get_value(&self) -> f64 {
        let mut phs = f64::min(
            100.0,
            self.phase / f64::min(1.99, f64::max(0.01, self.pwidth)) + self.offset,
        );
        if phs > 1.0 {
            phs %= 1.0;
        }
        let val = match self.mode {
            APULSATOR_SINE => (phs * 2.0 * PI).sin(),
            APULSATOR_TRIANGLE => {
                if phs > 0.75 {
                    (phs - 0.75) * 4.0 - 1.0
                } else if phs > 0.25 {
                    -4.0 * phs + 2.0
                } else {
                    phs * 4.0
                }
            }
            APULSATOR_SQUARE => {
                if phs < 0.5 {
                    -1.0
                } else {
                    1.0
                }
            }
            APULSATOR_SAWUP => phs * 2.0 - 1.0,
            _ => 1.0 - phs * 2.0,
        };
        val * self.amount
    }
}

/// `af_apulsator.c`: stereo autopan/pulsator (packed double, stereo only).
pub struct APulsatorFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `level_in` (default 1, 0.015625..64).
    pub level_in: f64,
    /// `level_out` (default 1, 0.015625..64).
    pub level_out: f64,
    /// `mode` (default `sine`=0, 0..4).
    pub mode: i32,
    /// `amount` (default 1, 0..1).
    pub amount: f64,
    /// `offset_l` (default 0, 0..1).
    pub offset_l: f64,
    /// `offset_r` (default 0.5, 0..1).
    pub offset_r: f64,
    /// `width` (default 1, 0..2).
    pub pwidth: f64,
    /// `timing` (default `hz`=2, 0..2).
    pub timing: i32,
    /// `bpm` (default 120, 30..300).
    pub bpm: f64,
    /// `ms` (default 500, 10..2000).
    pub ms: i32,
    /// `hz` (default 2, 0.01..100).
    pub hertz: f64,
    /// Left/right LFOs.
    pub lfo_l: SimpleLfo,
    pub lfo_r: SimpleLfo,
    configured: bool,
}

impl APulsatorFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_DBL])],
            out_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_DBL])],
            level_in: 1.0,
            level_out: 1.0,
            mode: APULSATOR_SINE,
            amount: 1.0,
            offset_l: 0.0,
            offset_r: 0.5,
            pwidth: 1.0,
            timing: APULSATOR_UNIT_HZ,
            bpm: 120.0,
            ms: 500,
            hertz: 2.0,
            lfo_l: SimpleLfo::default(),
            lfo_r: SimpleLfo::default(),
            configured: false,
        };
        let modes: &[(&str, i64)] = &[
            ("sine", 0),
            ("triangle", 1),
            ("square", 2),
            ("sawup", 3),
            ("sawdown", 4),
        ];
        let timings: &[(&str, i64)] = &[("bpm", 0), ("ms", 1), ("hz", 2)];
        walk_opts(
            args,
            &[
                "level_in", "level_out", "mode", "amount", "offset_l", "offset_r", "width",
                "timing", "bpm", "ms", "hz",
            ],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.015625, 64.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.015625, 64.0)?,
                    "mode" => f.mode = parse_int_named(val, modes, 0.0, 4.0)? as i32,
                    "amount" => f.amount = parse_double_opt(val, 0.0, 1.0)?,
                    "offset_l" => f.offset_l = parse_double_opt(val, 0.0, 1.0)?,
                    "offset_r" => f.offset_r = parse_double_opt(val, 0.0, 1.0)?,
                    "width" => f.pwidth = parse_double_opt(val, 0.0, 2.0)?,
                    "timing" => f.timing = parse_int_named(val, timings, 0.0, 2.0)? as i32,
                    "bpm" => f.bpm = parse_double_opt(val, 30.0, 300.0)?,
                    "ms" => f.ms = parse_int_opt(val, 10.0, 2000.0)? as i32,
                    "hz" => f.hertz = parse_double_opt(val, 0.01, 100.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        // config_input: freq from the selected timing unit.
        let freq = match self.timing {
            APULSATOR_UNIT_BPM => self.bpm / 60.0,
            APULSATOR_UNIT_MS => 1.0 / (f64::from(self.ms) / 1000.0),
            _ => self.hertz,
        };
        for lfo in [&mut self.lfo_l, &mut self.lfo_r] {
            lfo.freq = freq;
            lfo.mode = self.mode;
            lfo.srate = link.sample_rate;
            lfo.amount = self.amount;
            lfo.pwidth = self.pwidth;
        }
        self.lfo_l.offset = self.offset_l;
        self.lfo_r.offset = self.offset_r;
        self.configured = true;
        Ok(())
    }
}

fn stereo_pad(formats: &[i32]) -> FilterPad {
    let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, formats);
    p.channel_counts = vec![2];
    p
}

impl FilterInstance for APulsatorFilter {
    fn name(&self) -> &str {
        "apulsator"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_DBL {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src = snapshot_planes(&frame, 1);
        let (mut out, _in_place) = output_frame(frame, &p);
        let dst = out.plane_mut(0);
        let level_out = self.level_out;
        let level_in = self.level_in;
        let amount = self.amount;
        for n in 0..ns {
            let in_l = read_f64(&src[0], n * 2) * level_in;
            let in_r = read_f64(&src[0], n * 2 + 1) * level_in;
            let mut proc_l = in_l;
            let mut proc_r = in_r;
            proc_l *= self.lfo_l.get_value() * 0.5 + amount / 2.0;
            proc_r *= self.lfo_r.get_value() * 0.5 + amount / 2.0;
            let mut out_l = proc_l + in_l * (1.0 - amount);
            let mut out_r = proc_r + in_r * (1.0 - amount);
            out_l *= level_out;
            out_r *= level_out;
            write_f64(dst, n * 2, out_l);
            write_f64(dst, n * 2 + 1, out_r);
            self.lfo_l.advance(1);
            self.lfo_r.advance(1);
        }
        Ok(out)
    }
}

// ============================================================ volumedetect

/// `MAX_DB` of `af_volumedetect.c`.
pub const VOLUMEDETECT_MAX_DB: usize = 91;

/// `af_volumedetect.c`: metadata-only volume statistics.
///
/// The histogram has 0x10001 entries: `histogram[0x8000 + i]` counts the
/// samples at PCM value `i` (the extra element is there for symmetry).
pub struct VolumeDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Per-PCM-value sample counts (`uint64_t histogram[0x10001]`).
    pub histogram: Vec<u64>,
    configured: bool,
}

/// `logdb()`: dB of a squared amplitude.
fn logdb(v: u64) -> f64 {
    if v == 0 {
        return VOLUMEDETECT_MAX_DB as f64;
    }
    let d = v as f64 / (0x8000u64 * 0x8000u64) as f64;
    -d.log10() * 10.0
}

impl VolumeDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P],
            )],
            histogram: vec![0u64; 0x10001],
            configured: false,
        };
        walk_opts(args, &[], |_key, _val| Err(EINVAL))?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }

    /// `print_stats()` of `af_volumedetect.c`: the INFO lines emitted at
    /// `uninit`, in order.
    pub fn log_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut nb_samples: u64 = 0;
        for i in 0..0x10000 {
            nb_samples = nb_samples.wrapping_add(self.histogram[i]);
        }
        out.push(format!("n_samples: {}", nb_samples as i64));
        if nb_samples == 0 {
            return out;
        }
        // shift = av_log2(nb_samples >> 33);
        let shift = av_log2_u64(nb_samples >> 33) as u32;
        let mut nb_samples_shift: u64 = 0;
        let mut power: u64 = 0;
        for i in 0..0x10000 {
            let h = self.histogram[i] >> shift;
            nb_samples_shift = nb_samples_shift.wrapping_add(h);
            let d = i as i64 - 0x8000;
            power = power.wrapping_add((d * d) as u64 * h);
        }
        if nb_samples_shift == 0 {
            return out;
        }
        power = (power.wrapping_add(nb_samples_shift / 2)) / nb_samples_shift;
        out.push(format!("mean_volume: {:.1} dB", -logdb(power)));
        let mut max_volume: i32 = 0x8000;
        while max_volume > 0
            && self.histogram[0x8000 + max_volume as usize] == 0
            && self.histogram[0x8000 - max_volume as usize] == 0
        {
            max_volume -= 1;
        }
        out.push(format!(
            "max_volume: {:.1} dB",
            -logdb((max_volume as u64) * (max_volume as u64))
        ));
        let mut histdb = [0u64; VOLUMEDETECT_MAX_DB + 1];
        for i in 0..0x10000 {
            let d = i as i64 - 0x8000;
            let idx = logdb((d * d) as u64) as usize;
            histdb[idx] = histdb[idx].wrapping_add(self.histogram[i]);
        }
        let mut i = 0usize;
        while i <= VOLUMEDETECT_MAX_DB && histdb[i] == 0 {
            i += 1;
        }
        let mut sum: u64 = 0;
        while i <= VOLUMEDETECT_MAX_DB && sum < nb_samples / 1000 {
            out.push(format!("histogram_{}db: {}", i, histdb[i] as i64));
            sum = sum.wrapping_add(histdb[i]);
            i += 1;
        }
        out
    }
}

impl FilterInstance for VolumeDetectFilter {
    fn name(&self) -> &str {
        "volumedetect"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_S16 && frame.format != AV_SAMPLE_FMT_S16P {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        let ns = frame.nb_samples.max(0) as usize;
        if fmt_planar(frame.format) {
            for ch in 0..channels {
                let pl = frame.plane(ch);
                for i in 0..ns {
                    let v = i32::from(read_i16(pl, i)) + 0x8000;
                    self.histogram[v as usize] += 1;
                }
            }
        } else {
            let pl = frame.plane(0);
            let total = ns * channels;
            for i in 0..total {
                let v = i32::from(read_i16(pl, i)) + 0x8000;
                self.histogram[v as usize] += 1;
            }
        }
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16;

    #[test]
    fn option_defaults() {
        let f = TremoloFilter::parse("").unwrap();
        assert_eq!(f.freq, 5.0);
        assert_eq!(f.depth, 0.5);

        let f = ADenormFilter::parse("").unwrap();
        assert_eq!(f.level_db, -351.0);
        assert_eq!(f.type_, ADENORM_DC);

        let f = APhaserFilter::parse("").unwrap();
        assert_eq!(f.in_gain, 0.4);
        assert_eq!(f.out_gain, 0.74);
        assert_eq!(f.delay, 3.0);
        assert_eq!(f.decay, 0.4);
        assert_eq!(f.speed, 0.5);
        assert_eq!(f.type_, WAVE_TRI);

        let f = APulsatorFilter::parse("").unwrap();
        assert_eq!(f.level_in, 1.0);
        assert_eq!(f.level_out, 1.0);
        assert_eq!(f.mode, APULSATOR_SINE);
        assert_eq!(f.amount, 1.0);
        assert_eq!(f.offset_l, 0.0);
        assert_eq!(f.offset_r, 0.5);
        assert_eq!(f.pwidth, 1.0);
        assert_eq!(f.timing, APULSATOR_UNIT_HZ);
        assert_eq!(f.bpm, 120.0);
        assert_eq!(f.ms, 500);
        assert_eq!(f.hertz, 2.0);

        let _ = VolumeDetectFilter::parse("").unwrap();
    }

    #[test]
    fn option_ranges() {
        assert!(TremoloFilter::parse("f=0.1").is_ok());
        assert!(TremoloFilter::parse("f=0.09").is_err());
        assert!(TremoloFilter::parse("f=20000").is_ok());
        assert!(TremoloFilter::parse("f=20001").is_err());
        assert!(TremoloFilter::parse("d=1").is_ok());
        assert!(TremoloFilter::parse("d=1.1").is_err());

        assert!(ADenormFilter::parse("level=-451").is_ok());
        assert!(ADenormFilter::parse("level=-452").is_err());
        assert!(ADenormFilter::parse("level=-90").is_ok());
        assert!(ADenormFilter::parse("level=-89").is_err());
        assert!(ADenormFilter::parse("type=4").is_err());

        assert!(APhaserFilter::parse("delay=0").is_ok());
        assert!(APhaserFilter::parse("delay=5").is_ok());
        assert!(APhaserFilter::parse("delay=5.1").is_err());
        assert!(APhaserFilter::parse("decay=0.99").is_ok());
        assert!(APhaserFilter::parse("decay=1").is_err());
        assert!(APhaserFilter::parse("speed=0.1").is_ok());
        assert!(APhaserFilter::parse("speed=2").is_ok());
        assert!(APhaserFilter::parse("speed=2.1").is_err());
        assert!(APhaserFilter::parse("out_gain=1e9").is_ok());
        assert!(APhaserFilter::parse("in_gain=1.1").is_err());

        assert!(APulsatorFilter::parse("bpm=30").is_ok());
        assert!(APulsatorFilter::parse("bpm=29").is_err());
        assert!(APulsatorFilter::parse("ms=10").is_ok());
        assert!(APulsatorFilter::parse("ms=9").is_err());
        assert!(APulsatorFilter::parse("hz=0.01").is_ok());
        assert!(APulsatorFilter::parse("hz=100").is_ok());
        assert!(APulsatorFilter::parse("amount=1").is_ok());
        assert!(APulsatorFilter::parse("amount=1.1").is_err());

        assert!(VolumeDetectFilter::parse("anything").is_err());
    }

    #[test]
    fn named_constants() {
        assert_eq!(
            ADenormFilter::parse("type=ac").unwrap().type_,
            ADENORM_AC
        );
        assert_eq!(
            ADenormFilter::parse("type=square").unwrap().type_,
            ADENORM_SQ
        );
        assert_eq!(
            ADenormFilter::parse("type=pulse").unwrap().type_,
            ADENORM_PS
        );
        assert_eq!(
            APhaserFilter::parse("type=sinusoidal").unwrap().type_,
            WAVE_SIN
        );
        assert_eq!(APhaserFilter::parse("type=s").unwrap().type_, WAVE_SIN);
        assert_eq!(
            APulsatorFilter::parse("mode=triangle").unwrap().mode,
            APULSATOR_TRIANGLE
        );
        assert_eq!(
            APulsatorFilter::parse("mode=sawdown").unwrap().mode,
            APULSATOR_SAWDOWN
        );
        assert_eq!(
            APulsatorFilter::parse("timing=bpm").unwrap().timing,
            APULSATOR_UNIT_BPM
        );
        assert_eq!(
            APulsatorFilter::parse("timing=ms").unwrap().timing,
            APULSATOR_UNIT_MS
        );
    }

    #[test]
    fn positional_args() {
        let f = TremoloFilter::parse("13:0.75").unwrap();
        assert_eq!(f.freq, 13.0);
        assert_eq!(f.depth, 0.75);
        let f = ADenormFilter::parse("-300:2").unwrap();
        assert_eq!(f.level_db, -300.0);
        assert_eq!(f.type_, ADENORM_SQ);
        let f = APhaserFilter::parse("0.2:0.5:2:0.3:1:s").unwrap();
        assert_eq!(f.in_gain, 0.2);
        assert_eq!(f.out_gain, 0.5);
        assert_eq!(f.delay, 2.0);
        assert_eq!(f.decay, 0.3);
        assert_eq!(f.speed, 1.0);
        assert_eq!(f.type_, WAVE_SIN);
        let f = APulsatorFilter::parse("1:2:3:0.3:0.2:0.9:1.5:1:100:10:0.3").unwrap();
        assert_eq!(f.level_in, 1.0);
        assert_eq!(f.level_out, 2.0);
        assert_eq!(f.mode, APULSATOR_SAWUP);
        assert_eq!(f.amount, 0.3);
        assert_eq!(f.offset_l, 0.2);
        assert_eq!(f.offset_r, 0.9);
        assert_eq!(f.pwidth, 1.5);
        assert_eq!(f.timing, APULSATOR_UNIT_MS);
        assert_eq!(f.bpm, 100.0);
        assert_eq!(f.ms, 10);
        assert_eq!(f.hertz, 0.3);
    }

    #[test]
    fn wave_table_generation() {
        // Tri table of size 4 with no phase offset: the C switch yields
        // 0.5, 1.0, 0.5, 0.0 in [0, 1] before the +0.5 integer rounding.
        let mut tab = [0i32; 4];
        generate_wave_table_s32(WAVE_TRI, &mut tab, 0.0, 1.0, 0.0);
        assert_eq!(tab, [1, 1, 1, 0]);
        // Sine table is symmetric around the phase offset.
        let mut tab = [0i32; 8];
        generate_wave_table_s32(WAVE_SIN, &mut tab, 0.0, 8.0, 0.0);
        assert_eq!(tab[0], 4);
        assert_eq!(tab[2], 8);
        assert_eq!(tab[6], 0);
    }

    #[test]
    fn av_clipd_matches_c() {
        assert_eq!(av_clipd(f64::NAN, -1.0, 1.0), -1.0);
        assert_eq!(av_clipd(2.0, -1.0, 1.0), 1.0);
        assert_eq!(av_clipd(-2.0, -1.0, 1.0), -1.0);
        assert_eq!(av_clipd(0.5, -1.0, 1.0), 0.5);
    }

    #[test]
    fn lfo_shapes() {
        let mut lfo = SimpleLfo {
            phase: 0.0,
            freq: 1.0,
            offset: 0.0,
            amount: 1.0,
            pwidth: 1.0,
            mode: APULSATOR_SINE,
            srate: 4,
        };
        assert_eq!(lfo.get_value(), 0.0);
        lfo.advance(1);
        assert_eq!(lfo.phase, 0.25);
        assert_eq!(lfo.get_value(), 1.0);
        lfo.advance(3);
        assert_eq!(lfo.phase, 0.0);
        lfo.mode = APULSATOR_SQUARE;
        assert_eq!(lfo.get_value(), -1.0);
        lfo.phase = 0.5;
        assert_eq!(lfo.get_value(), 1.0);
    }

    #[test]
    fn volumedetect_stats() {
        let mut f = VolumeDetectFilter::parse("").unwrap();
        let link = audio_link(AV_SAMPLE_FMT_S16);
        // Two samples: 0 and -32768.
        let mut fr = AVFrame::new();
        fr.format = AV_SAMPLE_FMT_S16;
        fr.channels = 2;
        fr.channel_layout = 3;
        fr.sample_rate = 44100;
        fr.time_base = AVRational::new(1, 44100);
        fr.nb_samples = 1;
        let buf = 0i16.to_le_bytes().into_iter().chain((-32768i16).to_le_bytes()).collect::<Vec<u8>>();
        fr.linesize[0] = buf.len() as i32;
        fr.buf[0] = Some(AVBuffer::from_bytes(&buf));
        let out = f.filter_frame(&link, fr).unwrap();
        assert_eq!(out.plane(0), &buf[..]);
        assert_eq!(f.histogram[0x8000], 1);
        assert_eq!(f.histogram[0], 1);
        let lines = f.log_lines();
        assert_eq!(lines[0], "n_samples: 2");
        assert!(lines[1].starts_with("mean_volume: "));
        assert!(lines[2].starts_with("max_volume: "));
        // No samples at all: only the count is printed.
        let g = VolumeDetectFilter::parse("").unwrap();
        assert_eq!(g.log_lines(), vec!["n_samples: 0".to_string()]);
    }

    fn audio_link(fmt: i32) -> Link {
        let mut l = Link::new(MEDIA_AUDIO);
        l.format = fmt;
        l.channels = 2;
        l.sample_rate = 44100;
        l.channel_layout = 3;
        l.time_base = AVRational::new(1, 44100);
        l
    }

    #[test]
    fn names_and_pads() {
        let filters: [Box<dyn FilterInstance>; 5] = [
            TremoloFilter::parse("").unwrap(),
            ADenormFilter::parse("").unwrap(),
            APhaserFilter::parse("").unwrap(),
            APulsatorFilter::parse("").unwrap(),
            VolumeDetectFilter::parse("").unwrap(),
        ];
        let names = ["tremolo", "adenorm", "aphaser", "apulsator", "volumedetect"];
        for (f, name) in filters.iter().zip(names) {
            assert_eq!(f.name(), name);
            assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
            assert_eq!(f.outputs()[0].media_type, MEDIA_AUDIO);
        }
        assert_eq!(filters[0].inputs()[0].formats, vec![AV_SAMPLE_FMT_DBL]);
        assert_eq!(
            filters[1].inputs()[0].formats,
            vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP]
        );
        assert_eq!(filters[2].inputs()[0].formats.len(), 8);
        assert_eq!(filters[3].inputs()[0].formats, vec![AV_SAMPLE_FMT_DBL]);
        assert_eq!(filters[3].inputs()[0].channel_counts, vec![2]);
        assert_eq!(
            filters[4].inputs()[0].formats,
            vec![AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P]
        );
    }

    #[test]
    fn wrong_format_rejected() {
        let link = audio_link(AV_SAMPLE_FMT_S16);
        let mut fr = AVFrame::new();
        fr.format = AV_SAMPLE_FMT_S16;
        fr.channels = 2;
        fr.nb_samples = 1;
        let mut f = TremoloFilter::parse("").unwrap();
        assert_eq!(f.filter_frame(&link, fr).err(), Some(-22));
        let mut f = VolumeDetectFilter::parse("").unwrap();
        let fr = AVFrame::new();
        assert_eq!(f.filter_frame(&link, fr).err(), Some(-22));
    }
}
