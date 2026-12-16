//! Filter batch 7: adelay, apad, areverse, atrim, asetrate (wave-57d).
//!
//! Clean-room ports of:
//!
//! * `adelay`  — libavfilter/af_adelay.c (per-channel circular delay line,
//!   minimum-delay padding, EOF tail)
//! * `apad`    — libavfilter/af_apad.c (silence padding at EOF)
//! * `areverse`— libavfilter/f_reverse.c (CONFIG_AREVERSE_FILTER part;
//!   buffers the whole stream, replays frames in reverse at EOF)
//! * `atrim`   — libavfilter/trim.c (CONFIG_ATRIM_FILTER part; sample-exact
//!   trimming with pts rebasing)
//! * `asetrate`— libavfilter/af_asetrate.c (sample-rate override, optional
//!   pts rescale when the input time base is not 1/sample_rate)
//!
//! # Model
//!
//! The C filters are `activate()` pull-model filters, several of which emit
//! zero or many frames per consumed input frame. The `FilterInstance` trait
//! in this crate is a one-frame-in/one-frame-out push model, so each filter
//! here additionally implements [`StreamFilter`], an exact mirror of the C
//! output sequence (`push_frame` per input frame, `flush` at EOF). The
//! oracle tests drive `StreamFilter` and compare frame sizes/pts against
//! `ashowinfo` output from ffmpeg 9.1.
//!
//! The `FilterInstance` implementation is the push-model projection:
//! `push_frame` + `flush` results are concatenated into one frame (empty
//! frames when nothing comes out). That preserves the sample stream but not
//! the multi-frame boundaries; use [`StreamFilter`] when frame granularity
//! matters.
//!
//! # Documented limits
//!
//! * adelay accepts packed formats too (upstream only negotiates planar
//!   formats; the CLI inserts a converter). Sample results are identical.
//! * `apad` with no length option pads forever, like C. `flush` takes an
//!   output-frame limit; the trait drains a single frame per empty input.
//! * `asetrate`'s "Time base is inaccurate" warning is not logged (no log
//!   infrastructure here); the pts rescale decision is identical.
//! * areverse with `AV_NOPTS_VALUE` input pts follows C's wrapping i64
//!   arithmetic; tests use real timestamps.
//! * adelay's runtime `delays` command (`process_command`) is not ported:
//!   this crate has no runtime-command infrastructure.
//! * The crate-wide factory in `filters.rs` does not dispatch to this batch
//!   (out of this module's write scope); use [`create_filter`] here or the
//!   concrete types. Sample formats s32/s64 go through the same generic
//!   byte-width paths but are only oracle-covered for s16/u8/flt/fltp/dblp.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::mathematics::{av_rescale, av_rescale_q};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AV_NOPTS_VALUE, AVBuffer, AVFrame, AVRational};

const EINVAL: i32 = -22;
const INT64_MAX: i64 = i64::MAX;
const AV_TIME_BASE: i64 = 1_000_000;
const CHUNK: i64 = 2048; // adelay activate() padding/tail chunk

// ------------------------------------------------------------------ args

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

/// `key=value` with an identifier key (`is_key_char`: alnum, '-', '_', '/',
/// '.'), split on the first '=' outside quotes.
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
                        .next()
                        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                    && key.chars().all(|c| {
                        c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '/' || c == '.'
                    });
                if valid {
                    return Some((key.to_string(), strip_quotes(&seg[i + 1..])));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn parse_i64(s: &str) -> Result<i64, i32> {
    strip_quotes(s).trim().parse::<i64>().map_err(|_| EINVAL)
}

fn parse_i32(s: &str) -> Result<i32, i32> {
    strip_quotes(s).trim().parse::<i32>().map_err(|_| EINVAL)
}

/// AV_OPT_TYPE_BOOL string parsing (`true`/`false` words or 0/1).
fn parse_bool(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    match t.to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" => Ok(true),
        "false" | "no" | "off" => Ok(false),
        _ => match parse_i64(t)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(EINVAL),
        },
    }
}

/// Walk `args` segment by segment. Bare segments consume `positional` in
/// AVOption declaration order (aliases sharing an offset are not repeated in
/// `positional`, matching ff_filter_opt_parse). Like C, once a named option
/// appears, no further positional value is accepted.
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    let mut named_seen = false;
    let mut segs = split_segments(args.trim());
    if segs.last().is_some_and(|s| s.is_empty()) {
        // a trailing separator produces no extra token in av_opt_get_key_value
        segs.pop();
    }
    for seg in segs {
        let (key, val) = match segment_kv(&seg) {
            Some((k, v)) => {
                named_seen = true;
                (k, v)
            }
            None => {
                if named_seen {
                    return Err(EINVAL);
                }
                let k = *positional.get(pos).ok_or(EINVAL)?;
                pos += 1;
                (k.to_string(), strip_quotes(&seg))
            }
        };
        set(&key, &val)?;
    }
    Ok(())
}

/// `sscanf("%lf")`: longest numeric prefix of the token.
fn sscanf_double(tok: &str) -> Option<f64> {
    let t = tok.trim_start();
    for end in (1..=t.len()).rev() {
        if !t.is_char_boundary(end) {
            continue;
        }
        if let Ok(v) = t[..end].parse::<f64>() {
            return Some(v);
        }
    }
    None
}

/// `strtoll`-style leading integer (optional sign, digits).
fn parse_leading_i64(tok: &str) -> Option<(i64, &str)> {
    let b = tok.as_bytes();
    let mut i = 0usize;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let d0 = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == d0 {
        return None;
    }
    tok[..i].parse::<i64>().ok().map(|v| (v, &tok[i..]))
}

/// `strtok` on a delimiter: skip runs of delimiters.
fn strtok_items<'a>(s: &'a str, delim: char) -> Vec<&'a str> {
    s.split(delim).filter(|t| !t.is_empty()).collect()
}

/// `av_parse_time(..., duration=1)` subset: [-]HH:MM:SS / MM:SS / S+ with an
/// optional `.fraction` and a `ms`/`us`/`s` suffix. Returns microseconds.
fn parse_time_us(s: &str) -> Result<i64, i32> {
    let mut p = s.trim();
    let mut negative = false;
    if let Some(rest) = p.strip_prefix('-') {
        negative = true;
        p = rest;
    }
    let (t, mut q);
    if let Some((secs, rest)) = parse_clock(p, 3) {
        t = secs;
        q = rest;
    } else if let Some((secs, rest)) = parse_clock(p, 2) {
        t = secs;
        q = rest;
    } else {
        let (v, rest) = parse_leading_i64(p).ok_or(EINVAL)?;
        t = v;
        q = rest;
    }
    let mut microseconds: i64 = 0;
    if let Some(rest) = q.strip_prefix('.') {
        q = rest;
        let mut n: i64 = 100_000;
        while n >= 1 {
            match q.as_bytes().first() {
                Some(c) if c.is_ascii_digit() => {
                    microseconds += n * ((c - b'0') as i64);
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
    let mut suffix: i64 = AV_TIME_BASE;
    if let Some(rest) = q.strip_prefix("ms") {
        suffix = 1000;
        microseconds /= 1000;
        q = rest;
    } else if let Some(rest) = q.strip_prefix("us") {
        suffix = 1;
        microseconds = 0;
        q = rest;
    } else if let Some(rest) = q.strip_prefix('s') {
        q = rest;
    }
    if !q.is_empty() {
        return Err(EINVAL);
    }
    let t = t.checked_mul(suffix).ok_or(EINVAL)?;
    let t = t.checked_add(microseconds).ok_or(EINVAL)?;
    Ok(if negative { -t } else { t })
}

/// Parse `n` colon-separated clock fields (HH:MM:SS or MM:SS) into seconds.
fn parse_clock(s: &str, nparts: usize) -> Option<(i64, &str)> {
    let mut rest = s;
    let mut parts = [0i64; 3];
    for i in 0..nparts {
        let mut digits = 0usize;
        let mut val = 0i64;
        while let Some(c) = rest.as_bytes().first() {
            if !c.is_ascii_digit() || digits >= 2 {
                break;
            }
            val = val * 10 + (c - b'0') as i64;
            digits += 1;
            rest = &rest[1..];
        }
        if digits == 0 {
            return None;
        }
        parts[i] = val;
        if i + 1 < nparts {
            rest = rest.strip_prefix(':')?;
        }
    }
    let secs = match nparts {
        3 => parts[0] * 3600 + parts[1] * 60 + parts[2],
        _ => parts[0] * 60 + parts[1],
    };
    Some((secs, rest))
}

// --------------------------------------------------------------- audio

fn bps_of(fmt: i32) -> usize {
    av_get_bytes_per_sample(fmt).max(0) as usize
}

fn planar(fmt: i32) -> bool {
    av_sample_fmt_is_planar(fmt)
}

/// Allocate an audio frame with `ns` samples per channel, same layout/format
/// as `src`; pts/duration are left at their defaults for the caller to set.
fn alloc_audio(src: &AVFrame, ns: usize, channels: usize, fmt: i32) -> AVFrame {
    let bps = bps_of(fmt);
    let mut out = AVFrame::new();
    out.format = fmt;
    out.channels = channels as i32;
    out.channel_layout = src.channel_layout;
    out.sample_rate = src.sample_rate;
    out.time_base = src.time_base;
    out.nb_samples = ns as i32;
    if planar(fmt) {
        for ch in 0..channels.min(8) {
            let buf = vec![0u8; ns * bps];
            out.linesize[ch] = buf.len() as i32;
            out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
        }
    } else {
        let buf = vec![0u8; ns * channels * bps];
        out.linesize[0] = buf.len() as i32;
        out.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    out
}

/// `av_samples_set_silence` on a whole frame we own.
fn set_silence(f: &mut AVFrame, channels: usize) {
    let fmt = f.format;
    let fill = av_samples_silence_fill(fmt);
    let bps = bps_of(fmt);
    let n = f.nb_samples.max(0) as usize;
    let planes = if planar(fmt) { channels } else { 1 };
    for p in 0..planes.min(8) {
        let data = f.plane_mut(p);
        let len = if planar(fmt) {
            n * bps
        } else {
            n * channels * bps
        };
        let len = len.min(data.len());
        for b in data[..len].iter_mut() {
            *b = fill;
        }
    }
}

/// `av_frame_copy_props` subset for audio frames.
fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.pkt_duration = src.pkt_duration;
    dst.time_base = src.time_base;
    dst.flags = src.flags;
    dst.channel_layout = src.channel_layout;
    dst.sample_rate = src.sample_rate;
    dst.channels = src.channels;
    dst.format = src.format;
}

/// `av_samples_copy(dst, src, dst_off, src_off, n, channels, fmt)`.
fn copy_samples(
    dst: &mut AVFrame,
    src: &AVFrame,
    dst_off: usize,
    src_off: usize,
    n: usize,
    channels: usize,
) {
    let fmt = src.format;
    let bps = bps_of(fmt);
    if n == 0 || bps == 0 {
        return;
    }
    if planar(fmt) {
        for ch in 0..channels.min(8) {
            let s = src.plane(ch);
            let so = src_off * bps;
            let d = dst.plane_mut(ch);
            let dof = dst_off * bps;
            let len = n * bps;
            if so + len <= s.len() && dof + len <= d.len() {
                d[dof..dof + len].copy_from_slice(&s[so..so + len]);
            }
        }
    } else {
        let s = src.plane(0);
        let so = src_off * channels * bps;
        let len = n * channels * bps;
        let d = dst.plane_mut(0);
        let dof = dst_off * channels * bps;
        if so + len <= s.len() && dof + len <= d.len() {
            d[dof..dof + len].copy_from_slice(&s[so..so + len]);
        }
    }
}

/// Concatenate same-format audio frames into one (trait projection).
fn concat_audio(frames: Vec<AVFrame>, fallback: &AVFrame, channels: usize) -> AVFrame {
    if frames.is_empty() {
        let mut e = alloc_audio(fallback, 0, channels, fallback.format);
        e.pts = fallback.pts;
        return e;
    }
    if frames.len() == 1 {
        return frames.into_iter().next().unwrap();
    }
    let total: usize = frames.iter().map(|f| f.nb_samples.max(0) as usize).sum();
    let fmt = frames[0].format;
    let mut out = alloc_audio(&frames[0], total, channels, fmt);
    let mut off = 0usize;
    for fr in &frames {
        let n = fr.nb_samples.max(0) as usize;
        copy_samples(&mut out, fr, off, 0, n, channels);
        off += n;
    }
    out.pts = frames[0].pts;
    out.pkt_duration = frames[0].pkt_duration;
    out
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

fn rate_of(f: &AVFrame, link: &Link) -> i32 {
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

// ------------------------------------------------------------ stream api

/// Exact-mirror streaming API: `push_frame` per input frame, `flush` at EOF.
pub trait StreamFilter {
    /// Consume one input frame, returning the frames the C filter would emit
    /// from it (in order).
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32>;
    /// EOF: return at most `limit` frames (`usize::MAX` = until the filter is
    /// drained). Unbounded `apad` configurations need a finite limit.
    fn flush(&mut self, link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32>;
}

/// Feed a whole stream through a [`StreamFilter`] and flush at EOF.
pub fn run_stream<F: StreamFilter + ?Sized>(
    f: &mut F,
    link: &Link,
    input: Vec<AVFrame>,
    eof_limit: usize,
) -> Result<Vec<AVFrame>, i32> {
    let mut out = Vec::new();
    for fr in input {
        out.extend(f.push_frame(link, fr)?);
    }
    out.extend(f.flush(link, eof_limit)?);
    Ok(out)
}

// ---------------------------------------------------------------- adelay

#[derive(Clone, Default)]
struct ChanDelay {
    delay: i64,
    delay_index: usize,
    index: usize,
    samples: Vec<u8>,
}

/// `af_adelay.c`. Options: `delays` (string, default unset) and `all`
/// (bool, default 0).
pub struct AdelayFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub all: bool,
    pub delays: Option<String>,
    chandelay: Vec<ChanDelay>,
    padding: i64,
    max_delay: i64,
    offset: i64,
    next_pts: i64,
    pad_left: i64,
    tail_left: i64,
    rate: i32,
    channels: usize,
    format: i32,
    time_base: AVRational,
    configured_for: Option<(i32, usize)>,
}

impl AdelayFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            all: false,
            delays: None,
            chandelay: Vec::new(),
            padding: 0,
            max_delay: 0,
            offset: 0,
            next_pts: AV_NOPTS_VALUE,
            pad_left: 0,
            tail_left: 0,
            rate: 0,
            channels: 0,
            format: -1,
            time_base: AVRational::new(0, 1),
            configured_for: None,
        };
        walk_opts(args, &["delays", "all"], |key, val| {
            match key {
                "delays" => f.delays = Some(val.to_string()),
                "all" => f.all = parse_bool(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }

    fn setup(&mut self) -> Result<(), i32> {
        if self.rate <= 0 || self.channels == 0 {
            return Err(EINVAL);
        }
        let n = self.channels;
        self.chandelay = vec![ChanDelay::default(); n];
        self.padding = 0;
        self.max_delay = 0;
        self.offset = 0;
        self.next_pts = AV_NOPTS_VALUE;
        if let Some(delays) = self.delays.clone() {
            let items = strtok_items(&delays, '|');
            let mut parsed = 0usize;
            for i in 0..n {
                let Some(tok) = items.get(i) else { break };
                self.chandelay[i].delay = parse_delay_token(tok, self.rate)?;
                parsed += 1;
            }
            // `all`: use last available delay for remaining channels.
            if self.all && parsed > 0 {
                let last = self.chandelay[parsed - 1].delay;
                for j in parsed..n {
                    self.chandelay[j].delay = last;
                }
            }
        }
        self.padding = self.chandelay[0].delay;
        for d in &self.chandelay[1..] {
            self.padding = self.padding.min(d.delay);
        }
        if self.padding != 0 {
            for d in &mut self.chandelay {
                d.delay -= self.padding;
            }
            self.offset = av_rescale_q(self.padding, AVRational::new(1, self.rate), self.time_base);
        }
        let mut max_delay = 0i64;
        for d in &mut self.chandelay {
            if d.delay == 0 {
                continue;
            }
            let Some(len) = (d.delay as u64)
                .try_into()
                .ok()
                .and_then(|v: usize| v.checked_mul(bps_of(self.format).max(1)))
            else {
                return Err(EINVAL);
            };
            d.samples = vec![0u8; len];
            max_delay = max_delay.max(d.delay);
        }
        self.max_delay = max_delay;
        self.pad_left = self.padding;
        self.tail_left = self.max_delay;
        self.configured_for = Some((self.rate, self.channels));
        Ok(())
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.rate = link.sample_rate;
        self.channels = link.channels.max(0) as usize;
        self.format = link.format;
        self.time_base = link.time_base;
        self.setup()
    }

    fn ensure(&mut self, link: &Link, f: &AVFrame) -> Result<(), i32> {
        let rate = rate_of(f, link);
        let channels = channels_of(f, link);
        if f.format >= 0 {
            self.format = f.format;
        }
        let need = (rate, channels);
        if self.configured_for != Some(need) {
            self.rate = rate;
            self.channels = channels;
            self.time_base = tb_of(f, link);
            self.setup()?;
        }
        Ok(())
    }

    fn silent(&self, n: usize) -> AVFrame {
        let src = AVFrame {
            format: self.format,
            channels: self.channels as i32,
            channel_layout: if self.channels >= 64 {
                u64::MAX
            } else {
                (1u64 << self.channels) - 1
            },
            sample_rate: self.rate,
            time_base: self.time_base,
            ..Default::default()
        };
        let mut fr = alloc_audio(&src, n, self.channels, self.format);
        set_silence(&mut fr, self.channels);
        fr
    }

    fn emit_padding(&mut self, out: &mut Vec<AVFrame>, limit: usize) {
        if self.next_pts == AV_NOPTS_VALUE {
            // activate(): the input status pts defaults to 0, so padding
            // starts at av_rescale_q(0, in_tb, out_tb).
            self.next_pts = av_rescale_q(0, AVRational::new(1, self.rate.max(1)), self.time_base);
        }
        while self.pad_left > 0 && out.len() < limit {
            let n = self.pad_left.min(CHUNK);
            let mut fr = self.silent(n as usize);
            fr.pts = self.next_pts;
            fr.pkt_duration = av_rescale_q(n, AVRational::new(1, self.rate), self.time_base);
            self.next_pts = self.next_pts.wrapping_add(fr.pkt_duration);
            self.pad_left -= n;
            out.push(fr);
        }
    }

    fn process_frame(&mut self, frame: AVFrame, out: &mut Vec<AVFrame>) -> Result<(), i32> {
        let nb = frame.nb_samples.max(0) as usize;
        let channels = if frame.channels > 0 {
            frame.channels as usize
        } else {
            self.channels
        };
        let fmt = frame.format;
        let bps = bps_of(fmt);
        if bps == 0 || channels == 0 {
            return Err(EINVAL);
        }
        let is_planar = planar(fmt);
        let fill = av_samples_silence_fill(fmt);
        let mut out_frame = alloc_audio(&frame, nb, channels, fmt);
        copy_props(&mut out_frame, &frame);
        for ch in 0..channels {
            let src_plane = if is_planar { ch } else { 0 };
            let dst_plane = if is_planar { ch } else { 0 };
            let src_step = if is_planar { bps } else { channels * bps };
            let dst_step = src_step;
            let src_off = if is_planar { 0 } else { ch * bps };
            let src = frame.plane(src_plane).to_vec();
            let d = &mut self.chandelay[ch];
            if d.delay > 0 && d.samples.len() < d.delay as usize * bps {
                d.samples.resize(d.delay as usize * bps, 0);
            }
            let dst = out_frame.plane_mut(dst_plane);
            if d.delay == 0 {
                for i in 0..nb {
                    let so = src_off + i * src_step;
                    let dof = src_off + i * dst_step;
                    dst[dof..dof + bps].copy_from_slice(&src[so..so + bps]);
                }
            } else {
                delay_channel(
                    d, nb, &src, src_off, src_step, dst, src_off, dst_step, bps, fill,
                );
            }
        }
        self.next_pts = av_rescale_q(frame.pts, self.time_base, self.time_base);
        out_frame.pts = self.next_pts.wrapping_add(self.offset);
        out_frame.pkt_duration =
            av_rescale_q(nb as i64, AVRational::new(1, self.rate), self.time_base);
        self.next_pts = self.next_pts.wrapping_add(out_frame.pkt_duration);
        out.push(out_frame);
        Ok(())
    }
}

/// One channel of the C `DELAY` macro.
fn delay_channel(
    d: &mut ChanDelay,
    nb_samples: usize,
    src: &[u8],
    src_off: usize,
    src_step: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_step: usize,
    bps: usize,
    fill: u8,
) {
    let mut nb = nb_samples;
    let mut si = src_off;
    let mut di = dst_off;
    while nb > 0 {
        if (d.delay_index as i64) < d.delay {
            let len = nb.min((d.delay - d.delay_index as i64) as usize);
            for k in 0..len {
                let so = si + k * src_step;
                let dof = (d.delay_index + k) * bps;
                d.samples[dof..dof + bps].copy_from_slice(&src[so..so + bps]);
                let dout = di + k * dst_step;
                for b in &mut dst[dout..dout + bps] {
                    *b = fill;
                }
            }
            d.delay_index += len;
            si += len * src_step;
            di += len * dst_step;
            nb -= len;
        } else {
            let idx = d.index * bps;
            for k in 0..bps {
                dst[di + k] = d.samples[idx + k];
                d.samples[idx + k] = src[si + k];
            }
            nb -= 1;
            si += src_step;
            di += dst_step;
            d.index += 1;
            if d.index as i64 >= d.delay {
                d.index = 0;
            }
        }
    }
}

/// `parse_delays()` token: default unit is milliseconds, `s` = seconds,
/// `S` = samples.
fn parse_delay_token(tok: &str, rate: i32) -> Result<i64, i32> {
    let last = tok.as_bytes()[tok.len() - 1] as char;
    let val: i64;
    if last != 'S' {
        let div = if last == 's' { 1.0 } else { 1000.0 };
        let delay = sscanf_double(tok).ok_or(EINVAL)?;
        let samples = delay * rate as f64 / div;
        if !samples.is_finite()
            || samples < -9_223_372_036_854_775_808.0
            || samples >= 9_223_372_036_854_775_808.0
        {
            return Err(EINVAL);
        }
        val = samples as i64;
    } else {
        let (num, rest) = parse_leading_i64(tok).ok_or(EINVAL)?;
        let ty = rest.chars().next().ok_or(EINVAL)?;
        if ty != 'S' {
            return Err(EINVAL);
        }
        val = num;
    }
    if val < 0 {
        return Err(EINVAL);
    }
    Ok(val)
}

impl StreamFilter for AdelayFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if frame.nb_samples <= 0 {
            return self.flush(link, usize::MAX);
        }
        self.ensure(link, &frame)?;
        if self.delays.is_none() {
            return Ok(vec![frame]);
        }
        let mut out = Vec::new();
        self.emit_padding(&mut out, usize::MAX);
        self.process_frame(frame, &mut out)?;
        Ok(out)
    }

    fn flush(&mut self, _link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32> {
        if self.delays.is_none() || self.channels == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        self.emit_padding(&mut out, limit);
        while self.tail_left > 0 && out.len() < limit {
            let n = self.tail_left.min(CHUNK);
            let mut fr = self.silent(n as usize);
            fr.pts = self.next_pts;
            self.process_frame(fr, &mut out)?;
            self.tail_left -= n;
        }
        Ok(out)
    }
}

impl FilterInstance for AdelayFilter {
    fn name(&self) -> &str {
        "adelay"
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
        let channels = channels_of(&frame, link).max(self.channels);
        let eof = frame.nb_samples <= 0;
        let fb = frame.clone();
        let frames = if eof {
            self.flush(link, usize::MAX)?
        } else {
            self.push_frame(link, frame)?
        };
        Ok(concat_audio(frames, &fb, channels))
    }
}

// ------------------------------------------------------------------ apad

/// `af_apad.c`. Options: `packet_size` (4096), `pad_len` (-1), `whole_len`
/// (-1), `pad_dur` (-1), `whole_dur` (-1).
pub struct ApadFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub packet_size: i32,
    pub pad_len_opt: i64,
    pub whole_len_opt: i64,
    pub pad_dur_opt: i64,
    pub whole_dur_opt: i64,
    pad_len: i64,
    pad_len_left: i64,
    whole_len: i64,
    whole_len_left: i64,
    next_pts: i64,
    rate: i32,
    channels: usize,
    format: i32,
    time_base: AVRational,
    configured: bool,
    eof: bool,
}

impl ApadFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            packet_size: 4096,
            pad_len_opt: -1,
            whole_len_opt: -1,
            pad_dur_opt: -1,
            whole_dur_opt: -1,
            pad_len: -1,
            pad_len_left: -1,
            whole_len: -1,
            whole_len_left: -1,
            next_pts: AV_NOPTS_VALUE,
            rate: 0,
            channels: 0,
            format: -1,
            time_base: AVRational::new(0, 1),
            configured: false,
            eof: false,
        };
        walk_opts(
            args,
            &[
                "packet_size",
                "pad_len",
                "whole_len",
                "pad_dur",
                "whole_dur",
            ],
            |key, val| {
                match key {
                    "packet_size" => {
                        let v = parse_i32(val)?;
                        if !(0..=i32::MAX).contains(&v) {
                            return Err(EINVAL);
                        }
                        f.packet_size = v;
                    }
                    "pad_len" => {
                        let v = parse_i64(val)?;
                        if v < -1 {
                            return Err(EINVAL);
                        }
                        f.pad_len_opt = v;
                    }
                    "whole_len" => {
                        let v = parse_i64(val)?;
                        if v < -1 {
                            return Err(EINVAL);
                        }
                        f.whole_len_opt = v;
                    }
                    "pad_dur" => {
                        let v = parse_time_us(val)?;
                        if v < -1 {
                            return Err(EINVAL);
                        }
                        f.pad_dur_opt = v;
                    }
                    "whole_dur" => {
                        let v = parse_time_us(val)?;
                        if v < -1 {
                            return Err(EINVAL);
                        }
                        f.whole_dur_opt = v;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init(): both whole and pad length set is impossible.
        if f.whole_len_opt >= 0 && f.pad_len_opt >= 0 {
            return Err(EINVAL);
        }
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.rate = link.sample_rate;
        self.channels = link.channels.max(0) as usize;
        self.format = link.format;
        self.time_base = link.time_base;
        if self.rate <= 0 || self.channels == 0 {
            return Err(EINVAL);
        }
        self.pad_len = self.pad_len_opt;
        self.whole_len = self.whole_len_opt;
        if self.pad_dur_opt >= 0 {
            self.pad_len = av_rescale(self.pad_dur_opt, self.rate as i64, AV_TIME_BASE);
        }
        if self.whole_dur_opt >= 0 {
            self.whole_len = av_rescale(self.whole_dur_opt, self.rate as i64, AV_TIME_BASE);
        }
        self.pad_len_left = self.pad_len;
        self.whole_len_left = self.whole_len;
        self.configured = true;
        Ok(())
    }

    fn ensure(&mut self, link: &Link, f: &AVFrame) -> Result<(), i32> {
        if !self.configured || (rate_of(f, link) > 0 && rate_of(f, link) != self.rate) {
            let mut l = link.clone();
            if f.sample_rate > 0 {
                l.sample_rate = f.sample_rate;
            }
            if f.channels > 0 {
                l.channels = f.channels;
            }
            if f.format >= 0 {
                l.format = f.format;
            }
            if f.time_base.den != 0 {
                l.time_base = f.time_base;
            }
            self.configure(&l)?;
        }
        Ok(())
    }

    fn silent(&self, n: usize) -> AVFrame {
        let src = AVFrame {
            format: self.format,
            channels: self.channels as i32,
            channel_layout: if self.channels >= 64 {
                u64::MAX
            } else {
                (1u64 << self.channels) - 1
            },
            sample_rate: self.rate,
            time_base: self.time_base,
            ..Default::default()
        };
        let mut fr = alloc_audio(&src, n, self.channels, self.format);
        set_silence(&mut fr, self.channels);
        fr
    }
}

impl StreamFilter for ApadFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.ensure(link, &frame)?;
        let nb = frame.nb_samples.max(0) as i64;
        if self.whole_len >= 0 {
            self.whole_len_left = (self.whole_len_left - nb).max(0);
        }
        let dur = av_rescale_q(nb, AVRational::new(1, self.rate), self.time_base);
        self.next_pts = frame.pts.wrapping_add(dur);
        Ok(vec![frame])
    }

    fn flush(&mut self, link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            self.configure(link)?;
        }
        let mut out = Vec::new();
        while out.len() < limit {
            let mut n_out = self.packet_size as i64;
            if self.whole_len >= 0 && self.pad_len < 0 {
                self.pad_len = self.whole_len_left;
                self.pad_len_left = self.whole_len_left;
            }
            if self.pad_len >= 0 || self.whole_len >= 0 {
                n_out = n_out.min(self.pad_len_left);
                self.pad_len_left -= n_out;
            }
            if n_out <= 0 {
                self.eof = true;
                break;
            }
            let mut fr = self.silent(n_out as usize);
            fr.pts = self.next_pts;
            if self.next_pts != AV_NOPTS_VALUE {
                self.next_pts = self.next_pts.wrapping_add(av_rescale_q(
                    n_out,
                    AVRational::new(1, self.rate),
                    self.time_base,
                ));
            }
            out.push(fr);
        }
        Ok(out)
    }
}

impl FilterInstance for ApadFilter {
    fn name(&self) -> &str {
        "apad"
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
        let channels = channels_of(&frame, link).max(self.channels);
        let eof = frame.nb_samples <= 0;
        let fb = frame.clone();
        let frames = if eof {
            self.flush(link, 1)?
        } else {
            self.push_frame(link, frame)?
        };
        Ok(concat_audio(frames, &fb, channels))
    }
}

// --------------------------------------------------------------- areverse

/// `f_reverse.c` areverse. No options.
pub struct AreverseFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    frames: Vec<AVFrame>,
    pts: Vec<i64>,
    duration: Vec<i64>,
    flush_idx: usize,
    nb_samples: i64,
}

impl AreverseFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        // No AVOptions: upstream accepts an empty argument string only.
        if !args.trim().is_empty() {
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            frames: Vec::new(),
            pts: Vec::new(),
            duration: Vec::new(),
            flush_idx: 0,
            nb_samples: 0,
        }))
    }
}

/// In-place per-frame sample reversal (C `reverse_samples_planar`/`_packed`).
fn reverse_samples(f: &mut AVFrame, channels: usize) {
    let fmt = f.format;
    let bps = bps_of(fmt);
    let n = f.nb_samples.max(0) as usize;
    if bps == 0 || n == 0 {
        return;
    }
    if planar(fmt) {
        for ch in 0..channels.min(8) {
            let p = f.plane_mut(ch);
            for i in 0..n / 2 {
                let j = n - 1 - i;
                for k in 0..bps {
                    p.swap(i * bps + k, j * bps + k);
                }
            }
        }
    } else {
        let step = channels * bps;
        let p = f.plane_mut(0);
        for i in 0..n / 2 {
            let j = n - 1 - i;
            for k in 0..step {
                p.swap(i * step + k, j * step + k);
            }
        }
    }
}

impl StreamFilter for AreverseFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.pts.push(frame.pts);
        self.duration.push(frame.pkt_duration);
        self.frames.push(frame);
        Ok(Vec::new())
    }

    fn flush(&mut self, _link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        while !self.frames.is_empty() && out.len() < limit {
            let mut o = self.frames.pop().unwrap();
            let channels = o.channels.max(0) as usize;
            o.pkt_duration = self.duration[self.flush_idx];
            o.pts = self.pts[self.flush_idx].wrapping_sub(self.nb_samples);
            self.flush_idx += 1;
            if !self.frames.is_empty() {
                self.nb_samples = self.nb_samples.wrapping_add(
                    self.pts[self.flush_idx]
                        .wrapping_sub(self.pts[self.flush_idx - 1])
                        .wrapping_sub(o.nb_samples as i64),
                );
            }
            reverse_samples(&mut o, channels);
            out.push(o);
        }
        Ok(out)
    }
}

impl FilterInstance for AreverseFilter {
    fn name(&self) -> &str {
        "areverse"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let channels = channels_of(&frame, link);
        let eof = frame.nb_samples <= 0;
        let fb = frame.clone();
        let frames = if eof {
            self.flush(link, usize::MAX)?
        } else {
            self.push_frame(link, frame)?
        };
        Ok(concat_audio(frames, &fb, channels))
    }
}

// ------------------------------------------------------------------ atrim

/// `trim.c` atrim. Options: start/starti, end/endi, start_pts, end_pts,
/// duration/durationi, start_sample, end_sample.
pub struct AtrimFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub start_time: i64,
    pub end_time: i64,
    pub duration: i64,
    pub start_pts_opt: i64,
    pub end_pts_opt: i64,
    pub start_sample_opt: i64,
    pub end_sample_opt: i64,
    start_pts: i64,
    end_pts: i64,
    duration_tb: i64,
    nb_samples: i64,
    first_pts: i64,
    next_pts: i64,
    eof: bool,
    rate: i32,
    time_base: AVRational,
    configured: bool,
}

impl AtrimFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            start_time: INT64_MAX,
            end_time: INT64_MAX,
            duration: 0,
            start_pts_opt: AV_NOPTS_VALUE,
            end_pts_opt: AV_NOPTS_VALUE,
            start_sample_opt: -1,
            end_sample_opt: INT64_MAX,
            start_pts: AV_NOPTS_VALUE,
            end_pts: AV_NOPTS_VALUE,
            duration_tb: 0,
            nb_samples: 0,
            first_pts: AV_NOPTS_VALUE,
            next_pts: 0,
            eof: false,
            rate: 0,
            time_base: AVRational::new(0, 1),
            configured: false,
        };
        walk_opts(
            args,
            &[
                "start",
                "end",
                "start_pts",
                "end_pts",
                "duration",
                "start_sample",
                "end_sample",
            ],
            |key, val| {
                match key {
                    "start" | "starti" => f.start_time = parse_time_us(val)?,
                    "end" | "endi" => f.end_time = parse_time_us(val)?,
                    "start_pts" => f.start_pts_opt = parse_i64(val)?,
                    "end_pts" => f.end_pts_opt = parse_i64(val)?,
                    "duration" | "durationi" => {
                        let v = parse_time_us(val)?;
                        if v < 0 {
                            return Err(EINVAL);
                        }
                        f.duration = v;
                    }
                    "start_sample" => {
                        let v = parse_i64(val)?;
                        if v < -1 {
                            return Err(EINVAL);
                        }
                        f.start_sample_opt = v;
                    }
                    "end_sample" => {
                        let v = parse_i64(val)?;
                        if v < 0 {
                            return Err(EINVAL);
                        }
                        f.end_sample_opt = v;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // config_input() reads the option values out of the derived fields.
        f.start_pts = f.start_pts_opt;
        f.end_pts = f.end_pts_opt;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.rate = link.sample_rate;
        self.time_base = link.time_base;
        let tb = AVRational::new(1, self.rate);
        let time_base_q = AVRational::new(1, AV_TIME_BASE as i32);
        if self.start_time != INT64_MAX {
            let start_pts = av_rescale_q(self.start_time, time_base_q, tb);
            if self.start_pts == AV_NOPTS_VALUE || start_pts < self.start_pts {
                self.start_pts = start_pts;
            }
        }
        if self.end_time != INT64_MAX {
            let end_pts = av_rescale_q(self.end_time, time_base_q, tb);
            if self.end_pts == AV_NOPTS_VALUE || end_pts > self.end_pts {
                self.end_pts = end_pts;
            }
        }
        if self.duration != 0 {
            self.duration_tb = av_rescale_q(self.duration, time_base_q, tb);
        }
        self.configured = true;
        Ok(())
    }

    fn ensure(&mut self, link: &Link, f: &AVFrame) -> Result<(), i32> {
        if !self.configured {
            let mut l = link.clone();
            if f.sample_rate > 0 {
                l.sample_rate = f.sample_rate;
            }
            self.configure(&l)?;
        }
        Ok(())
    }
}

impl StreamFilter for AtrimFilter {
    fn push_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.ensure(link, &frame)?;
        if self.eof {
            return Ok(Vec::new());
        }
        let nb = frame.nb_samples;
        let pts = if frame.pts != AV_NOPTS_VALUE {
            av_rescale_q(frame.pts, self.time_base, AVRational::new(1, self.rate))
        } else {
            self.next_pts
        };
        self.next_pts = pts.wrapping_add(nb as i64);

        let mut start_sample: i64;
        if self.start_sample_opt < 0 && self.start_pts == AV_NOPTS_VALUE {
            start_sample = 0;
        } else {
            let mut drop = true;
            start_sample = nb as i64;
            if self.start_sample_opt >= 0 && self.nb_samples + nb as i64 > self.start_sample_opt {
                drop = false;
                start_sample = start_sample.min(self.start_sample_opt - self.nb_samples);
            }
            if self.start_pts != AV_NOPTS_VALUE
                && pts != AV_NOPTS_VALUE
                && pts + nb as i64 > self.start_pts
            {
                drop = false;
                start_sample = start_sample.min(self.start_pts - pts);
            }
            if drop {
                self.nb_samples += nb as i64;
                return Ok(Vec::new());
            }
        }

        if self.first_pts == AV_NOPTS_VALUE {
            self.first_pts = pts + start_sample;
        }

        let mut end_sample: i64;
        if self.end_sample_opt == INT64_MAX
            && self.end_pts == AV_NOPTS_VALUE
            && self.duration_tb == 0
        {
            end_sample = nb as i64;
        } else {
            let mut drop = true;
            end_sample = 0;
            if self.end_sample_opt != INT64_MAX && self.nb_samples < self.end_sample_opt {
                drop = false;
                end_sample = end_sample.max(self.end_sample_opt - self.nb_samples);
            }
            if self.end_pts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && pts < self.end_pts {
                drop = false;
                end_sample = end_sample.max(self.end_pts - pts);
            }
            if self.duration_tb != 0 && pts - self.first_pts < self.duration_tb {
                drop = false;
                end_sample = end_sample.max(self.first_pts + self.duration_tb - pts);
            }
            if drop {
                self.eof = true;
                self.nb_samples += nb as i64;
                return Ok(Vec::new());
            }
        }

        self.nb_samples += nb as i64;
        start_sample = start_sample.max(0);
        end_sample = end_sample.min(nb as i64);
        if start_sample >= end_sample || nb == 0 {
            // C falls through to the `drop:` label, which adds nb_samples a
            // second time (trim.c quirk kept bug-for-bug).
            self.nb_samples += nb as i64;
            return Ok(Vec::new());
        }

        let channels = channels_of(&frame, link);
        if start_sample > 0 {
            let out_n = (end_sample - start_sample) as usize;
            let mut out = alloc_audio(&frame, out_n, channels, frame.format);
            copy_props(&mut out, &frame);
            copy_samples(&mut out, &frame, 0, start_sample as usize, out_n, channels);
            if out.pts != AV_NOPTS_VALUE {
                out.pts = out.pts.wrapping_add(av_rescale_q(
                    start_sample,
                    AVRational::new(1, out.sample_rate.max(1)),
                    self.time_base,
                ));
            }
            Ok(vec![out])
        } else {
            frame.nb_samples = end_sample as i32;
            Ok(vec![frame])
        }
    }

    fn flush(&mut self, _link: &Link, _limit: usize) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

impl FilterInstance for AtrimFilter {
    fn name(&self) -> &str {
        "atrim"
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
        let channels = channels_of(&frame, link);
        let fb = frame.clone();
        if frame.nb_samples <= 0 {
            return Ok(concat_audio(Vec::new(), &fb, channels));
        }
        let frames = self.push_frame(link, frame)?;
        Ok(concat_audio(frames, &fb, channels))
    }
}

// ---------------------------------------------------------------- asetrate

/// `af_asetrate.c`. Options: `sample_rate` / `r` (default 44100,
/// range 1..INT_MAX).
pub struct AsetrateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub sample_rate: i32,
    in_rate: i32,
    out_time_base: AVRational,
    rescale_pts: bool,
    configured: bool,
}

impl AsetrateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            sample_rate: 44100,
            in_rate: 0,
            out_time_base: AVRational::new(0, 1),
            rescale_pts: false,
            configured: false,
        };
        walk_opts(args, &["sample_rate"], |key, val| {
            match key {
                "sample_rate" | "r" => {
                    let v = parse_i32(val)?;
                    if v < 1 {
                        return Err(EINVAL);
                    }
                    f.sample_rate = v;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.sample_rate <= 0 || link.time_base.den == 0 {
            return Err(EINVAL);
        }
        self.in_rate = link.sample_rate;
        let intb = link.time_base;
        if intb.num == 1 && intb.den == self.in_rate {
            self.out_time_base = AVRational::new(1, self.sample_rate);
            self.rescale_pts = false;
        } else {
            self.out_time_base = intb;
            self.rescale_pts = true;
        }
        self.configured = true;
        Ok(())
    }

    fn ensure(&mut self, link: &Link, f: &AVFrame) -> Result<(), i32> {
        if !self.configured {
            let mut l = link.clone();
            if f.sample_rate > 0 {
                l.sample_rate = f.sample_rate;
            }
            if f.time_base.den != 0 {
                l.time_base = f.time_base;
            }
            self.configure(&l)?;
        }
        Ok(())
    }
}

impl StreamFilter for AsetrateFilter {
    fn push_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.ensure(link, &frame)?;
        frame.sample_rate = self.sample_rate;
        if self.rescale_pts {
            frame.pts = av_rescale(frame.pts, self.in_rate as i64, self.sample_rate as i64);
        }
        frame.time_base = self.out_time_base;
        Ok(vec![frame])
    }

    fn flush(&mut self, _link: &Link, _limit: usize) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

impl FilterInstance for AsetrateFilter {
    fn name(&self) -> &str {
        "asetrate"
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
        let frames = self.push_frame(link, frame)?;
        Ok(frames.into_iter().next().unwrap_or_default())
    }
}

// --------------------------------------------------------------- factory

/// Factory for this batch (the crate-wide factory in `filters.rs` is
/// outside this module's write scope).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    };
    match name {
        "adelay" => Ok(AdelayFilter::parse(args)? as Box<dyn FilterInstance>),
        "apad" => Ok(ApadFilter::parse(args)? as Box<dyn FilterInstance>),
        "areverse" => Ok(AreverseFilter::parse(args)? as Box<dyn FilterInstance>),
        "atrim" => Ok(AtrimFilter::parse(args)? as Box<dyn FilterInstance>),
        "asetrate" => Ok(AsetrateFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adelay_parse_delays() {
        let f = AdelayFilter::parse("").unwrap();
        assert!(f.delays.is_none());
        let f = AdelayFilter::parse("delays=10|30:all=1").unwrap();
        assert_eq!(f.delays.as_deref(), Some("10|30"));
        assert!(f.all);
        assert_eq!(parse_delay_token("10", 48000).unwrap(), 480);
        assert_eq!(parse_delay_token("10s", 48000).unwrap(), 480000);
        assert_eq!(parse_delay_token("100S", 48000).unwrap(), 100);
        assert_eq!(parse_delay_token("7.5", 48000).unwrap(), 360);
        assert!(parse_delay_token("-5", 48000).is_err());
        assert!(parse_delay_token("abc", 48000).is_err());
    }

    #[test]
    fn apad_parse_options() {
        let f = ApadFilter::parse("").unwrap();
        assert_eq!(f.packet_size, 4096);
        assert_eq!(f.pad_len_opt, -1);
        assert_eq!(f.whole_len_opt, -1);
        assert!(ApadFilter::parse("pad_len=10:whole_len=20").is_err());
        let f = ApadFilter::parse("packet_size=256:pad_dur=0.5").unwrap();
        assert_eq!(f.packet_size, 256);
        assert_eq!(f.pad_dur_opt, 500_000);
    }

    #[test]
    fn atrim_parse_time() {
        let f = AtrimFilter::parse("start=0.02:end=50ms:duration=1.5s").unwrap();
        assert_eq!(f.start_time, 20_000);
        assert_eq!(f.end_time, 50_000);
        assert_eq!(f.duration, 1_500_000);
        let f = AtrimFilter::parse("0.01:0.05").unwrap();
        assert_eq!(f.start_time, 10_000);
        assert_eq!(f.end_time, 50_000);
        assert_eq!(parse_time_us("1:30").unwrap(), 90_000_000);
        assert_eq!(parse_time_us("0:00:01.5").unwrap(), 1_500_000);
        assert_eq!(parse_time_us("250us").unwrap(), 250);
        assert!(parse_time_us("12x").is_err());
    }

    #[test]
    fn asetrate_parse() {
        let f = AsetrateFilter::parse("").unwrap();
        assert_eq!(f.sample_rate, 44100);
        assert_eq!(AsetrateFilter::parse("r=8000").unwrap().sample_rate, 8000);
        assert!(AsetrateFilter::parse("sample_rate=0").is_err());
        assert!(AsetrateFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn factory_registers_filters7() {
        assert!(create_filter("adelay=delays=10").is_ok());
        assert!(create_filter("apad=pad_len=10").is_ok());
        assert!(create_filter("areverse").is_ok());
        assert!(create_filter("atrim=start=0.1").is_ok());
        assert!(create_filter("asetrate=48000").is_ok());
        assert!(create_filter("aecho").is_err());
    }
}
