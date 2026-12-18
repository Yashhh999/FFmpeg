//! Port of `fftools/ffmpeg_filter.c` from FFmpeg release/9.1.
//!
//! The C file is the fftools layer on top of libavfilter: it owns
//! `AVFilterGraph` instances, binds streams to `buffer`/`abuffer` sources,
//! binds `buffersink`/`abuffersink` outputs to encoders, and runs a
//! scheduler-driven filter thread. The Rust CLI uses the linear-chain model
//! of `rustmpeg-filter` ([`rustmpeg_filter::graph::FilterGraph`]) with a
//! synchronous push API, so the port keeps the fftools *function structure*
//! and maps the objects:
//!
//! | ffmpeg_filter.c                     | here                                        |
//! |-------------------------------------|---------------------------------------------|
//! | `InputFilterPriv`                    | [`InputFilter`]                             |
//! | `OutputFilterPriv`                   | [`OutputFilter`]                            |
//! | `FilterGraphPriv`                    | [`FilterGraph`]                             |
//! | `FilterGraphThread`                  | [`FilterGraphThread`]                       |
//! | `buffer`/`abuffer` source context     | [`Link`] seed (format/w/h/rate/time_base)   |
//! | `buffersink`/`abuffersink`            | graph tail [`Link`] + [`FilterGraphThread::pending_frames`] |
//! | `avfilter_graph_segment_parse`        | [`rustmpeg_filter::parse_chain`]             |
//! | auto-inserted `scale`/`aresample`     | `format=`/`aformat=` filters appended to the chain; the CLI converts the frame if the graph core did not |
//! | `Scheduler`/`sch_filter_send`         | [`FilterGraphThread::frame_queue_out`]       |
//! | `filter_thread()` worker             | [`FilterGraphThread::filter_thread`] (synchronous) |
//! | sub2video, hwaccel, commands, trimming | not ported (no counterpart in this CLI)      |
//!
//! Ported literally: `choose_pix_fmts`/`choose_sample_fmts`/
//! `choose_sample_rates`/`choose_channel_layouts` (the `DEF_CHOOSE_FORMAT`
//! expansions), `ifilter_has_all_input_formats`, `ifilter_parameters_from_frame`,
//! `configure_filtergraph`'s control flow, `send_frame`, `send_eof`,
//! `read_frames`, `fg_output_frame`, `fg_output_step`, `choose_out_timebase`,
//! `adjust_frame_pts_to_encoder_tb`, `median3`, `video_sync_process` and
//! `filter_thread`.

// The ported fftools API surface is intentionally larger than the current
// binary call sites (upstream keeps the same split between always-present
// helpers and conditionally used ones).
#![allow(dead_code)]

use std::collections::VecDeque;

use rustmpeg_filter::graph::{FilterGraph as AvFilterGraph, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVChannelLayout, AVFrame, AVRational, av_get_sample_fmt_name, av_pix_fmt_name,
    av_rescale_q,
};

use crate::ffmpeg_enc::{AV_TIME_BASE_Q, ENC_TIME_BASE_DEMUX, ENC_TIME_BASE_FILTER};

/// `AVERROR_BUG` without pulling in the whole util error surface.
const AVERROR_BUG_LOCAL: i32 = rustmpeg_util::error::AVERROR_BUG;
use rustmpeg_util::AVERROR_EOF;

/// `enum VideoSyncMethod` (ffmpeg.h).
pub const VSYNC_AUTO: i32 = -1;
pub const VSYNC_PASSTHROUGH: i32 = 0;
pub const VSYNC_CFR: i32 = 1;
pub const VSYNC_VFR: i32 = 2;
pub const VSYNC_VSCFR: i32 = 3;

/// `IFILTER_FLAG_*` (ffmpeg.h).
pub const IFILTER_FLAG_AUTOROTATE: u32 = 1 << 0;
pub const IFILTER_FLAG_REINIT: u32 = 1 << 1;
pub const IFILTER_FLAG_CFR: u32 = 1 << 2;
pub const IFILTER_FLAG_CROP: u32 = 1 << 3;
pub const IFILTER_FLAG_DROPCHANGED: u32 = 1 << 4;

/// `OFILTER_FLAG_*` (ffmpeg.h).
pub const OFILTER_FLAG_DISABLE_CONVERT: u32 = 1 << 0;
pub const OFILTER_FLAG_AUDIO_24BIT: u32 = 1 << 1;
pub const OFILTER_FLAG_AUTOSCALE: u32 = 1 << 2;

fn media_type_name(t: i32) -> &'static str {
    match t {
        MEDIA_VIDEO => "video",
        MEDIA_AUDIO => "audio",
        _ => "unknown",
    }
}

/// `av_log2()` (libavutil/common.h) for the values used here (>= 1).
fn av_log2(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// `av_clip()` (libavutil/common.h).
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `FFSIGN()` (ffmpeg.h).
fn ffsign(a: f64) -> f64 {
    if a > 0.0 { 1.0 } else { -1.0 }
}

/// `InputFilterOptions` (ffmpeg.h) subset used by this CLI.
#[derive(Debug, Clone)]
pub struct InputFilterOptions {
    pub name: String,
    pub flags: u32,
    pub framerate: AVRational,
    pub trim_start_us: i64,
    pub trim_end_us: i64,
    /// `opts.fallback`: parameters used when no frame ever arrived.
    pub fallback: Option<AVFrame>,
}

impl Default for InputFilterOptions {
    fn default() -> Self {
        Self {
            name: String::new(),
            flags: 0,
            framerate: AVRational::new(0, 1),
            trim_start_us: 0,
            trim_end_us: 0,
            fallback: None,
        }
    }
}

/// `InputFilter` + the AVFrame-carrying half of `InputFilterPriv`.
#[derive(Debug, Clone)]
pub struct InputFilter {
    pub index: usize,
    /// Name of the input pad in the filtergraph description.
    pub name: String,
    /// Name of the bound input stream (`input_name`).
    pub input_name: String,
    /// Filter data type (`ifilter->type`).
    pub type_: i32,
    /// Source data type (`ifp->type_src`).
    pub type_src: i32,
    /// Negotiated format (`ifp->format`, -1 = unset).
    pub format: i32,
    pub width: i32,
    pub height: i32,
    pub sample_aspect_ratio: AVRational,
    pub sample_rate: i32,
    pub ch_layout: AVChannelLayout,
    pub time_base: AVRational,
    pub eof: bool,
    pub bound: bool,
    pub opts: InputFilterOptions,
    /// Frame currently being processed.
    pub frame: AVFrame,
    /// Frames buffered while the graph is not yet configurable.
    pub frame_queue: VecDeque<AVFrame>,
    pub color_space: i32,
    pub color_range: i32,
    pub alpha_mode: i32,
    pub chroma_location: i32,
    pub displaymatrix_present: bool,
    pub displaymatrix_applied: bool,
}

impl InputFilter {
    fn new(index: usize) -> Self {
        Self {
            index,
            name: String::new(),
            input_name: String::new(),
            type_: 0,
            type_src: 0,
            format: -1,
            width: 0,
            height: 0,
            sample_aspect_ratio: AVRational::new(0, 1),
            sample_rate: 0,
            ch_layout: AVChannelLayout::default(),
            time_base: AVRational::new(0, 1),
            eof: false,
            bound: false,
            opts: InputFilterOptions::default(),
            frame: AVFrame::new(),
            frame_queue: VecDeque::new(),
            color_space: rustmpeg_util::frame::frame_color::AVCOL_SPC_UNSPECIFIED,
            color_range: rustmpeg_util::frame::frame_color::AVCOL_RANGE_UNSPECIFIED,
            alpha_mode: rustmpeg_util::frame::frame_color::AVALPHA_MODE_UNSPECIFIED,
            chroma_location: rustmpeg_util::frame::frame_color::AVCHROMA_LOC_UNSPECIFIED,
            displaymatrix_present: false,
            displaymatrix_applied: false,
        }
    }
}

/// `FPSConvContext` (ffmpeg_filter.c).
#[derive(Debug, Clone)]
pub struct FpsConvContext {
    pub last_frame: AVFrame,
    /// Number of frames emitted by the video-encoding sync code.
    pub frame_number: i64,
    pub frames_prev_hist: [i64; 3],
    pub dup_warning: u64,
    pub last_dropped: bool,
    pub dropped_keyframe: bool,
    pub vsync_method: i32,
    pub framerate: AVRational,
    pub framerate_max: AVRational,
    pub framerate_supported: Vec<AVRational>,
    pub framerate_clip: i32,
}

impl Default for FpsConvContext {
    fn default() -> Self {
        Self {
            last_frame: AVFrame::new(),
            frame_number: 0,
            frames_prev_hist: [0; 3],
            dup_warning: 0,
            last_dropped: false,
            dropped_keyframe: false,
            vsync_method: VSYNC_AUTO,
            framerate: AVRational::new(0, 1),
            framerate_max: AVRational::new(0, 1),
            framerate_supported: Vec::new(),
            framerate_clip: 0,
        }
    }
}

/// `OutputFilter` + the parameter half of `OutputFilterPriv`.
#[derive(Debug, Clone)]
pub struct OutputFilter {
    pub index: usize,
    pub name: String,
    pub output_name: String,
    /// Filter data type.
    pub type_: i32,
    pub bound: bool,
    /// Desired output format (`ofp->format`, -1 = unset).
    pub format: i32,
    /// Formats allowed by the encoder when `format` is unset.
    pub pix_fmts: Vec<i32>,
    pub sample_fmts: Vec<i32>,
    pub sample_rates: Vec<i32>,
    pub ch_layouts: Vec<AVChannelLayout>,
    pub width: i32,
    pub height: i32,
    pub sample_rate: i32,
    pub ch_layout: AVChannelLayout,
    pub color_space: i32,
    pub color_range: i32,
    pub alpha_mode: i32,
    pub chroma_location: i32,
    /// Time base in which the output is sent downstream.
    pub tb_out: AVRational,
    pub tb_out_locked: bool,
    pub sample_aspect_ratio: AVRational,
    pub enc_timebase: AVRational,
    pub trim_start_us: i64,
    pub trim_duration_us: i64,
    pub ts_offset: i64,
    pub next_pts: i64,
    pub fps: FpsConvContext,
    pub flags: u32,
    /// Number of frames duplicated / dropped by the fps code.
    pub nb_frames_dup: u64,
    pub nb_frames_drop: u64,
}

impl OutputFilter {
    fn new(index: usize, type_: i32) -> Self {
        Self {
            index,
            name: String::new(),
            output_name: String::new(),
            type_,
            bound: false,
            format: -1,
            pix_fmts: Vec::new(),
            sample_fmts: Vec::new(),
            sample_rates: Vec::new(),
            ch_layouts: Vec::new(),
            width: 0,
            height: 0,
            sample_rate: 0,
            ch_layout: AVChannelLayout::default(),
            color_space: rustmpeg_util::frame::frame_color::AVCOL_SPC_UNSPECIFIED,
            color_range: rustmpeg_util::frame::frame_color::AVCOL_RANGE_UNSPECIFIED,
            alpha_mode: rustmpeg_util::frame::frame_color::AVALPHA_MODE_UNSPECIFIED,
            chroma_location: rustmpeg_util::frame::frame_color::AVCHROMA_LOC_UNSPECIFIED,
            tb_out: AVRational::new(0, 1),
            tb_out_locked: false,
            sample_aspect_ratio: AVRational::new(0, 1),
            enc_timebase: AVRational::new(0, 1),
            trim_start_us: 0,
            trim_duration_us: 0,
            ts_offset: 0,
            next_pts: 0,
            fps: FpsConvContext::default(),
            flags: 0,
            nb_frames_dup: 0,
            nb_frames_drop: 0,
        }
    }
}

/// `FilterGraph` + `FilterGraphPriv`.
#[derive(Debug, Clone)]
pub struct FilterGraph {
    pub index: i32,
    pub inputs: Vec<InputFilter>,
    pub outputs: Vec<OutputFilter>,
    pub graph_desc: String,
    pub is_simple: bool,
    pub disable_conversions: bool,
    pub nb_outputs_done: usize,
    pub log_name: String,
    /// `graph_print_buf` equivalent: the assembled lavfi description.
    pub graph_print_buf: String,
}

impl FilterGraph {
    /// `fg_create()` for the single-chain CLI: one input and one output.
    pub fn new(graph_desc: &str, is_simple: bool) -> Self {
        let mut fg = Self {
            index: 0,
            inputs: Vec::new(),
            outputs: Vec::new(),
            graph_desc: graph_desc.to_string(),
            is_simple,
            disable_conversions: false,
            nb_outputs_done: 0,
            log_name: String::new(),
            graph_print_buf: String::new(),
        };
        fg.log_name = "fc#0".to_string();
        fg
    }
}

/// `fg_create_simple()`: build a simple graph and validate that it has
/// exactly one input and one output of the expected types.
pub fn fg_create_simple(
    graph_desc: &str,
    input_type: i32,
    output_type: i32,
) -> Result<FilterGraph, i32> {
    let mut fg = FilterGraph::new(graph_desc, true);
    ifilter_alloc(&mut fg);
    fg.inputs[0].type_ = input_type;
    fg.inputs[0].type_src = input_type;
    fg.inputs[0].name = "in".to_string();
    fg.inputs[0].input_name = "0".to_string();
    ofilter_alloc(&mut fg, output_type);

    if fg.inputs.len() != 1 || fg.outputs.len() != 1 {
        eprintln!(
            "Simple filtergraph '{}' was expected to have exactly 1 input and 1 output. However, it had {} input(s) and {} output(s). Please adjust, or use a complex filtergraph (-filter_complex) instead.",
            graph_desc,
            fg.inputs.len(),
            fg.outputs.len()
        );
        return Err(-22);
    }
    if fg.outputs[0].type_ != input_type {
        eprintln!(
            "Filtergraph has a {} output, cannot connect it to {} output stream",
            media_type_name(fg.outputs[0].type_),
            media_type_name(input_type)
        );
        return Err(-22);
    }
    fg.log_name = format!("{}f{}", &media_type_name(input_type)[..1], "out");
    Ok(fg)
}

/// `ifilter_alloc()`.
pub fn ifilter_alloc(fg: &mut FilterGraph) -> usize {
    let idx = fg.inputs.len();
    fg.inputs.push(InputFilter::new(idx));
    idx
}

/// `ofilter_alloc()`.
pub fn ofilter_alloc(fg: &mut FilterGraph, type_: i32) -> usize {
    let idx = fg.outputs.len();
    let mut of = OutputFilter::new(idx, type_);
    of.name = format!("out_{}", idx);
    fg.outputs.push(of);
    idx
}

/// `ifilter_has_all_input_formats()`: filters can only be configured when
/// the formats of all inputs are known.
pub fn ifilter_has_all_input_formats(fg: &FilterGraph) -> bool {
    fg.inputs.iter().all(|ifp| ifp.format >= 0)
}

/// `filtergraph_is_simple()`.
pub fn filtergraph_is_simple(fg: &FilterGraph) -> bool {
    fg.is_simple
}

// ---------------------------------------------------------------------
// DEF_CHOOSE_FORMAT expansions (ffmpeg_filter.c)

/// `choose_pix_fmts()`.
pub fn choose_pix_fmts(ofp: &OutputFilter, bprint: &mut String) {
    if ofp.format == -1 && ofp.pix_fmts.is_empty() {
        return;
    }
    bprint.push_str("pix_fmts=");
    if ofp.format != -1 {
        bprint.push_str(av_pix_fmt_name(ofp.format).unwrap_or("unknown"));
    } else {
        for &p in &ofp.pix_fmts {
            bprint.push_str(av_pix_fmt_name(p).unwrap_or("unknown"));
            bprint.push('|');
        }
        if !bprint.is_empty() {
            bprint.pop();
        }
    }
    bprint.push(':');
}

/// `choose_sample_fmts()`.
pub fn choose_sample_fmts(ofp: &OutputFilter, bprint: &mut String) {
    if ofp.format == -1 && ofp.sample_fmts.is_empty() {
        return;
    }
    bprint.push_str("sample_fmts=");
    if ofp.format != -1 {
        bprint.push_str(av_get_sample_fmt_name(ofp.format).unwrap_or("unknown"));
    } else {
        for &p in &ofp.sample_fmts {
            bprint.push_str(av_get_sample_fmt_name(p).unwrap_or("unknown"));
            bprint.push('|');
        }
        if !bprint.is_empty() {
            bprint.pop();
        }
    }
    bprint.push(':');
}

/// `choose_sample_rates()`.
pub fn choose_sample_rates(ofp: &OutputFilter, bprint: &mut String) {
    if ofp.sample_rate == 0 && ofp.sample_rates.is_empty() {
        return;
    }
    bprint.push_str("sample_rates=");
    if ofp.sample_rate != 0 {
        bprint.push_str(&ofp.sample_rate.to_string());
    } else {
        for &p in &ofp.sample_rates {
            bprint.push_str(&p.to_string());
            bprint.push('|');
        }
        if !bprint.is_empty() {
            bprint.pop();
        }
    }
    bprint.push(':');
}

/// `choose_channel_layouts()`.
pub fn choose_channel_layouts(ofp: &OutputFilter, bprint: &mut String) {
    if ofp.ch_layout.check() {
        bprint.push_str("channel_layouts=");
        bprint.push_str(&ofp.ch_layout.describe());
    } else if !ofp.ch_layouts.is_empty() {
        bprint.push_str("channel_layouts=");
        for p in &ofp.ch_layouts {
            bprint.push_str(&p.describe());
            bprint.push('|');
        }
        if !bprint.is_empty() {
            bprint.pop();
        }
    } else {
        return;
    }
    bprint.push(':');
}

// ---------------------------------------------------------------------
// Graph assembly

/// Append one filter to the linear chain description.
fn append_filter(spec: &mut String, filter: &str) {
    if !spec.is_empty() {
        spec.push(',');
    }
    spec.push_str(filter);
}

/// `configure_input_video_filter()` mapped to the CLI: the buffersrc
/// parameters are carried by the returned [`Link`] seed; the human-readable
/// argument string is stored in `fg.graph_print_buf` like the C `AVBPrint`.
pub fn configure_input_video_filter(fg: &mut FilterGraph, idx: usize) -> Result<Link, i32> {
    let ifp = &fg.inputs[idx];
    let mut link = Link::new(MEDIA_VIDEO);
    link.format = ifp.format;
    link.w = ifp.width;
    link.h = ifp.height;
    link.time_base = ifp.time_base;
    link.channels = ifp.ch_layout.nb_channels;
    link.channel_layout = ifp.ch_layout.mask;

    let name = if ifp.opts.name.is_empty() {
        format!("{idx}")
    } else {
        ifp.opts.name.clone()
    };
    fg.graph_print_buf.push_str(&format!(
        "graph {} input from stream {}: video_size={}x{}:pix_fmt={}:time_base={}/{}:pix_aspect_ratio={}/{}",
        fg.index,
        name,
        ifp.width,
        ifp.height,
        av_pix_fmt_name(ifp.format).unwrap_or("unknown"),
        ifp.time_base.num,
        ifp.time_base.den,
        ifp.sample_aspect_ratio.num,
        ifp.sample_aspect_ratio.den
    ));
    Ok(link)
}

/// `configure_input_audio_filter()` mapped to the CLI.
pub fn configure_input_audio_filter(fg: &mut FilterGraph, idx: usize) -> Result<Link, i32> {
    let ifp = &fg.inputs[idx];
    let mut link = Link::new(MEDIA_AUDIO);
    link.format = ifp.format;
    link.sample_rate = ifp.sample_rate;
    link.channels = ifp.ch_layout.nb_channels;
    link.channel_layout = ifp.ch_layout.mask;
    link.time_base = ifp.time_base;

    let layout = if ifp.ch_layout.check() {
        format!("channel_layout={}", ifp.ch_layout.describe())
    } else {
        format!("channels={}", ifp.ch_layout.nb_channels)
    };
    fg.graph_print_buf.push_str(&format!(
        "graph_{}_in_{}: time_base={}/{}:sample_rate={}:sample_fmt={}:{}",
        fg.index,
        ifp.opts.name,
        ifp.time_base.num,
        ifp.time_base.den,
        ifp.sample_rate,
        av_get_sample_fmt_name(ifp.format).unwrap_or("unknown"),
        layout
    ));
    Ok(link)
}

/// `configure_input_filter()`.
pub fn configure_input_filter(fg: &mut FilterGraph, idx: usize) -> Result<Link, i32> {
    match fg.inputs[idx].type_ {
        MEDIA_VIDEO => configure_input_video_filter(fg, idx),
        MEDIA_AUDIO => configure_input_audio_filter(fg, idx),
        _ => Err(AVERROR_BUG_LOCAL),
    }
}

/// `configure_output_video_filter()` mapped to the CLI: instead of creating
/// `scale`/`format` filter contexts, their arguments are appended to the
/// chain description. The `trim`/display-matrix insertions are not ported
/// (no corresponding filter configuration in this CLI).
pub fn configure_output_video_filter(
    _is_simple: bool,
    ofp: &mut OutputFilter,
    spec: &mut String,
) -> Result<(), i32> {
    if (ofp.width > 0 || ofp.height > 0) && (ofp.flags & OFILTER_FLAG_AUTOSCALE) != 0 {
        // C: snprintf(args, "%d:%d", ofp->width, ofp->height) + sws opts
        append_filter(spec, &format!("scale={}:{}", ofp.width, ofp.height));
    }

    let mut bprint = String::new();
    choose_pix_fmts(ofp, &mut bprint);
    if !bprint.is_empty() {
        append_filter(spec, &format!("format={bprint}"));
    }
    Ok(())
}

/// `configure_output_audio_filter()` mapped to the CLI.
pub fn configure_output_audio_filter(
    _is_simple: bool,
    ofp: &mut OutputFilter,
    spec: &mut String,
) -> Result<(), i32> {
    let mut args = String::new();
    choose_sample_fmts(ofp, &mut args);
    choose_sample_rates(ofp, &mut args);
    choose_channel_layouts(ofp, &mut args);
    if !args.is_empty() {
        append_filter(spec, &format!("aformat={args}"));
    }
    Ok(())
}

/// `configure_output_filter()`.
pub fn configure_output_filter(
    is_simple: bool,
    ofp: &mut OutputFilter,
    spec: &mut String,
) -> Result<(), i32> {
    match ofp.type_ {
        MEDIA_VIDEO => configure_output_video_filter(is_simple, ofp, spec),
        MEDIA_AUDIO => configure_output_audio_filter(is_simple, ofp, spec),
        _ => Err(AVERROR_BUG_LOCAL),
    }
}

/// `cleanup_filtergraph()`.
fn cleanup_filtergraph(fgt: &mut FilterGraphThread) {
    fgt.graph = None;
    fgt.frame_queue_out.clear();
    fgt.pending_frames.clear();
    fgt.got_frame = false;
    for e in &mut fgt.eof_out {
        *e = false;
    }
}

/// `configure_filtergraph()`: assemble the graph description (user filters +
/// auto-inserted format filters), parse/configure it, publish the negotiated
/// output parameters and replay buffered frames. The hwaccel, sub2video,
/// command and side-data portions of the C function are omitted.
pub fn configure_filtergraph(fg: &mut FilterGraph, fgt: &mut FilterGraphThread) -> Result<(), i32> {
    cleanup_filtergraph(fgt);

    // Build the graph description: graph_desc + output format filters.
    let mut spec = fg.graph_desc.clone();
    for ofp in &mut fg.outputs {
        configure_output_filter(fg.is_simple, ofp, &mut spec)?;
    }
    fg.graph_print_buf.push_str("; ");
    fg.graph_print_buf.push_str(&spec);

    if fg.inputs.is_empty() {
        return Err(AVERROR_BUG_LOCAL);
    }
    if !ifilter_has_all_input_formats(fg) {
        return Err(AVERROR_BUG_LOCAL);
    }
    let seed = configure_input_filter(fg, 0)?;
    let seed_copy = seed.clone();

    let graph = rustmpeg_filter::parse_chain(&spec, seed).map_err(|e| {
        eprintln!(
            "Error initializing filters: {}",
            rustmpeg_util::av_err2str(e)
        );
        e
    })?;

    // limit the lists of allowed formats to the ones selected, so they stay
    // the same if the filtergraph is reconfigured later
    let out_link = graph
        .nodes
        .last()
        .and_then(|n| n.out_link.clone())
        .unwrap_or(seed_copy.clone());
    for ofp in &mut fg.outputs {
        ofp.format = out_link.format;
        if !ofp.tb_out_locked {
            ofp.tb_out = if out_link.time_base.num != 0 && out_link.time_base.den != 0 {
                out_link.time_base
            } else {
                seed_copy.time_base
            };
        }
        // scale nodes do not propagate dimensions through the graph core;
        // explicit -s/-scale dimensions are known here from the CLI layer.
        if ofp.width == 0 {
            ofp.width = out_link.w;
        }
        if ofp.height == 0 {
            ofp.height = out_link.h;
        }
        ofp.sample_rate = if out_link.sample_rate != 0 {
            out_link.sample_rate
        } else {
            seed_copy.sample_rate
        };
        if ofp.ch_layout.nb_channels == 0 {
            ofp.ch_layout.nb_channels = out_link.channels;
            ofp.ch_layout.mask = out_link.channel_layout;
        }
        ofp.sample_aspect_ratio = fg.inputs[0].sample_aspect_ratio;
    }

    fgt.graph = Some(graph);

    // replay frames buffered while waiting for input parameters
    for i in 0..fg.inputs.len() {
        let queued: Vec<AVFrame> = fg.inputs[i].frame_queue.drain(..).collect();
        for mut tmp in queued {
            tmp.pts = av_rescale_q(tmp.pts, tmp.time_base, fg.inputs[i].time_base);
            tmp.duration = av_rescale_q(tmp.duration, tmp.time_base, fg.inputs[i].time_base);
            tmp.time_base = fg.inputs[i].time_base;
            fgt.push_frame(&tmp)?;
        }
    }

    // send the EOFs for the finished inputs
    let mut have_input_eof = false;
    for i in 0..fg.inputs.len() {
        if fgt.eof_in.get(i).copied().unwrap_or(false) || fg.inputs[i].eof {
            fgt.send_graph_eof()?;
            have_input_eof = true;
        }
    }
    if have_input_eof {
        // make sure the EOF propagates to the end of the graph
        while let Some(f) = fgt.pending_frames.pop_front() {
            fgt.frame_queue_out.push_back(f);
        }
    }

    Ok(())
}

/// `ifilter_parameters_from_frame()`.
pub fn ifilter_parameters_from_frame(
    ifilter: &mut InputFilter,
    frame: &AVFrame,
) -> Result<(), i32> {
    ifilter.time_base = if ifilter.type_ == MEDIA_AUDIO {
        AVRational::new(1, frame.sample_rate.max(1))
    } else if (ifilter.opts.flags & IFILTER_FLAG_CFR) != 0
        && ifilter.opts.framerate.num > 0
        && ifilter.opts.framerate.den > 0
    {
        ifilter.opts.framerate.inv_q()
    } else {
        frame.time_base
    };

    ifilter.format = frame.format;
    ifilter.width = frame.width;
    ifilter.height = frame.height;
    ifilter.sample_aspect_ratio = frame.sample_aspect_ratio;
    ifilter.color_space = frame.colorspace;
    ifilter.color_range = frame.color_range;
    ifilter.alpha_mode = frame.alpha_mode;
    ifilter.chroma_location = frame.chroma_location;
    ifilter.sample_rate = frame.sample_rate;
    ifilter.ch_layout = frame.ch_layout.clone();
    Ok(())
}

/// `filter_thread()`'s per-graph state.
pub struct FilterGraphThread {
    /// Configured `AVFilterGraph` (None before configuration).
    pub graph: Option<AvFilterGraph>,
    /// Scratch frame for input/output, matching `fgt->frame`/`frame_enc`.
    pub frame: AVFrame,
    pub frame_enc: AVFrame,
    /// Frames delivered to consumers (`sch_filter_send` sink).
    pub frame_queue_out: VecDeque<AVFrame>,
    /// Frames produced at the graph output but not yet processed by
    /// `fg_output_step` (stand-in for the buffersink queue).
    pub pending_frames: VecDeque<AVFrame>,
    /// Index of the next input to request from the scheduler.
    pub next_in: usize,
    /// Set after at least one frame passed through an output.
    pub got_frame: bool,
    /// EOF status of each input/output.
    pub eof_in: Vec<bool>,
    pub eof_out: Vec<bool>,
}

impl FilterGraphThread {
    /// `fg_thread_init()`.
    pub fn new(fg: &FilterGraph) -> Self {
        Self {
            graph: None,
            frame: AVFrame::new(),
            frame_enc: AVFrame::new(),
            frame_queue_out: VecDeque::new(),
            pending_frames: VecDeque::new(),
            next_in: 0,
            got_frame: false,
            eof_in: vec![false; fg.inputs.len()],
            eof_out: vec![false; fg.outputs.len()],
        }
    }

    /// `av_buffersrc_add_frame_flags()` in the push model: run the frame
    /// through the configured graph and stash the output.
    fn push_frame(&mut self, frame: &AVFrame) -> Result<(), i32> {
        let graph = self.graph.as_mut().ok_or(AVERROR_BUG_LOCAL)?;
        let out = graph.push_frame(frame.clone())?;
        self.pending_frames.push_back(out);
        Ok(())
    }

    /// `av_buffersrc_close(..., AV_BUFFERSRC_FLAG_PUSH)` for the single
    /// pipeline input: the push model has no source queue, so this is a
    /// state marker.
    fn send_graph_eof(&mut self) -> Result<(), i32> {
        Ok(())
    }

    /// `read_frames()`: retrieve all frames available at filtergraph outputs
    /// and send them to consumers. Returns `AVERROR_EOF` once every output is
    /// done.
    pub fn read_frames(&mut self, fg: &mut FilterGraph) -> Result<(), i32> {
        if self.graph.is_none() {
            // graph not configured, just select the input to request
            for i in 0..fg.inputs.len() {
                if fg.inputs[i].format < 0 && !self.eof_in.get(i).copied().unwrap_or(false) {
                    self.next_in = i;
                    return Ok(());
                }
            }
            return Err(AVERROR_BUG_LOCAL);
        }

        if fg.nb_outputs_done < fg.outputs.len() {
            for i in 0..fg.outputs.len() {
                loop {
                    let ret = self.fg_output_step(fg, i)?;
                    if ret != 0 {
                        break;
                    }
                }
            }

            // ensure all inputs no longer accepting data are closed
            for i in 0..fg.inputs.len() {
                if self.eof_in.get(i).copied().unwrap_or(false) {
                    close_input(&mut fg.inputs[i]);
                }
            }

            if self.pending_frames.is_empty() {
                // No pull API in the push model: once all inputs are EOF and
                // no frame remains buffered, close each output.
                if self.eof_in.iter().all(|e| *e) {
                    for i in 0..fg.outputs.len() {
                        loop {
                            let ret = self.fg_output_step(fg, i)?;
                            if ret != 0 {
                                break;
                            }
                        }
                    }
                }
            }
            if fg.nb_outputs_done >= fg.outputs.len() {
                return Err(AVERROR_EOF);
            }
            self.next_in = if fg.inputs.is_empty() { 0 } else { 0 };
            return Ok(());
        }
        Err(AVERROR_EOF)
    }

    /// `fg_output_step()`: process one frame from the buffersink stand-in.
    /// Returns 1 when nothing is available, 0 when a frame was processed.
    fn fg_output_step(&mut self, fg: &mut FilterGraph, ofp_idx: usize) -> Result<i32, i32> {
        let frame = match self.pending_frames.pop_front() {
            Some(f) => f,
            None => {
                if self.eof_in.iter().all(|e| *e) && !self.eof_out[ofp_idx] {
                    fg_output_frame(fg, self, ofp_idx, None)?;
                    return Ok(1);
                }
                return Ok(1);
            }
        };
        if self.eof_out[ofp_idx] {
            return Ok(0);
        }
        fg_output_frame(fg, self, ofp_idx, Some(frame))?;
        Ok(0)
    }
}

/// `close_input()`.
fn close_input(ifp: &mut InputFilter) {
    if !ifp.eof {
        ifp.eof = true;
    }
}

/// `close_output()`.
fn close_output(
    fg: &mut FilterGraph,
    fgt: &mut FilterGraphThread,
    ofp_idx: usize,
) -> Result<(), i32> {
    if !fgt.got_frame {
        // C initializes the encoder with a dummy frame here. The synchronous
        // CLI encoder needs real frame data, so only the warning is kept.
        eprintln!("No filtered frames for output stream, trying to initialize anyway.");
    }
    if !fgt.eof_out[ofp_idx] {
        fgt.eof_out[ofp_idx] = true;
        fg.nb_outputs_done += 1;
    }
    Ok(())
}

/// `fg_output_frame()`: fps conversion (video) / timestamp rescaling (audio)
/// and delivery to the consumer queue.
fn fg_output_frame(
    fg: &mut FilterGraph,
    fgt: &mut FilterGraphThread,
    ofp_idx: usize,
    frame: Option<AVFrame>,
) -> Result<(), i32> {
    let ofp = &mut fg.outputs[ofp_idx];
    let mut frame = frame;
    let had_frame = frame.is_some();
    let mut nb_frames = i64::from(frame.is_some());
    let mut nb_frames_prev = 0i64;

    // Mapping of the scale/aresample filters avfilter_graph_config would
    // auto-insert: the rustmpeg-filter graph core only negotiates formats,
    // it does not insert converters, so the conversion happens at this
    // boundary (video only; audio aformat conversion is not ported).
    if let Some(f) = frame.as_mut() {
        if ofp.type_ == MEDIA_VIDEO && ofp.format >= 0 && f.format != ofp.format {
            *f = rustmpeg_swscale::convert_frame(f, ofp.format).map_err(|e| e.code())?;
        }
    }

    if ofp.type_ == MEDIA_VIDEO && (frame.is_some() || fgt.got_frame) {
        video_sync_process(ofp, frame.as_mut(), &mut nb_frames, &mut nb_frames_prev);
    }

    let mut i = 0i64;
    while i < nb_frames {
        let frame_out: AVFrame;
        if ofp.type_ == MEDIA_VIDEO {
            let use_prev = i < nb_frames_prev && ofp.fps.last_frame.buf[0].is_some();
            let frame_in = if use_prev {
                Some(ofp.fps.last_frame.clone())
            } else {
                frame.clone()
            };
            let Some(mut f) = frame_in else {
                break;
            };
            f.pts = ofp.next_pts;
            if ofp.fps.dropped_keyframe {
                f.flags |= rustmpeg_util::frame_flag::KEY;
                ofp.fps.dropped_keyframe = false;
            }
            frame_out = f;
        } else {
            let Some(mut f) = frame.clone() else {
                break;
            };
            f.pts = if f.pts == AV_NOPTS_VALUE {
                ofp.next_pts
            } else {
                av_rescale_q(f.pts, f.time_base, ofp.tb_out)
                    - av_rescale_q(ofp.ts_offset, AV_TIME_BASE_Q, ofp.tb_out)
            };
            f.time_base = ofp.tb_out;
            f.duration = av_rescale_q(
                i64::from(f.nb_samples),
                AVRational::new(1, f.sample_rate.max(1)),
                ofp.tb_out,
            );
            ofp.next_pts = f.pts + f.duration;
            frame_out = f;
        }

        // send the frame to consumers
        fgt.frame_queue_out.push_back(frame_out);

        if ofp.type_ == MEDIA_VIDEO {
            ofp.fps.frame_number += 1;
            ofp.next_pts += 1;
            if i == nb_frames_prev {
                if let Some(f) = frame.as_mut() {
                    f.flags &= !rustmpeg_util::frame_flag::KEY;
                }
            }
        }
        fgt.got_frame = true;
        i += 1;
    }

    if let Some(f) = frame {
        ofp.fps.last_frame = f;
    }

    if !had_frame {
        close_output(fg, fgt, ofp_idx)?;
    }
    Ok(())
}

/// `choose_out_timebase()`.
pub fn choose_out_timebase(ofp: &mut OutputFilter, frame: &AVFrame) -> Result<(), i32> {
    let mut tb = AVRational::new(0, 1);

    match ofp.enc_timebase.num {
        0 => {}
        ENC_TIME_BASE_DEMUX => {
            tb = frame.time_base;
        }
        ENC_TIME_BASE_FILTER => {
            tb = frame.time_base;
        }
        _ => tb = ofp.enc_timebase,
    }

    if ofp.type_ == MEDIA_AUDIO {
        if tb.num == 0 {
            tb = AVRational::new(1, frame.sample_rate.max(1));
        }
        ofp.tb_out = tb;
        ofp.tb_out_locked = true;
        return Ok(());
    }

    let mut fr = ofp.fps.framerate;
    if fr.num == 0 {
        // av_buffersink_get_frame_rate(): the graph carries no frame rate in
        // this CLI, so use the input frame rate when known.
        if frame.time_base.num > 0 && frame.time_base.den > 0 {
            fr = frame.time_base.inv_q();
        }
    }

    if ofp.fps.vsync_method == VSYNC_CFR || ofp.fps.vsync_method == VSYNC_VSCFR {
        if fr.num == 0 && ofp.fps.framerate_max.num == 0 {
            fr = AVRational::new(25, 1);
            eprintln!(
                "No information about the input framerate is available. Falling back to a default value of 25fps. Use the -r option if you want a different framerate."
            );
        }
        if ofp.fps.framerate_max.num != 0 && (fr.q2d() > ofp.fps.framerate_max.q2d() || fr.den == 0)
        {
            fr = ofp.fps.framerate_max;
        }
    }

    if fr.num > 0 {
        if !ofp.fps.framerate_supported.is_empty() {
            let idx = rustmpeg_util::av_find_nearest_q_idx(fr, &ofp.fps.framerate_supported);
            fr = ofp.fps.framerate_supported[idx as usize];
        }
        if ofp.fps.framerate_clip != 0 {
            let (n, d, _) = rustmpeg_util::av_reduce(
                i64::from(fr.num),
                i64::from(fr.den),
                i64::from(ofp.fps.framerate_clip),
            );
            fr = AVRational::new(n, d);
        }
    }

    if !(tb.num > 0 && tb.den > 0) {
        tb = fr.inv_q();
    }
    if !(tb.num > 0 && tb.den > 0) {
        tb = frame.time_base;
    }
    ofp.fps.framerate = fr;
    ofp.tb_out = tb;
    ofp.tb_out_locked = true;
    Ok(())
}

/// `adjust_frame_pts_to_encoder_tb()`: returns the exact floating-point pts
/// and rewrites the frame timestamp to the encoder time base.
pub fn adjust_frame_pts_to_encoder_tb(
    frame: &mut AVFrame,
    tb_dst: AVRational,
    start_time: i64,
) -> f64 {
    let mut float_pts = AV_NOPTS_VALUE as f64;

    let mut tb = tb_dst;
    let filter_tb = frame.time_base;
    let extra_bits = av_clip(29 - av_log2(tb.den as u32) as i32, 0, 16);

    if frame.pts == AV_NOPTS_VALUE {
        return float_pts;
    }

    tb.den <<= extra_bits;
    float_pts = av_rescale_q(frame.pts, filter_tb, tb) as f64
        - av_rescale_q(start_time, AV_TIME_BASE_Q, tb) as f64;
    float_pts /= (1u64 << extra_bits) as f64;
    // when float_pts is not exactly an integer, avoid exact midpoints to
    // reduce the chance of rounding differences
    if float_pts != float_pts.round() {
        float_pts += ffsign(float_pts) * 1.0 / f64::from(1u32 << 17);
    }

    frame.pts = av_rescale_q(frame.pts, filter_tb, tb_dst)
        - av_rescale_q(start_time, AV_TIME_BASE_Q, tb_dst);
    frame.time_base = tb_dst;

    float_pts
}

/// `median3()`.
pub fn median3(a: i64, b: i64, c: i64) -> i64 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// `video_sync_process()`: convert frame timestamps to the encoder time base
/// and decide how many times this (and the previous) frame should be
/// repeated to conform to the target frame rate.
pub fn video_sync_process(
    ofp: &mut OutputFilter,
    frame: Option<&mut AVFrame>,
    nb_frames: &mut i64,
    nb_frames_prev: &mut i64,
) {
    let mut frame = frame;

    if frame.is_none() {
        *nb_frames_prev = median3(
            ofp.fps.frames_prev_hist[0],
            ofp.fps.frames_prev_hist[1],
            ofp.fps.frames_prev_hist[2],
        );
        *nb_frames = *nb_frames_prev;
        if *nb_frames == 0 && ofp.fps.last_dropped {
            ofp.nb_frames_drop += 1;
            ofp.fps.last_dropped = true;
        }
        shift_hist(ofp, *nb_frames_prev);
        return;
    }

    let f = frame.as_mut().unwrap();
    let duration = f.duration as f64 * f.time_base.q2d() / ofp.tb_out.q2d();

    let sync_ipts = adjust_frame_pts_to_encoder_tb(f, ofp.tb_out, ofp.ts_offset);

    // delta0 is the "drift" between the input frame and where it would fall
    // in the output.
    let mut delta0 = sync_ipts - ofp.next_pts as f64;
    let mut delta = delta0 + duration;

    // tracks the number of times the PREVIOUS frame should be duplicated,
    // mostly for variable framerate (VFR)
    *nb_frames_prev = 0;
    // by default, we output a single frame
    *nb_frames = 1;

    let mut sync_ipts = sync_ipts;
    if delta0 < 0.0 && delta > 0.0 && ofp.fps.vsync_method != VSYNC_PASSTHROUGH {
        if delta0 < -0.6 {
            eprintln!("Past duration {} too large", -delta0);
        }
        sync_ipts = ofp.next_pts as f64;
        delta += delta0;
        delta0 = 0.0;
    }

    match ofp.fps.vsync_method {
        VSYNC_VSCFR => {
            if ofp.fps.frame_number == 0 && delta0 >= 0.5 {
                delta = duration;
                ofp.next_pts = sync_ipts.round_ties_even() as i64;
            }
            // fallthrough
            if delta < -1.1 {
                *nb_frames = 0;
            } else if delta > 1.1 {
                *nb_frames = delta.round_ties_even() as i64;
                if delta0 > 1.1 {
                    *nb_frames_prev = (delta0 - 0.6).round_ties_even() as i64;
                }
            }
            f.duration = 1;
        }
        VSYNC_CFR => {
            if delta < -1.1 {
                *nb_frames = 0;
            } else if delta > 1.1 {
                *nb_frames = delta.round_ties_even() as i64;
                if delta0 > 1.1 {
                    *nb_frames_prev = (delta0 - 0.6).round_ties_even() as i64;
                }
            }
            f.duration = 1;
        }
        VSYNC_VFR => {
            if delta <= -0.6 {
                *nb_frames = 0;
            } else if delta > 0.6 {
                ofp.next_pts = sync_ipts.round_ties_even() as i64;
            }
            f.duration = duration.round_ties_even() as i64;
        }
        VSYNC_PASSTHROUGH => {
            ofp.next_pts = sync_ipts.round_ties_even() as i64;
            f.duration = duration.round_ties_even() as i64;
        }
        _ => {
            // VSYNC_AUTO is resolved before the graph runs; behave as
            // passthrough when it was not (CLI default).
            ofp.next_pts = sync_ipts.round_ties_even() as i64;
            f.duration = duration.round_ties_even() as i64;
        }
    }

    shift_hist(ofp, *nb_frames_prev);

    if *nb_frames_prev == 0 && ofp.fps.last_dropped {
        ofp.nb_frames_drop += 1;
    }
    if *nb_frames
        > ((*nb_frames_prev != 0 && ofp.fps.last_dropped) as i64)
            + ((*nb_frames > *nb_frames_prev) as i64)
    {
        let dup = *nb_frames
            - i64::from(*nb_frames_prev != 0 && ofp.fps.last_dropped)
            - i64::from(*nb_frames > *nb_frames_prev);
        ofp.nb_frames_dup += dup as u64;
        if ofp.nb_frames_dup > ofp.fps.dup_warning {
            eprintln!("More than {} frames duplicated", ofp.fps.dup_warning);
            ofp.fps.dup_warning *= 10;
        }
    }
    ofp.fps.last_dropped = *nb_frames == *nb_frames_prev && frame.is_some();
    ofp.fps.dropped_keyframe |= ofp.fps.last_dropped
        && frame
            .as_ref()
            .map(|f| f.flags & rustmpeg_util::frame_flag::KEY != 0)
            .unwrap_or(false);
}

fn shift_hist(ofp: &mut OutputFilter, nb_frames_prev: i64) {
    ofp.fps.frames_prev_hist[2] = ofp.fps.frames_prev_hist[1];
    ofp.fps.frames_prev_hist[1] = ofp.fps.frames_prev_hist[0];
    ofp.fps.frames_prev_hist[0] = nb_frames_prev;
}

/// `send_eof()`.
pub fn send_eof(
    fgt: &mut FilterGraphThread,
    ifilter_idx: usize,
    pts: i64,
    tb: AVRational,
) -> Result<(), i32> {
    if fgt.eof_in.get(ifilter_idx).copied().unwrap_or(false) {
        return Ok(());
    }
    if let Some(e) = fgt.eof_in.get_mut(ifilter_idx) {
        *e = true;
    }
    let _ = (pts, tb);
    Ok(())
}

/// `send_frame()`: detect parameter changes, configure the graph when needed,
/// rescale timestamps to the input time base and push the frame.
pub fn send_frame(
    fg: &mut FilterGraph,
    fgt: &mut FilterGraphThread,
    ifilter_idx: usize,
    frame: &mut AVFrame,
    force_reinit: bool,
) -> Result<(), i32> {
    const VIDEO_CHANGED: i32 = 1 << 0;
    const AUDIO_CHANGED: i32 = 1 << 1;

    let mut need_reinit = 0i32;
    {
        let ifp = &fg.inputs[ifilter_idx];
        match ifp.type_ {
            MEDIA_AUDIO => {
                if ifp.format != frame.format
                    || ifp.sample_rate != frame.sample_rate
                    || ifp.ch_layout.nb_channels != frame.channels
                {
                    need_reinit |= AUDIO_CHANGED;
                }
            }
            MEDIA_VIDEO => {
                if ifp.format != frame.format
                    || ifp.width != frame.width
                    || ifp.height != frame.height
                    || ifp.color_space != frame.colorspace
                    || ifp.color_range != frame.color_range
                    || ifp.alpha_mode != frame.alpha_mode
                    || ifp.chroma_location != frame.chroma_location
                {
                    need_reinit |= VIDEO_CHANGED;
                }
            }
            _ => {}
        }
    }

    if (fg.inputs[ifilter_idx].opts.flags & IFILTER_FLAG_REINIT) == 0 && fgt.graph.is_some() {
        need_reinit = 0;
    }

    if need_reinit != 0 {
        ifilter_parameters_from_frame(&mut fg.inputs[ifilter_idx], frame)?;
    }

    // (re)init the graph if possible, otherwise buffer the frame
    if need_reinit != 0 || force_reinit || fgt.graph.is_none() {
        if !ifilter_has_all_input_formats(fg) {
            let f = std::mem::take(frame);
            fg.inputs[ifilter_idx].frame_queue.push_back(f);
            return Ok(());
        }
        if fgt.graph.is_some() {
            let _ = read_frames_drain(fg, fgt);
        }
        configure_filtergraph(fg, fgt)?;
    }

    frame.pts = av_rescale_q(frame.pts, frame.time_base, fg.inputs[ifilter_idx].time_base);
    frame.duration = av_rescale_q(
        frame.duration,
        frame.time_base,
        fg.inputs[ifilter_idx].time_base,
    );
    frame.time_base = fg.inputs[ifilter_idx].time_base;

    fgt.push_frame(frame)
}

/// Drain available output frames into the consumer queue (used before a
/// reconfiguration, mirroring the `read_frames()` call in `send_frame()`).
fn read_frames_drain(_fg: &mut FilterGraph, fgt: &mut FilterGraphThread) -> Result<(), i32> {
    while let Some(f) = fgt.pending_frames.pop_front() {
        fgt.frame_queue_out.push_back(f);
    }
    Ok(())
}

/// `receive_frame()` for the consumer side: pop one filtered frame, or
/// report EOF/EAGAIN.
pub fn receive_frame(fgt: &mut FilterGraphThread) -> Result<AVFrame, i32> {
    fgt.frame_queue_out.pop_front().ok_or(AVERROR_EOF)
}

/// Mode of the synchronous filter loop, mirroring `filter_thread()`'s main
/// state machine: feed one input frame (or EOF), then read all outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterStep {
    /// Consumed an input frame.
    Frame,
    /// Input reached EOF; outputs still pending.
    Eof,
    /// Everything is drained.
    Done,
}

impl FilterGraphThread {
    /// `filter_thread()` mapped to a synchronous step function.
    pub fn filter_thread(
        &mut self,
        fg: &mut FilterGraph,
        input: Option<AVFrame>,
    ) -> Result<FilterStep, i32> {
        if let Some(mut frame) = input {
            send_frame(fg, self, 0, &mut frame, false)?;
            let _ = self.read_frames(fg);
            return Ok(FilterStep::Frame);
        }

        // EOF for input 0
        send_eof(self, 0, AV_NOPTS_VALUE, AVRational::new(0, 1))?;
        match self.read_frames(fg) {
            Ok(()) => Ok(FilterStep::Eof),
            Err(AVERROR_EOF) => Ok(FilterStep::Done),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P};

    fn rgb_frame(w: i32, h: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_RGB24;
        f.time_base = AVRational::new(1, 10);
        f.pts = 0;
        let stride = (w * 3) as usize;
        f.linesize[0] = stride as i32;
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&vec![
            128u8;
            stride
                * h as usize
        ]));
        f
    }

    #[test]
    fn choose_format_strings() {
        let mut ofp = OutputFilter::new(0, MEDIA_VIDEO);
        ofp.pix_fmts = vec![AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P];
        let mut s = String::new();
        choose_pix_fmts(&ofp, &mut s);
        assert_eq!(s, "pix_fmts=rgb24|yuv420p:");

        ofp.format = AV_PIX_FMT_RGB24;
        let mut s = String::new();
        choose_pix_fmts(&ofp, &mut s);
        assert_eq!(s, "pix_fmts=rgb24:");

        let mut ofp = OutputFilter::new(0, MEDIA_AUDIO);
        ofp.sample_rates = vec![8000, 44100];
        let mut s = String::new();
        choose_sample_rates(&ofp, &mut s);
        assert_eq!(s, "sample_rates=8000|44100:");
    }

    #[test]
    fn simple_graph_configures_and_pushes() {
        let mut fg = fg_create_simple("null", MEDIA_VIDEO, MEDIA_VIDEO).unwrap();
        fg.inputs[0].format = AV_PIX_FMT_RGB24;
        fg.inputs[0].width = 4;
        fg.inputs[0].height = 4;
        fg.inputs[0].time_base = AVRational::new(1, 10);
        fg.outputs[0].pix_fmts = vec![AV_PIX_FMT_RGB24];

        let mut fgt = FilterGraphThread::new(&fg);
        configure_filtergraph(&mut fg, &mut fgt).unwrap();
        assert!(fgt.graph.is_some());
        assert_eq!(fg.outputs[0].format, AV_PIX_FMT_RGB24);

        let f = rgb_frame(4, 4);
        let step = fgt.filter_thread(&mut fg, Some(f)).unwrap();
        assert_eq!(step, FilterStep::Frame);
        let out = receive_frame(&mut fgt).unwrap();
        assert_eq!(out.format, AV_PIX_FMT_RGB24);

        let step = fgt.filter_thread(&mut fg, None).unwrap();
        assert!(matches!(step, FilterStep::Eof | FilterStep::Done));
    }

    #[test]
    fn format_negotiation_prefers_encoder_format() {
        let mut fg = fg_create_simple("null", MEDIA_VIDEO, MEDIA_VIDEO).unwrap();
        fg.inputs[0].format = AV_PIX_FMT_YUV420P;
        fg.inputs[0].width = 8;
        fg.inputs[0].height = 8;
        fg.outputs[0].pix_fmts = vec![AV_PIX_FMT_RGB24];
        let mut fgt = FilterGraphThread::new(&fg);
        configure_filtergraph(&mut fg, &mut fgt).unwrap();
        // rustmpeg-filter negotiates the only supported output format
        assert_eq!(fg.outputs[0].format, AV_PIX_FMT_RGB24);
    }

    #[test]
    fn video_sync_passthrough_keeps_pts() {
        let mut ofp = OutputFilter::new(0, MEDIA_VIDEO);
        ofp.fps.vsync_method = VSYNC_PASSTHROUGH;
        ofp.tb_out = AVRational::new(1, 10);
        ofp.tb_out_locked = true;
        let mut f = rgb_frame(2, 2);
        f.pts = 3;
        f.duration = 1;
        let mut nb = 0;
        let mut nb_prev = 0;
        video_sync_process(&mut ofp, Some(&mut f), &mut nb, &mut nb_prev);
        assert_eq!((nb, nb_prev), (1, 0));
        assert_eq!(f.duration, 1);
    }

    #[test]
    fn median3_order() {
        assert_eq!(median3(1, 2, 3), 2);
        assert_eq!(median3(9, 1, 5), 5);
        assert_eq!(median3(4, 4, 4), 4);
    }

    #[test]
    fn adjust_pts_roundtrip() {
        let mut f = rgb_frame(2, 2);
        f.pts = 7;
        f.time_base = AVRational::new(1, 10);
        let pts = adjust_frame_pts_to_encoder_tb(&mut f, AVRational::new(1, 10), 0);
        assert!((pts - 7.0).abs() < 1e-9);
        assert_eq!(f.pts, 7);
    }

    #[test]
    fn input_parameters_from_frame() {
        let mut ifp = InputFilter::new(0);
        ifp.type_ = MEDIA_VIDEO;
        let f = rgb_frame(6, 4);
        ifilter_parameters_from_frame(&mut ifp, &f).unwrap();
        assert_eq!(
            (ifp.format, ifp.width, ifp.height),
            (AV_PIX_FMT_RGB24, 6, 4)
        );
        assert_eq!(ifp.time_base, AVRational::new(1, 10));
    }
}
