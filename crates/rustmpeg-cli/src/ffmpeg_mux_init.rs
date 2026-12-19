//! Port of `fftools/ffmpeg_mux_init.c` from FFmpeg release/9.1.
//!
//! The C file builds every output file: it allocates `OutputStream`/
//! `MuxStream` objects, performs stream mapping (manual `-map` and automatic
//! per-type selection), initializes `AVCodecContext`s, copies codec
//! parameters, metadata, dispositions and forced-keyframe state. This CLI is
//! synchronous and uses the local `AVFormatContext`/`AVStream`/
//! `AVCodecParameters` model plus the `ffmpeg_enc`/`ffmpeg_filter` ports, so
//! the port keeps the *object model and function structure* while mapping
//! the libav infrastructure:
//!
//! | ffmpeg_mux_init.c                    | here                                        |
//! |--------------------------------------|---------------------------------------------|
//! | `OutputStream`                       | [`OutputStream`] (embedded in [`MuxStream`])|
//! | `MuxStream`                          | [`MuxStream`]                               |
//! | `OutputFile`                         | [`OutputFile`]                              |
//! | `Muxer`                              | [`Muxer`] (owns `AVFormatContext`)          |
//! | `AVStream *st`                       | index into `mux.fc.streams`                  |
//! | `InputStream *ist`                   | [`InputStreamRef`] into [`crate::ffmpeg_demux`] |
//! | `AVCodec *`                          | [`CodecDesc`] (id/name/type/supported formats) |
//! | `AVCodecContext *enc_ctx`             | `ffmpeg_enc::Encoder::enc_ctx` (`AVCodecParameters`) |
//! | `enc_alloc()`                        | `ffmpeg_enc::Encoder::alloc`                 |
//! | `AVDictionary`                       | `rustmpeg_util::opt::AVDictionary`           |
//! | `Scheduler`, `sch_*`                 | plain indices/queues on [`Muxer`]            |
//! | `avformat_alloc_output_context2`      | caller selects the muxer; `of_open` takes `format_name` + `&mut dyn OutputFormat` |
//! | `AVProgram`/`AVChapter`              | local stand-ins in this crate (format-core has no such objects) |
//! | stream groups / IAMF / stereo3d side data | parsed or documented where the local model has no field |
//!
//! Ported literally: `check_opt_bitexact`, `choose_encoder`, `get_line`,
//! `get_preset_file_2`, `enc_stats_get_file`, `of_enc_stats_close`,
//! `unescape`, `enc_stats_init`, `mux_stream_alloc`, `ost_get_filters`,
//! `parse_matrix_coeffs`, `pixfmt_in_list`, `choose_pixel_fmt`,
//! `pix_fmt_parse`, `parse_stereo3d_type`, `check_stereo3d_leftovers`,
//! `new_stream_video`/`new_stream_audio`/`new_stream_subtitle` (for the
//! parameters the local model carries), `ost_bind_filter`'s option
//! derivation, `streamcopy_init`, `set_encoder_id`, `ost_add`,
//! `map_auto_video`/`map_auto_audio`/`map_auto_subtitle`/`map_auto_data`,
//! `map_manual`, `of_add_attachments`, `create_streams`,
//! `setup_sync_queues`, `of_add_programs`, `parse_meta_type`,
//! `of_add_metadata`, `copy_chapters`, `copy_metadata`,
//! `reenc_delete_stale_metadata` (+ key table), `copy_meta`,
//! `set_dispositions`, `parse_forced_key_frames`, `process_forced_keyframes`,
//! `mux_alloc` and the non-threaded parts of `of_open`.
//!
//! ## Documented limits
//!
//! * Encoder/channel/filter capability queries (`avcodec_get_supported_config`,
//!   `AVCodec::capabilities`) are static descriptions here ([`CodecDesc`]).
//! * `AVCodecContext` AVOptions are applied to `AVCodecParameters` fields only;
//!   the rest stay in `Encoder::encoder_opts` for the codec factory.
//! * Bitstream filters are parsed but not executed (`rustmpeg-bsf` is not
//!   linked into this CLI), exactly as in the demux port.
//! * hwaccel, threading, sub2video, IAMF groups and stereo3d *side data* are
//!   not modelled; stereo3d layout strings are still parsed and stored.

// The ported fftools API surface is intentionally larger than the current
// binary call sites (upstream keeps the same split between always-present
// helpers and conditionally used ones).
#![allow(dead_code)]

use std::collections::BTreeMap;

use rustmpeg_codec_core::codec_desc::{
    avcodec_descriptor_get, avcodec_get_name,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{flags as fmt_flags, AVFormatContext, OutputFormat};
use rustmpeg_util::opt::{
    av_dict_copy, av_dict_get, av_dict_iterate, av_dict_parse_string, av_dict_set, AVDictionary,
    AVDictionaryEntry, AV_DICT_DONT_OVERWRITE, AV_DICT_IGNORE_SUFFIX, AV_DICT_MATCH_CASE,
    AV_DICT_MULTIKEY,
};
use rustmpeg_util::{
    av_add_q, av_mul_q, av_parse_ratio, av_parse_time, av_parse_video_rate, av_parse_video_size,
    av_rescale_q, averror, av_pix_fmt_from_name, av_pix_fmt_name, av_get_sample_fmt,
    AVPacket, AVRational, AV_NOPTS_VALUE,
};

/// `av_inv_q()` (not re-exported by rustmpeg-util's root).
fn av_inv_q(q: AVRational) -> AVRational {
    q.inv_q()
}

use crate::ffmpeg_demux::{
    check_stream_specifier, media_type_string, opt_match_per_stream_dbl,
    opt_match_per_stream_int, opt_match_per_stream_str, AV_TIME_BASE, AV_TIME_BASE_Q, Demuxer,
};
use crate::ffmpeg_enc::{Encoder, EncStats, EncStatsComponent, EncStatsType, KeyframeForceCtx,
    FKF_N, FKF_N_FORCED, FKF_PREV_FORCED_N, FKF_PREV_FORCED_T, KF_FORCE_SCD_METADATA,
    KF_FORCE_SOURCE, FORCED_KEYFRAMES_CONST_NAMES};
use crate::ffmpeg_filter::{
    self, FilterGraph, OutputFilter, OFILTER_FLAG_AUTOSCALE,
    OFILTER_FLAG_DISABLE_CONVERT, VSYNC_AUTO, VSYNC_CFR, VSYNC_PASSTHROUGH, VSYNC_VFR, VSYNC_VSCFR,
};
use crate::opts::{MetadataOpt, OutputFile as OptOutputFile, SpecMap};

/// `INT64_MAX`.
pub const INT64_MAX: i64 = i64::MAX;

const AVERROR_EINVAL: i32 = averror(22);
const AVERROR_ENOMEM: i32 = averror(12);
const AVERROR_ENOSYS: i32 = averror(38);
const AVERROR_EIO: i32 = averror(5);
const AVERROR_ERANGE: i32 = averror(34);


/// `AVFMT_FLAG_BITEXACT` (libavformat/avformat.h) is modelled in
/// `rustmpeg-format-core::context::flags`.
const AVFMT_FLAG_BITEXACT: i32 = fmt_flags::BITEXACT;

/// `DEFAULT_PASS_LOGFILENAME_PREFIX`.
pub const DEFAULT_PASS_LOGFILENAME_PREFIX: &str = "ffmpeg2pass";

/// `LIBAVCODEC_IDENT` for this build (upstream: "Lavc" FFMPEG_VERSION).
pub const LIBAVCODEC_IDENT: &str = "Lavc63.0.100";

/// `AVChapter` (avformat.h) as a local stand-in: `rustmpeg-format-core`'s
/// `AVFormatContext` does not model chapters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVChapter {
    pub id: i64,
    pub time_base: AVRational,
    pub start: i64,
    pub end: i64,
    pub metadata: Vec<(String, String)>,
}

/// `AVProgram` (avformat.h) as a local stand-in.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVProgram {
    pub id: i32,
    pub stream_indexes: Vec<usize>,
    pub metadata: Vec<(String, String)>,
}

/// Reference to a demuxed input stream: `(input file, stream)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputStreamRef {
    pub file: usize,
    pub stream: usize,
}

/// Reference to an `OutputFilter` inside a [`FilterGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputFilterRef {
    pub fg: usize,
    pub idx: usize,
}

/// `OutputStream` (ffmpeg.h). Pointer members become indices.

pub struct OutputStream {
    pub type_: i32,
    /// Parent muxer: index into the caller's muxer list.
    pub file: usize,
    pub index: usize,
    /// Input stream that is the source for this output stream.
    pub ist: Option<InputStreamRef>,
    /// `st`: index into `Muxer::fc.streams`.
    pub st: usize,
    pub enc: Option<Encoder>,
    pub bitexact: bool,
    pub bits_per_raw_sample: i32,
    pub frame_aspect_ratio: AVRational,
    pub kf: KeyframeForceCtx,
    /// Simple filtergraph feeding this stream.
    pub fg_simple: Option<usize>,
    pub filter: Option<OutputFilterRef>,
    pub attachment_filename: Option<String>,
    pub packets_written: u64,
    pub quality: i32,
    pub enc_stats_pre: Option<EncStats>,
    pub enc_stats_post: Option<EncStats>,
    pub fix_sub_duration_heartbeat: bool,
    /// `-pass` flags applied to the encoder context.
    pub pass1: bool,
    pub pass2: bool,
    pub stats_in: Option<String>,
    pub logfile: Option<std::path::PathBuf>,
    pub logfile_prefix: Option<String>,
    /// `av_dict_set(&ost->st->metadata, "encoder", ...)` target (written to
    /// the stream metadata at the end of `ost_add`).
    pub encoder_id: Option<String>,
    /// Derived filter options consumed by the pipeline ([`OutputFilterOptions`]).
    pub filter_opts: Option<OutputFilterOptions>,
}

impl OutputStream {
    #[must_use]
    pub fn new(file: usize, index: usize, type_: i32) -> Self {
        Self {
            type_,
            file,
            index,
            ist: None,
            st: index,
            enc: None,
            bitexact: false,
            bits_per_raw_sample: 0,
            frame_aspect_ratio: AVRational::new(0, 1),
            kf: KeyframeForceCtx::default(),
            fg_simple: None,
            filter: None,
            attachment_filename: None,
            packets_written: 0,
            quality: 0,
            enc_stats_pre: None,
            enc_stats_post: None,
            fix_sub_duration_heartbeat: false,
            pass1: false,
            pass2: false,
            stats_in: None,
            logfile: None,
            logfile_prefix: None,
            encoder_id: None,
            filter_opts: None,
        }
    }
}

/// `OutputFilterOptions` (ffmpeg.h), the subset carried by this CLI.
#[derive(Debug, Clone, Default)]
pub struct OutputFilterOptions {
    pub name: String,
    pub format: i32,
    pub width: i32,
    pub height: i32,
    pub color_space: i32,
    pub color_range: i32,
    pub alpha_mode: i32,
    pub chroma_location: i32,
    pub vsync_method: i32,
    pub frame_rate: AVRational,
    pub max_frame_rate: AVRational,
    pub sample_rate: i32,
    pub ch_layout: rustmpeg_util::AVChannelLayout,
    pub pix_fmts: Vec<i32>,
    pub sample_fmts: Vec<i32>,
    pub sample_rates: Vec<i32>,
    pub ch_layouts: Vec<rustmpeg_util::AVChannelLayout>,
    pub output_tb: AVRational,
    pub trim_start_us: i64,
    pub trim_duration_us: i64,
    pub ts_offset: i64,
    pub flags: u32,
    pub nb_threads: i32,
    pub reinit_opts: Option<String>,
}

/// `MuxStream` (ffmpeg_mux.h) with the embedded [`OutputStream`].

pub struct MuxStream {
    pub ost: OutputStream,
    /// Codec parameters for packets submitted to the muxer (before BSF).
    pub par_in: AVCodecParameters,
    pub log_name: String,
    pub bsf_ctx: Option<String>,
    pub bsf_pkt: Option<AVPacket>,
    pub pkt: Option<AVPacket>,
    pub stats: EncStats,
    pub sch_idx: i32,
    pub sch_idx_enc: i32,
    pub sch_idx_src: i32,
    pub sq_idx_mux: i32,
    pub max_frames: i64,
    /// Timestamp from which stream-copied streams should start.
    pub ts_copy_start: i64,
    pub last_mux_dts: i64,
    pub stream_duration: i64,
    pub stream_duration_tb: AVRational,
    pub ts_rescale_delta_last: i64,
    pub data_size_mux: u64,
    pub copy_initial_nonkeyframes: bool,
    pub copy_prior_start: i32,
    pub streamcopy_started: bool,
    pub frame_rate: AVRational,
    pub max_frame_rate: AVRational,
    pub force_fps: bool,
    pub apad: Option<String>,
    pub stereo3d_set: bool,
    pub stereo3d_type: i32,
    /// `Encoder::reinit_opts`: options for a mid-stream encoder reinit.
    pub enc_reinit_opts: Option<String>,
    // Local stores for codec-context fields AVCodecParameters lacks:
    pub intra_matrix: Option<Box<[u16; 64]>>,
    pub inter_matrix: Option<Box<[u16; 64]>>,
    pub chroma_intra_matrix: Option<Box<[u16; 64]>>,
    pub rc_override: Vec<RcOverride>,
}

/// `RcOverride` (avcodec.h).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RcOverride {
    pub start_frame: i32,
    pub end_frame: i32,
    pub qscale: i32,
    pub quality_factor: f32,
}

impl MuxStream {
    #[must_use]
    pub fn new(ost: OutputStream, log_name: String) -> Self {
        Self {
            ost,
            par_in: AVCodecParameters::default(),
            log_name,
            bsf_ctx: None,
            bsf_pkt: None,
            pkt: None,
            stats: EncStats::default(),
            sch_idx: -1,
            sch_idx_enc: -1,
            sch_idx_src: -1,
            sq_idx_mux: -1,
            max_frames: INT64_MAX,
            ts_copy_start: 0,
            last_mux_dts: AV_NOPTS_VALUE,
            stream_duration: 0,
            stream_duration_tb: AVRational::new(0, 1),
            ts_rescale_delta_last: AV_NOPTS_VALUE,
            data_size_mux: 0,
            copy_initial_nonkeyframes: false,
            copy_prior_start: -1,
            streamcopy_started: false,
            frame_rate: AVRational::new(0, 1),
            max_frame_rate: AVRational::new(0, 1),
            force_fps: false,
            apad: None,
            stereo3d_set: false,
            stereo3d_type: 0,
            enc_reinit_opts: None,
            intra_matrix: None,
            inter_matrix: None,
            chroma_intra_matrix: None,
            rc_override: Vec::new(),
        }
    }
}

/// `ms_from_ost()`: `MuxStream` starts with `OutputStream`, so this is the
/// identity in the Rust layout (kept for port parity).
#[must_use]
pub fn ms_from_ost(ms: &MuxStream) -> &MuxStream {
    ms
}

/// `OutputFile` (ffmpeg.h).

pub struct OutputFile {
    pub index: usize,
    pub url: String,
    pub streams: Vec<MuxStream>,
    pub nb_streams: usize,
    /// Desired length of the resulting file in microseconds.
    pub recording_time: i64,
    /// Start time in microseconds.
    pub start_time: i64,
    pub bitexact: bool,
}

impl OutputFile {
    #[must_use]
    pub fn new(index: usize) -> Self {
        Self {
            index,
            url: String::new(),
            streams: Vec::new(),
            nb_streams: 0,
            recording_time: INT64_MAX,
            start_time: AV_NOPTS_VALUE,
            bitexact: false,
        }
    }
}

/// `SyncQueue` (ffmpeg_sched.h) as a plain FIFO description; the scheduler
/// threads become counters here.
#[derive(Debug, Clone, Default)]
pub struct SyncQueue {
    pub buf_size_us: i64,
    pub nb_streams: usize,
    pub eof: bool,
    /// Per-stream head timestamp (AV_TIME_BASE units).
    pub head_ts: Vec<i64>,
    pub head_pkt: Vec<Option<AVPacket>>,
    pub limit_frames: Vec<i64>,
    pub finished: Vec<bool>,
}

impl SyncQueue {
    #[must_use]
    pub fn new(buf_size_us: i64) -> Self {
        Self {
            buf_size_us,
            ..Self::default()
        }
    }

    /// `sq_add_stream()`.
    pub fn add_stream(&mut self, limit: bool) -> i32 {
        let idx = self.nb_streams as i32;
        self.nb_streams += 1;
        self.head_ts.push(AV_NOPTS_VALUE);
        self.head_pkt.push(None);
        self.limit_frames
            .push(if limit { 0 } else { INT64_MAX });
        self.finished.push(false);
        idx
    }

    /// `sq_limit_frames()`.
    pub fn limit_frames(&mut self, stream_idx: i32, frames: i64) {
        if let Some(v) = self.limit_frames.get_mut(stream_idx as usize) {
            *v = frames;
        }
    }
}

/// `Muxer` (ffmpeg_mux.h).

pub struct Muxer {
    pub of: OutputFile,
    pub log_name: String,
    pub fc: AVFormatContext,
    /// `AVFormatContext::oformat` + the opened muxer instance (owned by the
    /// muxer object model; see `ffmpeg_mux`).
    pub mux: Option<Box<dyn OutputFormat>>,
    /// `AVFormatContext::pb`: this CLI muxes into memory and the caller
    /// dumps the bytes once the trailer has been written.
    pub pb: Option<MemoryIo>,
    /// `sch_mux_sub_heartbeat()` sink for `-fix_sub_duration`: the C
    /// scheduler forwards heartbeat packets to the demuxer; the local model
    /// keeps them on the muxer.
    pub sub_heartbeats: Vec<AVPacket>,
    pub sch_idx: i32,
    pub sch_stream_idx: Vec<usize>,
    pub nb_sch_stream_idx: usize,
    pub opts: Option<AVDictionary>,
    pub enc_opts_used: Option<AVDictionary>,
    pub limit_filesize: i64,
    pub last_filesize: i64,
    pub header_written: bool,
    pub sq_enc: Option<SyncQueue>,
    pub sq_mux: Option<SyncQueue>,
    pub sq_pkt: Option<AVPacket>,
    /// Next encoder scheduler index (`sch_add_enc` return values).
    pub next_sch_idx_enc: i32,
    /// Encoder-stats file registry (`enc_stats_files` global in C).
    pub enc_stats_files: EncStatsFiles,
    /// Local stand-ins for the global `filtergraphs` array.
    pub filtergraphs: Vec<FilterGraph>,
    pub chapters: Vec<AVChapter>,
    pub programs: Vec<AVProgram>,
    /// muxer name selected by the caller (`oc->oformat->name`).
    pub format_name: String,
    /// Format-level metadata (`AVFormatContext::metadata` stand-in, see
    /// [`crate::ffmpeg_demux::InputFile::format_metadata`]).
    pub format_metadata: Vec<(String, String)>,
    /// `AVOutputFormat::flags` subset used by the vsync heuristic.
    pub format_flags: MuxFormatFlags,
    /// `AVOutputFormat::codec_tag` table availability (local muxers keep
    /// the input tag, so this is false).
    pub has_codec_tag_table: bool,
}

/// `AVOutputFormat::flags` bits the muxer-init code consults.
#[derive(Debug, Clone, Copy, Default)]
pub struct MuxFormatFlags {
    pub variable_fps: bool,
    pub notimestamps: bool,
    /// `AVFMT_TS_NONSTRICT`: the muxer accepts non-monotonic timestamps.
    /// None of the muxers linked into this CLI sets it in the local model.
    pub ts_nonstrict: bool,
    pub global_header: bool,
    pub fixed_framesize: bool,
    pub nofile: bool,
    pub nostreams: bool,
    pub neednumber: bool,
}

/// Derive the `AVOutputFormat::flags` subset for the muxers this CLI links.
/// Local stand-in for the format registry's flag values.
#[must_use]
pub fn mux_format_flags(format_name: &str) -> MuxFormatFlags {
    match format_name {
        "avi" => MuxFormatFlags {
            variable_fps: true,
            ..Default::default()
        },
        "matroska" | "webm" | "mp4" | "mov" => MuxFormatFlags {
            variable_fps: true,
            ..Default::default()
        },
        "mp3" | "ac3" => MuxFormatFlags {
            notimestamps: true,
            ..Default::default()
        },
        "wav" | "flac" | "tta" | "wv" => MuxFormatFlags::default(),
        "rawvideo" | "image2" | "ppm" | "png" => MuxFormatFlags {
            variable_fps: true,
            notimestamps: true,
            ..Default::default()
        },
        _ => MuxFormatFlags::default(),
    }
}

/// Subset of `OptionsContext` consumed by the muxer-init port, built from one
/// [`OptOutputFile`].
#[derive(Debug, Clone, Default)]
pub struct MuxOptions {
    pub start_time: i64,
    pub stop_time: i64,
    pub recording_time: i64,
    pub limit_filesize: i64,
    pub shortest: bool,
    pub shortest_buf_duration: f32,
    pub bitexact: bool,
    pub format: Option<String>,
    pub stream_maps: Vec<String>,
    pub attachments: Vec<String>,
    /// `-vf`/`-af`/`-filter` chains (specifiers are lost by the local parser).
    pub filters: Vec<String>,
    pub chapters_input_file: i32,
    pub video_disable: bool,
    pub audio_disable: bool,
    pub subtitle_disable: bool,
    pub data_disable: bool,
    pub metadata: Vec<MetadataOpt>,
    /// All per-file/per-stream options: `name[:specifier] -> value`.
    pub options: SpecMap,
}

impl MuxOptions {
    /// Fill the muxer's slice of `OptionsContext` from a parsed output group.
    #[must_use]
    pub fn from_output_file(out: &OptOutputFile) -> Self {
        let o = &out.options;
        let mut m = Self {
            start_time: get_time_us(o, "ss").unwrap_or(AV_NOPTS_VALUE),
            stop_time: get_time_us(o, "to").unwrap_or(INT64_MAX),
            recording_time: get_time_us(o, "t").unwrap_or(INT64_MAX),
            // ffmpeg_opt.c initializes limit_filesize to UINT64_MAX.
            limit_filesize: o.get("fs").and_then(|v| v.parse().ok()).unwrap_or(INT64_MAX),
            shortest: get_bool(o, "shortest").unwrap_or(false),
            shortest_buf_duration: o
                .get("shortest_buf_duration")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0),
            bitexact: get_bool(o, "bitexact").unwrap_or(false),
            format: out.format.clone(),
            stream_maps: out.maps.clone(),
            attachments: o
                .iter()
                .filter(|(k, _)| k.split(':').next() == Some("attach"))
                .map(|(_, v)| v.clone())
                .collect(),
            filters: out.filters.clone(),
            chapters_input_file: o
                .get("map_chapters")
                .map(|v| v.parse().unwrap_or(i32::MAX))
                .unwrap_or(i32::MAX),
            video_disable: get_bool(o, "vn").unwrap_or(false),
            audio_disable: get_bool(o, "an").unwrap_or(false),
            subtitle_disable: get_bool(o, "sn").unwrap_or(false),
            data_disable: get_bool(o, "dn").unwrap_or(false),
            metadata: out.metadata.clone(),
            options: o.clone(),
        };
        if m.start_time == 0 && !o.contains_key("ss") {
            m.start_time = AV_NOPTS_VALUE;
        }
        if m.stop_time == 0 && !o.contains_key("to") {
            m.stop_time = INT64_MAX;
        }
        if m.recording_time == 0 && !o.contains_key("t") {
            m.recording_time = INT64_MAX;
        }
        // Typed parser fields are folded back into the option map so the
        // `opt_match_per_stream*()` helpers see one dictionary like
        // OptionsContext's SpecifierOptLists do upstream.
        for (spec, v) in &out.codecs {
            let key = if spec == "s" {
                "c".to_string()
            } else {
                format!("c:{spec}")
            };
            m.options.insert(key, v.clone());
        }
        for (spec, v) in &out.bitrates {
            m.options.insert(format!("b:{spec}"), v.clone());
        }
        if let Some(pf) = &out.pix_fmt {
            m.options.insert("pix_fmt".to_string(), pf.clone());
        }
        if let Some(sf) = &out.sample_fmt {
            m.options.insert("sample_fmt".to_string(), sf.clone());
        }
        m
    }

    /// Options with the given name, as `(specifier, value)` pairs in parse
    /// order (`SpecifierOptList` equivalent).
    #[must_use]
    pub fn opt_list(&self, name: &str) -> Vec<(String, String)> {
        self.options
            .iter()
            .filter_map(|(k, v)| {
                let (base, spec) = match k.find(':') {
                    Some(p) => (&k[..p], &k[p + 1..]),
                    None => (k.as_str(), ""),
                };
                if base == name {
                    Some((spec.to_string(), v.clone()))
                } else {
                    None
                }
            })
            .collect()
    }
}

fn get_bool(m: &SpecMap, key: &str) -> Option<bool> {
    m.get(key).map(|v| {
        !matches!(v.as_str(), "0" | "false" | "False" | "no" | "off")
    })
}

fn get_time_us(m: &SpecMap, key: &str) -> Option<i64> {
    let s = m.get(key)?;
    let mut t = 0i64;
    if av_parse_time(&mut t, s, true) < 0 {
        None
    } else {
        Some(t)
    }
}

// ---------------------------------------------------------------------
// Encoder selection

/// `AVCodec` subset: id/name/type plus the static format lists this CLI's
/// encoders advertise.
#[derive(Debug, Clone)]
pub struct CodecDesc {
    pub id: i32,
    pub name: &'static str,
    pub type_: i32,
    pub pix_fmts: Vec<i32>,
    pub sample_fmts: Vec<i32>,
    pub sample_rates: Vec<i32>,
}

/// `avcodec_find_encoder()` over the encoders linked into this CLI
/// (documented in the module header).
#[must_use]
pub fn find_encoder(name: &str, _type_: i32) -> Option<CodecDesc> {
    if let Some((id, sample_fmt, _tag)) = crate::transcode::codec_name_to_pcm(name) {
        return Some(CodecDesc {
            id,
            name: avcodec_get_name(id),
            type_: AVMEDIA_TYPE_AUDIO,
            pix_fmts: Vec::new(),
            sample_fmts: vec![sample_fmt],
            sample_rates: Vec::new(),
        });
    }
    match name {
        "flac" => Some(CodecDesc {
            id: AV_CODEC_ID_FLAC,
            name: "flac",
            type_: AVMEDIA_TYPE_AUDIO,
            pix_fmts: Vec::new(),
            sample_fmts: vec![rustmpeg_util::AV_SAMPLE_FMT_S16P],
            sample_rates: Vec::new(),
        }),
        "rawvideo" => Some(CodecDesc {
            id: AV_CODEC_ID_RAWVIDEO,
            name: "rawvideo",
            type_: AVMEDIA_TYPE_VIDEO,
            pix_fmts: crate::videotrans::encoder_pix_fmts(AV_CODEC_ID_RAWVIDEO),
            sample_fmts: Vec::new(),
            sample_rates: Vec::new(),
        }),
        "png" => Some(CodecDesc {
            id: AV_CODEC_ID_PNG,
            name: "png",
            type_: AVMEDIA_TYPE_VIDEO,
            pix_fmts: crate::videotrans::encoder_pix_fmts(AV_CODEC_ID_PNG),
            sample_fmts: Vec::new(),
            sample_rates: Vec::new(),
        }),
        "ppm" => Some(CodecDesc {
            id: AV_CODEC_ID_PPM,
            name: "ppm",
            type_: AVMEDIA_TYPE_VIDEO,
            pix_fmts: crate::videotrans::encoder_pix_fmts(AV_CODEC_ID_PPM),
            sample_fmts: Vec::new(),
            sample_rates: Vec::new(),
        }),
        _ => None,
    }
}

/// `av_guess_codec()` for the local muxers: the default encoder of each
/// format/type pair, as far as this CLI links encoders.
#[must_use]
pub fn av_guess_codec(format_name: &str, _filename: Option<&str>, type_: i32) -> i32 {
    match (format_name, type_) {
        ("wav", AVMEDIA_TYPE_AUDIO) => AV_CODEC_ID_PCM_S16LE,
        ("flac", AVMEDIA_TYPE_AUDIO) => AV_CODEC_ID_FLAC,
        ("rawvideo", AVMEDIA_TYPE_VIDEO) => AV_CODEC_ID_RAWVIDEO,
        ("image2", AVMEDIA_TYPE_VIDEO) => AV_CODEC_ID_MJPEG,
        ("mp4" | "mov", AVMEDIA_TYPE_AUDIO) => AV_CODEC_ID_AAC,
        ("mp4" | "mov", AVMEDIA_TYPE_VIDEO) => AV_CODEC_ID_H264,
        ("matroska" | "webm", AVMEDIA_TYPE_AUDIO) => AV_CODEC_ID_VORBIS,
        ("matroska" | "webm", AVMEDIA_TYPE_VIDEO) => AV_CODEC_ID_H264,
        ("ac3", AVMEDIA_TYPE_AUDIO) => AV_CODEC_ID_AC3,
        ("mp3", AVMEDIA_TYPE_AUDIO) => AV_CODEC_ID_MP3,
        _ => AV_CODEC_ID_NONE,
    }
}

/// `check_opt_bitexact()`: does the option set a given flag?
#[must_use]
pub fn check_opt_bitexact(opts: &SpecMap, opt_name: &str, flag: i32) -> bool {
    let Some(e) = opts.get(opt_name) else {
        return false;
    };
    // av_opt_eval_flags() over AVOption "fflags": parse the +/- token list.
    let mut val = 0i32;
    for tok in e.split(|c: char| c == '+' || c == '-' || c.is_whitespace()) {
        match tok {
            "bitexact" => val |= AVFMT_FLAG_BITEXACT,
            _ => {}
        }
    }
    // Only set flags that appear as a "+flag" token are enabled.
    for tok in e.split_whitespace() {
        if let Some(name) = tok.strip_prefix('+') {
            if name == "bitexact" {
                val |= AVFMT_FLAG_BITEXACT;
            }
        }
    }
    val & flag != 0
}

/// `choose_encoder()`: resolve/validate the output encoder for a stream.
/// `None` means stream copy.
pub fn choose_encoder(
    o: &MuxOptions,
    s: &AVFormatContext,
    ms: &mut MuxStream,
) -> Result<Option<CodecDesc>, i32> {
    let type_ = ms.ost.type_;
    let codec_name = opt_match_per_stream_str(&o.options, "c", s, ms.ost.st).map(str::to_string);

    // Non audio/video/subtitle streams only support stream copy.
    if type_ != AVMEDIA_TYPE_VIDEO && type_ != AVMEDIA_TYPE_AUDIO && type_ != AVMEDIA_TYPE_SUBTITLE
    {
        if let Some(name) = &codec_name {
            if name != "copy" {
                let type_str = media_type_string(type_).unwrap_or("unknown");
                eprintln!(
                    "Encoder '{}' specified, but only '-codec copy' supported for {} streams",
                    name, type_str
                );
                return Err(AVERROR_ENOSYS);
            }
        }
        return Ok(None);
    }

    let Some(codec_name) = codec_name else {
        ms.par_in.codec_id = av_guess_codec(&muxer_format_name(s), None, type_);
        if ms.par_in.codec_id == AV_CODEC_ID_NONE {
            return Ok(None);
        }
        let desc = find_encoder(avcodec_get_name(ms.par_in.codec_id), type_);
        return match desc {
            Some(d) => Ok(Some(d)),
            None => {
                eprintln!(
                    "Automatic encoder selection failed Default encoder for format {} (codec {}) is probably disabled. Please choose an encoder manually.",
                    muxer_format_name(s),
                    avcodec_get_name(ms.par_in.codec_id)
                );
                Err(rustmpeg_util::error::AVERROR_ENCODER_NOT_FOUND)
            }
        };
    };

    if codec_name == "copy" {
        return Ok(None);
    }

    match find_encoder(&codec_name, type_) {
        Some(d) => {
            ms.par_in.codec_id = d.id;
            Ok(Some(d))
        }
        None => {
            eprintln!("Unknown encoder '{codec_name}'");
            Err(rustmpeg_util::error::AVERROR_ENCODER_NOT_FOUND)
        }
    }
}

fn muxer_format_name(s: &AVFormatContext) -> String {
    if s.format_name.is_empty() {
        "wav".to_string()
    } else {
        s.format_name.clone()
    }
}

// ---------------------------------------------------------------------
// Preset files

/// `get_line()`: read one line from the preset file into a string.
pub fn get_line(data: &mut &[u8]) -> Option<String> {
    let mut out = String::new();
    let mut consumed = 0usize;
    for b in data.iter() {
        consumed += 1;
        if *b == 0 || *b == b'\n' {
            break;
        }
        out.push(*b as char);
    }
    *data = &data[consumed..];
    Some(out)
}

/// `get_preset_file_2()`: locate and open `<base>[/.avconv]/[codec-]name.avpreset`.
pub fn get_preset_file_2(
    preset_name: &str,
    codec_name: Option<&str>,
) -> Result<Vec<u8>, i32> {
    let env_avconv_datadir = std::env::var("AVCONV_DATADIR").ok();
    let env_home = std::env::var("HOME").ok();
    // AVCONV_DATADIR is a build-time constant upstream; use the crate dir.
    let base: [Option<String>; 3] = [
        env_avconv_datadir,
        env_home.map(|h| format!("{h}/.avconv")),
        Some(env!("CARGO_MANIFEST_DIR").to_string()),
    ];
    let mut candidates: Vec<String> = Vec::new();
    for b in base.iter().flatten() {
        if let Some(codec) = codec_name {
            candidates.push(format!("{b}/{codec}-{preset_name}.avpreset"));
        }
        candidates.push(format!("{b}/{preset_name}.avpreset"));
    }
    let mut last_err: Option<i32> = None;
    for filename in candidates {
        match std::fs::read(&filename) {
            Ok(d) => return Ok(d),
            Err(e) => last_err = Some(averror(e.raw_os_error().unwrap_or(2))),
        }
    }
    Err(last_err.unwrap_or(averror(2)))
}

// ---------------------------------------------------------------------
// Encoder stats files and format strings

/// One stats output file: C keeps an `AVIOContext *`; here the bytes are
/// buffered in `io` and written on close.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EncStatsFile {
    pub path: String,
    pub io: String,
}

/// `EncStatsFile *enc_stats_files; int nb_enc_stats_files;` registry.
#[derive(Debug, Clone, Default)]
pub struct EncStatsFiles {
    pub files: Vec<EncStatsFile>,
}

impl EncStatsFiles {
    /// `enc_stats_get_file()`: open (create/truncate) once per path.
    pub fn get_file(&mut self, path: &str) -> Result<usize, i32> {
        if let Some(i) = self.files.iter().position(|f| f.path == path) {
            return Ok(i);
        }
        // avio_open2(path, AVIO_FLAG_WRITE)
        match std::fs::File::create(path) {
            Ok(_) => {}
            Err(e) => {
                let code = averror(e.raw_os_error().unwrap_or(5));
                eprintln!("Error opening stats file '{path}': {}", rustmpeg_util::av_err2str(code));
                return Err(code);
            }
        }
        self.files.push(EncStatsFile {
            path: path.to_string(),
            io: String::new(),
        });
        Ok(self.files.len() - 1)
    }

    /// Flush one stream's buffered stats text to its file (append), then
    /// clear it. Called by `of_enc_stats_close()`.
    pub fn flush(&mut self, es: &mut EncStats) {
        if es.io.is_empty() {
            return;
        }
        if let Some(path) = es.path.clone() {
            if let Ok(idx) = self.get_file(&path) {
                self.files[idx].io.push_str(&es.io);
            }
        }
        es.io.clear();
    }

    /// `of_enc_stats_close()`: write all buffered stats and drop the files.
    pub fn close(&mut self, streams: &mut [MuxStream]) {
        for ms in streams.iter_mut() {
            self.flush(&mut ms.stats);
            if let Some(es) = ms.ost.enc_stats_pre.as_mut() {
                self.flush(es);
            }
            if let Some(es) = ms.ost.enc_stats_post.as_mut() {
                self.flush(es);
            }
        }
        for f in &self.files {
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&f.path)
                .and_then(|mut fh| {
                    use std::io::Write as _;
                    fh.write_all(f.io.as_bytes())
                });
        }
        self.files.clear();
    }
}

/// `unescape()`: read one token from `*pstr`, honoring backslash escapes and
/// stopping at `delim`. Returns the token (None when empty) and the rest.
pub fn unescape<'a>(pstr: &mut &'a str, delim: char) -> (Option<String>, &'a str) {
    let s = *pstr;
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut out: Vec<u8> = Vec::new();
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            i += 1;
            out.push(b[i]);
            i += 1;
        } else if b[i] as char == delim {
            break;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    *pstr = &s[i..];
    let tok = if out.is_empty() {
        None
    } else {
        Some(String::from_utf8_lossy(&out).into_owned())
    };
    (tok, *pstr)
}

/// `enc_stats_init()`: parse an `-stats_enc_pre/post` style format string
/// into [`EncStats`] components and open the stats file.
pub fn enc_stats_init(
    ost_has_ist: bool,
    es: &mut EncStats,
    pre: bool,
    path: &str,
    fmt_spec: &str,
    files: &mut EncStatsFiles,
) -> Result<(), i32> {
    // { type, str, pre_only, post_only, need_input_data }
    const FMT_SPECS: &[(EncStatsType, &str, bool, bool, bool)] = &[
        (EncStatsType::FileIdx, "fidx", false, false, false),
        (EncStatsType::StreamIdx, "sidx", false, false, false),
        (EncStatsType::FrameNum, "n", false, false, false),
        (EncStatsType::FrameNumIn, "ni", false, false, true),
        (EncStatsType::Timebase, "tb", false, false, false),
        (EncStatsType::TimebaseIn, "tbi", false, false, true),
        (EncStatsType::Pts, "pts", false, false, false),
        (EncStatsType::PtsTime, "t", false, false, false),
        (EncStatsType::PtsIn, "ptsi", false, false, true),
        (EncStatsType::PtsTimeIn, "ti", false, false, true),
        (EncStatsType::Dts, "dts", false, true, false),
        (EncStatsType::DtsTime, "dt", false, true, false),
        (EncStatsType::SampleNum, "sn", true, false, false),
        (EncStatsType::NbSamples, "samp", true, false, false),
        (EncStatsType::PktSize, "size", false, true, false),
        (EncStatsType::Bitrate, "br", false, true, false),
        (EncStatsType::AvgBitrate, "abr", false, true, false),
        (EncStatsType::Keyframe, "key", false, true, false),
    ];

    let mut next = fmt_spec;
    loop {
        if next.is_empty() {
            break;
        }
        // get the sequence up until next opening brace
        let (val, rest) = unescape(&mut next, '{');
        next = rest;
        if let Some(val) = val {
            es.components.push(EncStatsComponent {
                type_: EncStatsType::Literal,
                str_: val,
            });
        }
        if next.is_empty() {
            break;
        }
        next = &next[1..]; // skip '{'

        // get the part inside braces
        let (val, rest) = unescape(&mut next, '}');
        next = rest;
        let Some(val) = val else {
            eprintln!("Empty formatting directive in: {fmt_spec}");
            return Err(AVERROR_EINVAL);
        };
        if next.is_empty() {
            eprintln!("Missing closing brace in: {fmt_spec}");
            return Err(AVERROR_EINVAL);
        }
        next = &next[1..]; // skip '}'

        let mut component = EncStatsComponent {
            type_: EncStatsType::Literal,
            str_: String::new(),
        };
        let mut found = false;
        for (type_, str_, pre_only, post_only, need_input_data) in FMT_SPECS {
            if val == *str_ {
                if (pre && *post_only) || (!pre && *pre_only) {
                    eprintln!(
                        "Format directive '{}' may only be used {}-encoding",
                        val,
                        if pre { "post" } else { "pre" }
                    );
                    return Err(AVERROR_EINVAL);
                }
                component.type_ = *type_;
                found = true;
                if *need_input_data && !ost_has_ist {
                    eprintln!(
                        "Format directive '{}' is unavailable, because this output stream has no associated input stream",
                        val
                    );
                }
                break;
            }
        }
        if !found {
            eprintln!("Invalid format directive: {val}");
            return Err(AVERROR_EINVAL);
        }
        es.components.push(component);
    }

    es.path = Some(path.to_string());
    files.get_file(path)?;
    Ok(())
}

// ---------------------------------------------------------------------
// Stream allocation

/// `mux_stream_alloc()`: append an `OutputStream` to the output file.
pub fn mux_stream_alloc(mux: &mut Muxer, type_: i32) -> usize {
    let index = mux.of.streams.len();
    let type_str = media_type_string(type_);
    let log_name = format!(
        "{}ost#{}:{}",
        type_str.and_then(|s| s.chars().next()).unwrap_or('?'),
        mux.of.index,
        index
    );
    let ost = OutputStream::new(mux.of.index, index, type_);
    let ms = MuxStream::new(ost, log_name);
    mux.of.streams.push(ms);
    mux.of.nb_streams = mux.of.streams.len();
    index
}

/// `ost_get_filters()`: find the filtergraph string for this stream.
pub fn ost_get_filters(
    o: &MuxOptions,
    oc: &AVFormatContext,
    ms: &MuxStream,
    dst: &mut Option<String>,
) -> Result<(), i32> {
    let filters = if !o.filters.is_empty() {
        Some(o.filters.join(","))
    } else {
        opt_match_per_stream_str(&o.options, "filter", oc, ms.ost.st).map(str::to_string)
    };

    let Some(_ist) = ms.ost.ist else {
        if let Some(filters) = filters {
            eprintln!(
                "Filtergraph '{}' was specified for a stream fed from a complex filtergraph. Simple and complex filtering cannot be used together for the same stream.",
                filters
            );
            return Err(AVERROR_EINVAL);
        }
        return Ok(());
    };

    *dst = Some(filters.unwrap_or_else(|| {
        if ms.ost.type_ == AVMEDIA_TYPE_VIDEO {
            "null".to_string()
        } else {
            "anull".to_string()
        }
    }));
    Ok(())
}

// ---------------------------------------------------------------------
// Codec option parsing

/// `atoi()`: leading whitespace/sign/digits, 0 when no digits.
pub fn c_atoi(s: &str) -> i32 {
    let (v, _) = crate::ffmpeg_demux::c_strtol(s, 10);
    v as i32
}

/// `parse_matrix_coeffs()`: 64 comma-separated coefficients.
pub fn parse_matrix_coeffs(dest: &mut [u16; 64], s: &str) -> Result<(), i32> {
    let mut p = s;
    for i in 0..64 {
        dest[i] = c_atoi(p) as u16;
        if i == 63 {
            break;
        }
        match p.find(',') {
            Some(idx) => p = &p[idx + 1..],
            None => {
                eprintln!("Syntax error in matrix \"{s}\" at coeff {i}");
                return Err(AVERROR_EINVAL);
            }
        }
    }
    Ok(())
}

/// `pixfmt_in_list()`.
#[must_use]
pub fn pixfmt_in_list(formats: &[i32], format: i32) -> bool {
    formats.contains(&format)
}

/// `choose_pixel_fmt()`: pick the best supported format for `target`.
pub fn choose_pixel_fmt(supported: &[i32], target: i32, codec_name: &str) -> i32 {
    let desc = rustmpeg_util::av_pix_fmt_desc_get(target);
    let has_alpha = desc.is_some_and(|d| d.nb_components % 2 == 0);
    let mut best = rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
    for &p in supported {
        best = rustmpeg_util::av_find_best_pix_fmt_of_2(best, p, target, has_alpha);
        if p == target {
            break;
        }
    }
    if !supported.contains(&target) {
        if target != rustmpeg_util::pixfmt::AV_PIX_FMT_NONE {
            eprintln!(
                "Incompatible pixel format '{}' for codec '{}', auto-selecting format '{}'",
                av_pix_fmt_name(target).unwrap_or("none"),
                codec_name,
                av_pix_fmt_name(best).unwrap_or("none")
            );
        }
        return best;
    }
    target
}

/// `pix_fmt_parse()`: resolve a user pixel format against the encoder list.
pub fn pix_fmt_parse(ost: &OutputStream, name: &str, fmts: &[i32]) -> i32 {
    let mut fmt = match av_pix_fmt_from_name(name) {
        Some(f) => f,
        None => {
            eprintln!("Unknown pixel format requested: {name}.");
            return rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
        }
    };

    // Handle endianness aliases when the native one is unsupported.
    if !fmts.is_empty() && !pixfmt_in_list(fmts, fmt) {
        let Some(name_canonical) = av_pix_fmt_name(fmt) else {
            return fmt;
        };
        let len = name_canonical.len();
        if name != name_canonical && len >= 2 {
            let suffix = &name_canonical[len - 2..];
            if suffix == "le" || suffix == "be" {
                let other = format!("{name}{}e", if suffix == "le" { 'b' } else { 'l' });
                if let Some(fmt_other) = av_pix_fmt_from_name(&other) {
                    if pixfmt_in_list(fmts, fmt_other) {
                        eprintln!("Mapping pixel format {name}->{other}");
                        fmt = fmt_other;
                    }
                }
            }
        }
    }

    if !fmts.is_empty() && !pixfmt_in_list(fmts, fmt) {
        fmt = choose_pixel_fmt(fmts, fmt, ost.enc.as_ref().map_or("?", |e| {
            e.codec.as_ref().map_or("?", |c| c.name())
        }));
    }
    fmt
}

// ---------------------------------------------------------------------
// Stereo3D

/// `AVStereo3DType` values used by the option parser.
pub mod stereo3d_type {
    pub const TWO_D: i32 = 0;
    pub const SIDEBYSIDE: i32 = 1;
    pub const TOPBOTTOM: i32 = 2;
}

/// `av_stereo3d_type_name()` for the v1 types.
pub fn av_stereo3d_type_name(type_: i32) -> Option<&'static str> {
    match type_ {
        stereo3d_type::TWO_D => Some("2D"),
        stereo3d_type::SIDEBYSIDE => Some("side by side"),
        stereo3d_type::TOPBOTTOM => Some("top and bottom"),
        _ => None,
    }
}

/// `parse_stereo3d_type()`.
pub fn parse_stereo3d_type(arg: &str) -> Result<i32, i32> {
    const ALIASES: &[(&str, i32)] = &[
        ("2d", stereo3d_type::TWO_D),
        ("mono", stereo3d_type::TWO_D),
        ("sbs", stereo3d_type::SIDEBYSIDE),
        ("sbsl", stereo3d_type::SIDEBYSIDE),
        ("tb", stereo3d_type::TOPBOTTOM),
        ("tbl", stereo3d_type::TOPBOTTOM),
    ];
    for (name, type_) in ALIASES {
        if arg.eq_ignore_ascii_case(name) {
            return Ok(*type_);
        }
    }
    const V1_TYPES: &[i32] = &[
        stereo3d_type::TWO_D,
        stereo3d_type::SIDEBYSIDE,
        stereo3d_type::TOPBOTTOM,
    ];
    for t in V1_TYPES {
        if let Some(name) = av_stereo3d_type_name(*t) {
            if arg.eq_ignore_ascii_case(name) {
                return Ok(*t);
            }
        }
    }
    eprintln!(
        "Invalid stereoscopic 3D layout '{arg}'. Valid values are: 2d, mono, sbs, sbsl, side by side, tb, tbl, top and bottom."
    );
    Err(AVERROR_EINVAL)
}

/// `check_stereo3d_leftovers()`: a `-stereo3d:<spec>` must match video
/// streams only.
pub fn check_stereo3d_leftovers(
    mux: &Muxer,
    o: &MuxOptions,
) -> Result<(), i32> {
    for (spec, _val) in o.opt_list("stereo3d") {
        let mut matched_video = 0;
        let mut matched_other = 0;
        if spec.is_empty() {
            continue;
        }
        for (j, st) in mux.fc.streams.iter().enumerate() {
            match check_stream_specifier(&mux.fc, j, &spec) {
                Ok(m) if m > 0 => {}
                Ok(_) => continue,
                Err(e) => return Err(e),
            }
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                matched_video += 1;
            } else {
                matched_other += 1;
            }
        }
        if matched_other != 0 {
            eprintln!("-stereo3d is only valid for video streams (specifier '{spec}').");
            return Err(AVERROR_EINVAL);
        }
        if matched_video == 0 {
            eprintln!("Stream specifier '{spec}' for -stereo3d matches no video streams.");
            return Err(AVERROR_EINVAL);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Per-type stream creation

/// Context shared by the `new_stream_*` functions (upstream reads these
/// from `Muxer`/globals).
pub struct StreamInitCtx<'a> {
    pub o: &'a MuxOptions,
    pub inputs: &'a [Demuxer],
    pub format_name: &'a str,
    pub format_flags: MuxFormatFlags,
    pub copy_ts: bool,
}

/// `parse_and_set_vsync()`: map an `-fps_mode` string to the enum.
pub fn parse_and_set_vsync(arg: &str, file_idx: usize, st_idx: usize) -> Result<i32, i32> {
    if arg.eq_ignore_ascii_case("cfr") {
        Ok(VSYNC_CFR)
    } else if arg.eq_ignore_ascii_case("vfr") {
        Ok(VSYNC_VFR)
    } else if arg.eq_ignore_ascii_case("passthrough") {
        Ok(VSYNC_PASSTHROUGH)
    } else if arg.eq_ignore_ascii_case("auto") {
        Ok(VSYNC_AUTO)
    } else {
        eprintln!("Invalid value {arg} specified for fps_mode of #{file_idx}:{st_idx}.");
        Err(AVERROR_EINVAL)
    }
}

/// `new_stream_video()`: apply video options to the encoder context and
/// pick the vsync mode.
pub fn new_stream_video(
    fc: &mut AVFormatContext,
    ctx: &StreamInitCtx,
    ms: &mut MuxStream,
    enc_desc: Option<&CodecDesc>,
    keep_pix_fmt: &mut bool,
    vsync_method: &mut i32,
) -> Result<(), i32> {
    let o = ctx.o;
    let st = ms.ost.st;

    if let Some(frame_rate) = opt_match_per_stream_str(&o.options, "r", fc, st) {
        match av_parse_video_rate(frame_rate) {
            Ok(q) => ms.frame_rate = q,
            Err(_) => {
                eprintln!("Invalid framerate value: {frame_rate}");
                return Err(AVERROR_EINVAL);
            }
        }
    }
    if let Some(max_frame_rate) = opt_match_per_stream_str(&o.options, "fpsmax", fc, st) {
        match av_parse_video_rate(max_frame_rate) {
            Ok(q) => ms.max_frame_rate = q,
            Err(_) => {
                eprintln!("Invalid maximum framerate value: {max_frame_rate}");
                return Err(AVERROR_EINVAL);
            }
        }
    }
    if ms.frame_rate.num != 0 && ms.max_frame_rate.num != 0 {
        eprintln!("Only one of -fpsmax and -r can be set for a stream.");
        return Err(AVERROR_EINVAL);
    }

    if let Some(aspect) = opt_match_per_stream_str(&o.options, "aspect", fc, st) {
        match av_parse_ratio(aspect, 255) {
            Ok(q) if q.num > 0 && q.den > 0 => ms.ost.frame_aspect_ratio = q,
            _ => {
                eprintln!("Invalid aspect ratio: {aspect}");
                return Err(AVERROR_EINVAL);
            }
        }
    }

    if let Some(stereo3d) = opt_match_per_stream_str(&o.options, "stereo3d", fc, st) {
        ms.stereo3d_type = parse_stereo3d_type(stereo3d)?;
        ms.stereo3d_set = true;
    }

    if ms.ost.enc.is_none() {
        return Ok(());
    }

    // Read all options first so `fc` and `ms.ost` are free when the encoder
    // context is mutated.
    let frame_size = opt_match_per_stream_str(&o.options, "s", fc, st).map(str::to_string);
    let frame_pix_fmt = opt_match_per_stream_str(&o.options, "pix_fmt", fc, st).map(str::to_string);
    let intra_matrix = opt_match_per_stream_str(&o.options, "intra_matrix", fc, st).map(str::to_string);
    let inter_matrix = opt_match_per_stream_str(&o.options, "inter_matrix", fc, st).map(str::to_string);
    let chroma_intra_matrix =
        opt_match_per_stream_str(&o.options, "chroma_intra_matrix", fc, st).map(str::to_string);
    let rc_overrides = opt_match_per_stream_str(&o.options, "rc_override", fc, st).map(str::to_string);
    let do_pass = opt_match_per_stream_int(&o.options, "pass", fc, st).unwrap_or(0) as i32;
    let passlogfile = opt_match_per_stream_str(&o.options, "passlogfile", fc, st).map(str::to_string);
    let force_fps = opt_match_per_stream_int(&o.options, "force_fps", fc, st).unwrap_or(0);
    let fps_mode = opt_match_per_stream_str(&o.options, "fps_mode", fc, st).map(str::to_string);

    if let Some(frame_size) = frame_size {
        match av_parse_video_size(&frame_size) {
            Ok((w, h)) => {
                if let Some(enc) = ms.ost.enc.as_mut() {
                    if let Some(c) = enc.enc_ctx.as_mut() {
                        c.width = w;
                        c.height = h;
                    }
                }
            }
            Err(_) => {
                eprintln!("Invalid frame size: {frame_size}.");
                return Err(AVERROR_EINVAL);
            }
        }
    }

    if let Some(mut frame_pix_fmt) = frame_pix_fmt {
        if let Some(rest) = frame_pix_fmt.strip_prefix('+') {
            *keep_pix_fmt = true;
            frame_pix_fmt = rest.to_string();
        }
        if !frame_pix_fmt.is_empty() {
            let supported: &[i32] = enc_desc.map_or(&[], |d| d.pix_fmts.as_slice());
            let fmt = pix_fmt_parse(&ms.ost, &frame_pix_fmt, supported);
            if fmt == rustmpeg_util::pixfmt::AV_PIX_FMT_NONE {
                return Err(AVERROR_EINVAL);
            }
            if let Some(enc) = ms.ost.enc.as_mut() {
                if let Some(c) = enc.enc_ctx.as_mut() {
                    c.format = fmt;
                }
            }
        }
    }

    // Matrices are not AVCodecParameters fields; they are kept on MuxStream.
    if let Some(m) = intra_matrix {
        let mut buf = Box::new([0u16; 64]);
        parse_matrix_coeffs(&mut buf, &m)?;
        ms.intra_matrix = Some(buf);
    }
    if let Some(m) = chroma_intra_matrix {
        let mut buf = Box::new([0u16; 64]);
        parse_matrix_coeffs(&mut buf, &m)?;
        ms.chroma_intra_matrix = Some(buf);
    }
    if let Some(m) = inter_matrix {
        let mut buf = Box::new([0u16; 64]);
        parse_matrix_coeffs(&mut buf, &m)?;
        ms.inter_matrix = Some(buf);
    }

    if let Some(rc) = rc_overrides {
        let mut p = rc.as_str();
        loop {
            // sscanf(p, "%d,%d,%d", &start, &end, &q)
            let (start, n1) = crate::ffmpeg_demux::c_strtol(p, 10);
            if n1 == 0 || !p[n1..].starts_with(',') {
                eprintln!("error parsing rc_override");
                return Err(AVERROR_EINVAL);
            }
            p = &p[n1 + 1..];
            let (end, n2) = crate::ffmpeg_demux::c_strtol(p, 10);
            if n2 == 0 || !p[n2..].starts_with(',') {
                eprintln!("error parsing rc_override");
                return Err(AVERROR_EINVAL);
            }
            p = &p[n2 + 1..];
            let (q, n3) = crate::ffmpeg_demux::c_strtol(p, 10);
            if n3 == 0 {
                eprintln!("error parsing rc_override");
                return Err(AVERROR_EINVAL);
            }
            p = &p[n3..];
            let mut ov = RcOverride {
                start_frame: start as i32,
                end_frame: end as i32,
                ..RcOverride::default()
            };
            if q > 0 {
                ov.qscale = q as i32;
                ov.quality_factor = 1.0;
            } else {
                ov.qscale = 0;
                ov.quality_factor = -q as f32 / 100.0;
            }
            ms.rc_override.push(ov);
            match p.find('/') {
                Some(i) => p = &p[i + 1..],
                None => break,
            }
            if p.is_empty() {
                break;
            }
        }
    }

    if do_pass != 0 {
        if do_pass & 1 != 0 {
            ms.ost.pass1 = true;
        }
        if do_pass & 2 != 0 {
            ms.ost.pass2 = true;
        }
    }
    if let Some(prefix) = passlogfile {
        ms.ost.logfile_prefix = Some(prefix);
    }
    if do_pass != 0 {
        let logfilename = format!(
            "{}-{}.log",
            ms.ost
                .logfile_prefix
                .as_deref()
                .unwrap_or(DEFAULT_PASS_LOGFILENAME_PREFIX),
            ms.ost.index
        );
        if ms.ost.pass2 {
            match std::fs::read_to_string(&logfilename) {
                Ok(s) => ms.ost.stats_in = Some(s),
                Err(_) => {
                    eprintln!("Error reading log file '{logfilename}' for pass-2 encoding");
                    return Err(AVERROR_EIO);
                }
            }
        }
        if ms.ost.pass1 {
            match std::fs::File::create(&logfilename) {
                Ok(_) => ms.ost.logfile = Some(logfilename.into()),
                Err(e) => {
                    eprintln!(
                        "Cannot write log file '{}' for pass-1 encoding: {}",
                        logfilename,
                        e
                    );
                    return Err(averror(e.raw_os_error().unwrap_or(5)));
                }
            }
        }
    }

    ms.force_fps = force_fps != 0;

    *vsync_method = VSYNC_AUTO;
    if let Some(fps_mode) = fps_mode {
        *vsync_method = parse_and_set_vsync(&fps_mode, ms.ost.file, ms.ost.index)?;
    }

    if (ms.frame_rate.num != 0 || ms.max_frame_rate.num != 0)
        && !(*vsync_method == VSYNC_AUTO
            || *vsync_method == VSYNC_CFR
            || *vsync_method == VSYNC_VSCFR)
    {
        eprintln!(
            "One of -r/-fpsmax was specified together a non-CFR -vsync/-fps_mode. This is contradictory."
        );
        return Err(AVERROR_EINVAL);
    }

    if *vsync_method == VSYNC_AUTO {
        if ms.frame_rate.num != 0 || ms.max_frame_rate.num != 0 {
            *vsync_method = VSYNC_CFR;
        } else if ctx.format_name == "avi" {
            *vsync_method = VSYNC_VFR;
        } else if ctx.format_flags.variable_fps {
            *vsync_method = if ctx.format_flags.notimestamps {
                VSYNC_PASSTHROUGH
            } else {
                VSYNC_VFR
            };
        } else {
            *vsync_method = VSYNC_CFR;
        }

        if let Some(ist) = ms.ost.ist {
            if *vsync_method == VSYNC_CFR
                && ctx.inputs[ist.file].f.nb_streams == 1
                && ctx.inputs[ist.file].f.input_ts_offset == 0
            {
                *vsync_method = VSYNC_VSCFR;
            }
        }

        if *vsync_method == VSYNC_CFR && ctx.copy_ts {
            *vsync_method = VSYNC_VSCFR;
        }
    }

    Ok(())
}

/// `new_stream_audio()`.
pub fn new_stream_audio(
    fc: &mut AVFormatContext,
    o: &MuxOptions,
    ms: &mut MuxStream,
) -> Result<(), i32> {
    let st = ms.ost.st;
    if ms.ost.enc.is_none() {
        return Ok(());
    }

    let channels = opt_match_per_stream_int(&o.options, "ac", fc, st);
    let layout = opt_match_per_stream_str(&o.options, "channel_layout", fc, st).map(str::to_string);
    let sample_fmt = opt_match_per_stream_str(&o.options, "sample_fmt", fc, st).map(str::to_string);
    let sample_rate = opt_match_per_stream_int(&o.options, "ar", fc, st);
    let apad = opt_match_per_stream_str(&o.options, "apad", fc, st).map(str::to_string);

    let layout_parsed = match layout {
        Some(layout) => match rustmpeg_util::AVChannelLayout::from_string(&layout) {
            Ok(l) => Some(l),
            Err(_) => {
                eprintln!("Unknown channel layout: {layout}");
                return Err(AVERROR_EINVAL);
            }
        },
        None => None,
    };
    let sample_fmt_parsed = match sample_fmt {
        Some(name) => {
            let f = av_get_sample_fmt(&name);
            if f == rustmpeg_util::AV_SAMPLE_FMT_NONE {
                eprintln!("Invalid sample format '{name}'");
                return Err(AVERROR_EINVAL);
            }
            Some(f)
        }
        None => None,
    };

    if let Some(enc) = ms.ost.enc.as_mut() {
        if let Some(c) = enc.enc_ctx.as_mut() {
            if let Some(channels) = channels {
                if channels != 0 {
                    c.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
                        mask: 0,
                        nb_channels: channels as i32,
                    };
                }
            }
            if let Some(l) = layout_parsed {
                c.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
                    mask: l.mask,
                    nb_channels: l.nb_channels,
                };
            }
            if let Some(f) = sample_fmt_parsed {
                c.format = f;
            }
            if let Some(r) = sample_rate {
                c.sample_rate = r as i32;
            }
        }
    }
    ms.apad = apad;
    Ok(())
}

/// `new_stream_subtitle()`.
pub fn new_stream_subtitle(
    fc: &mut AVFormatContext,
    o: &MuxOptions,
    ms: &mut MuxStream,
    inputs: &[Demuxer],
) -> Result<(), i32> {
    let st = ms.ost.st;
    if ms.ost.enc.is_none() {
        return Ok(());
    }

    let frame_size = opt_match_per_stream_str(&o.options, "s", fc, st).map(str::to_string);

    let input_desc = ms
        .ost
        .ist
        .and_then(|ist| avcodec_descriptor_get(inputs[ist.file].f.streams[ist.stream].ist.par.codec_id));
    let output_desc = ms
        .ost
        .enc
        .as_ref()
        .and_then(|e| e.enc_ctx.as_ref())
        .and_then(|c| avcodec_descriptor_get(c.codec_id));

    let mut input_props = 0;
    let mut output_props = 0;
    use rustmpeg_codec_core::codec_desc::{AV_CODEC_PROP_BITMAP_SUB, AV_CODEC_PROP_TEXT_SUB};
    if let Some(d) = input_desc {
        input_props = d.props & (AV_CODEC_PROP_TEXT_SUB | AV_CODEC_PROP_BITMAP_SUB);
    }
    if let Some(d) = output_desc {
        output_props = d.props & (AV_CODEC_PROP_TEXT_SUB | AV_CODEC_PROP_BITMAP_SUB);
    }
    if input_props != 0 && output_props != 0 && input_props != output_props {
        eprintln!(
            "Subtitle encoding currently only possible from text to text or bitmap to bitmap"
        );
        return Err(AVERROR_EINVAL);
    }

    if let Some(frame_size) = frame_size {
        match av_parse_video_size(&frame_size) {
            Ok((w, h)) => {
                if let Some(enc) = ms.ost.enc.as_mut() {
                    if let Some(c) = enc.enc_ctx.as_mut() {
                        c.width = w;
                        c.height = h;
                    }
                }
            }
            Err(e) => {
                eprintln!("Invalid frame size: {frame_size}.");
                return Err(e);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Filter binding

/// `ofilter_bind_enc()` subset (ffmpeg_filter.c): publish the encoder's
/// parameters into the output filter object.
pub fn ofilter_bind_enc(ofp: &mut OutputFilter, _enc_idx: i32, opts: &OutputFilterOptions) {
    ofp.format = opts.format;
    if opts.flags & OFILTER_FLAG_DISABLE_CONVERT != 0 {
        ofp.flags |= OFILTER_FLAG_DISABLE_CONVERT;
    }
    if ofp.flags == 0 {
        ofp.flags |= OFILTER_FLAG_AUTOSCALE;
    }
    if ofp.width == 0 {
        ofp.width = opts.width;
    }
    if ofp.height == 0 {
        ofp.height = opts.height;
    }
    ofp.sample_rate = opts.sample_rate;
    if ofp.ch_layout.nb_channels == 0 {
        ofp.ch_layout = rustmpeg_util::AVChannelLayout {
            order: if opts.ch_layout.mask != 0 {
                rustmpeg_util::AV_CHANNEL_ORDER_NATIVE
            } else {
                rustmpeg_util::AV_CHANNEL_ORDER_UNSPEC
            },
            nb_channels: opts.ch_layout.nb_channels,
            mask: opts.ch_layout.mask,
            map: Vec::new(),
        };
    }
    ofp.tb_out = opts.output_tb;
    ofp.fps.vsync_method = opts.vsync_method;
    ofp.fps.framerate = opts.frame_rate;
    ofp.fps.framerate_max = opts.max_frame_rate;
    ofp.trim_start_us = opts.trim_start_us;
    ofp.trim_duration_us = opts.trim_duration_us;
    ofp.ts_offset = opts.ts_offset;
    ofp.pix_fmts = opts.pix_fmts.clone();
    ofp.sample_fmts = opts.sample_fmts.clone();
    ofp.sample_rates = opts.sample_rates.clone();
    ofp.ch_layouts = opts.ch_layouts.clone();
}

/// `ost_bind_filter()`: derive the output filter parameters and either bind
/// an existing complex-filter output or create the simple filtergraph.
pub fn ost_bind_filter(
    mux: &mut Muxer,
    ms_idx: usize,
    ofilter: Option<OutputFilterRef>,
    o: &MuxOptions,
    inputs: &[Demuxer],
    enc_tb: AVRational,
    vsync_method: i32,
    keep_pix_fmt: bool,
    autoscale: bool,
    _threads_manual: bool,
    enc_desc: Option<&CodecDesc>,
) -> Result<(), i32> {
    let name = format!("#{}:{}", mux.of.index, mux.of.streams[ms_idx].ost.index);
    let type_ = mux.of.streams[ms_idx].ost.type_;

    let mut opts = OutputFilterOptions {
        name: name.clone(),
        vsync_method,
        frame_rate: mux.of.streams[ms_idx].frame_rate,
        max_frame_rate: mux.of.streams[ms_idx].max_frame_rate,
        output_tb: enc_tb,
        trim_start_us: mux.of.start_time,
        trim_duration_us: mux.of.recording_time,
        ts_offset: if mux.of.start_time == AV_NOPTS_VALUE {
            0
        } else {
            mux.of.start_time
        },
        nb_threads: -1,
        flags: if keep_pix_fmt {
            OFILTER_FLAG_DISABLE_CONVERT
        } else {
            0
        } | if autoscale { OFILTER_FLAG_AUTOSCALE } else { 0 },
        ..OutputFilterOptions::default()
    };

    if let Some(enc) = mux.of.streams[ms_idx].ost.enc.as_ref() {
        if let Some(ctx) = enc.enc_ctx.as_ref() {
            opts.format = ctx.format;
            opts.width = ctx.width;
            opts.height = ctx.height;
            opts.color_space = ctx.color_space;
            opts.color_range = ctx.color_range;
            opts.alpha_mode = 0;
            opts.chroma_location = ctx.chroma_location;
            opts.sample_rate = ctx.sample_rate;
            let mut layout = rustmpeg_util::AVChannelLayout::default();
            layout.mask = ctx.ch_layout.mask;
            layout.nb_channels = ctx.ch_layout.nb_channels;
            if ctx.ch_layout.mask != 0 {
                layout.order = rustmpeg_util::AV_CHANNEL_ORDER_NATIVE;
            } else {
                layout.order = rustmpeg_util::AV_CHANNEL_ORDER_UNSPEC;
            }
            opts.ch_layout = layout;
            opts.reinit_opts = None;
        }
    }
    if let Some(desc) = enc_desc {
        if type_ == AVMEDIA_TYPE_VIDEO {
            if !keep_pix_fmt {
                opts.pix_fmts = desc.pix_fmts.clone();
            }
            opts.sample_fmts.clear();
        } else {
            opts.sample_fmts = desc.sample_fmts.clone();
            opts.sample_rates = desc.sample_rates.clone();
        }
    }

    let mut filters: Option<String> = None;
    ost_get_filters(o, &mux.fc, &mux.of.streams[ms_idx], &mut filters)?;

    if let Some(ofr) = ofilter {
        if filters.is_some() {
            // av_assert0(!filters) upstream
            return Err(rustmpeg_util::error::AVERROR_BUG);
        }
        mux.of.streams[ms_idx].ost.filter = Some(ofr);
        let fg = mux.filtergraphs.get_mut(ofr.fg).ok_or(AVERROR_EINVAL)?;
        let ofp = fg.outputs.get_mut(ofr.idx).ok_or(AVERROR_EINVAL)?;
        ofilter_bind_enc(ofp, mux.of.streams[ms_idx].sch_idx_enc, &opts);
    } else {
        let filters = filters.unwrap_or_default();
        let fg_idx = mux.filtergraphs.len();
        let mut fg = ffmpeg_filter::fg_create_simple(&filters, type_, type_)?;
        if let Some(ist) = mux.of.streams[ms_idx].ost.ist {
            let in_par = &inputs[ist.file].f.streams[ist.stream].ist.par;
            let in_tb = inputs[ist.file].f.ctx.streams[inputs[ist.file].f.streams[ist.stream].ist.st]
                .time_base;
            let ifp = &mut fg.inputs[0];
            ifp.opts.name = name.clone();
            ifp.format = in_par.format;
            ifp.width = in_par.width;
            ifp.height = in_par.height;
            ifp.sample_aspect_ratio = in_par.sample_aspect_ratio;
            ifp.time_base = in_tb;
            ifp.sample_rate = in_par.sample_rate;
            ifp.ch_layout = rustmpeg_util::AVChannelLayout::default();
            ifp.ch_layout.mask = in_par.ch_layout.mask;
            ifp.ch_layout.nb_channels = in_par.ch_layout.nb_channels;
            ifp.type_ = type_;
            ifp.type_src = type_;
        }
        if let Some(ofp) = fg.outputs.first_mut() {
            ofp.output_name = name.clone();
            ofp.type_ = type_;
            ofp.enc_timebase = enc_tb;
            ofilter_bind_enc(ofp, mux.of.streams[ms_idx].sch_idx_enc, &opts);
        }
        mux.filtergraphs.push(fg);
        mux.of.streams[ms_idx].ost.fg_simple = Some(fg_idx);
        mux.of.streams[ms_idx].ost.filter = Some(OutputFilterRef { fg: fg_idx, idx: 0 });
    }
    mux.of.streams[ms_idx].ost.filter_opts = Some(opts);
    mux.of.streams[ms_idx].sch_idx_src = mux.of.streams[ms_idx].sch_idx_enc;
    Ok(())
}

// ---------------------------------------------------------------------
// Stream copy initialization

/// `streamcopy_init()`: copy the input codec parameters to the muxer stream
/// and finalize time base / frame rate / timestamp-copy start.
pub fn streamcopy_init(
    o: &MuxOptions,
    fc: &mut AVFormatContext,
    ms: &mut MuxStream,
    inputs: &[Demuxer],
    of_start_time: i64,
    copy_ts: bool,
    _encoder_opts: &mut Option<AVDictionary>,
) -> Result<(), i32> {
    let ist = ms.ost.ist.ok_or(rustmpeg_util::error::AVERROR_BUG)?;
    let in_file = ist.file;

    // avcodec_parameters_to_context(codec_ctx, ist->par) followed by
    // avcodec_parameters_from_context(par, codec_ctx) is the identity in the
    // local parameter model.
    let mut par = inputs[in_file].f.streams[ist.stream].ist.par.clone();
    let codec_tag = par.codec_tag;

    let mut fr = ms.frame_rate;

    let filters = opt_match_per_stream_str(&o.options, "filter", fc, ms.ost.st);
    if filters.is_some() {
        eprintln!(
            "Filtergraph '{}' was specified, but codec copy was selected. Filtering and streamcopy cannot be used together.",
            filters.unwrap_or("")
        );
        return Err(AVERROR_EINVAL);
    }

    // avcodec_alloc_context3(NULL) + parameters_to_context + av_opt_set_dict:
    // the local model has AVCodecParameters only, so options stay in the
    // dictionary for the muxer/codec factory.

    // !codec_tag: no AVOutputFormat codec tag table in the local muxers, so
    // av_codec_get_tag2() cannot produce a tag and the input tag is kept.
    par.codec_tag = codec_tag;

    if fr.num == 0 {
        fr = inputs[in_file].f.streams[ist.stream].ist.framerate;
    }

    let in_st = &inputs[in_file].f.ctx.streams[inputs[in_file].f.streams[ist.stream].ist.st];
    let st = &mut fc.streams[ms.ost.st];
    if fr.num != 0 {
        st.avg_frame_rate = fr;
    } else {
        st.avg_frame_rate = in_st.avg_frame_rate;
    }

    // copy timebase while removing common factors
    if st.time_base.num <= 0 || st.time_base.den <= 0 {
        if fr.num != 0 {
            st.time_base = av_inv_q(fr);
        } else {
            st.time_base = av_add_q(in_st.time_base, AVRational::new(0, 1));
        }
    }

    if ms.copy_prior_start == 0 {
        ms.ts_copy_start = if of_start_time == AV_NOPTS_VALUE {
            0
        } else {
            of_start_time
        };
        if copy_ts {
            let ifile = &inputs[in_file].f;
            if ifile.start_time != AV_NOPTS_VALUE {
                ms.ts_copy_start = ms.ts_copy_start.max(ifile.start_time + ifile.ts_offset);
            }
        }
    }

    // coded side data is not modelled by the local AVStream/AVCodecParameters.

    match par.codec_type {
        AVMEDIA_TYPE_AUDIO => {
            if (par.block_align == 1 || par.block_align == 1152 || par.block_align == 576)
                && par.codec_id == AV_CODEC_ID_MP3
            {
                par.block_align = 0;
            }
            if par.codec_id == AV_CODEC_ID_AC3 {
                par.block_align = 0;
            }
        }
        AVMEDIA_TYPE_VIDEO => {
            let sar = if ms.ost.frame_aspect_ratio.num != 0 {
                let sar = av_mul_q(
                    ms.ost.frame_aspect_ratio,
                    AVRational::new(par.height, par.width),
                );
                eprintln!("Overriding aspect ratio with stream copy may produce invalid files");
                sar
            } else if in_st.sample_aspect_ratio.num != 0 {
                in_st.sample_aspect_ratio
            } else {
                par.sample_aspect_ratio
            };
            fc.streams[ms.ost.st].sample_aspect_ratio = sar;
            par.sample_aspect_ratio = sar;
            fc.streams[ms.ost.st].r_frame_rate = in_st.r_frame_rate;
        }
        _ => {}
    }

    ms.par_in = par;
    Ok(())
}

/// `set_encoder_id()`: stamp the "encoder" tag with the library ident and
/// codec name (unless bitexact).
pub fn set_encoder_id(ms: &mut MuxStream, codec: &CodecDesc, file_bitexact: bool) {
    let cname = codec.name;
    let encoder_string = if !file_bitexact && !ms.ost.bitexact {
        format!("{LIBAVCODEC_IDENT} {cname}")
    } else {
        format!("Lavc {cname}")
    };
    ms.ost.encoder_id = Some(encoder_string);
}

/// `AV_CODEC_FLAG_*` values used by the muxer-init port.
pub mod codec_flag {
    pub const QSCALE: i32 = 1 << 1;
    pub const GLOBAL_HEADER: i32 = 1 << 22;
    pub const BITEXACT: i32 = 1 << 23;
}

/// `FF_QP2LAMBDA` (ffmpeg.h).
pub const FF_QP2LAMBDA: i32 = 118;

/// `av_opt_set(st, "disposition", ...)`: parse the stream disposition names
/// (libavformat/options_table.h) or a numeric value.
pub fn parse_disposition(s: &str) -> Option<i32> {
    use rustmpeg_format_core::context::disposition as disp;
    let v = match s {
        "default" => disp::DEFAULT,
        "dub" => disp::DUB,
        "original" => disp::ORIGINAL,
        "comment" => disp::COMMENT,
        "lyrics" => disp::LYRICS,
        "karaoke" => disp::KARAOKE,
        "forced" => disp::FORCED,
        "hearing_impaired" => disp::HEARING_IMPAIRED,
        "visual_impaired" => disp::VISUAL_IMPAIRED,
        "clean_effects" => disp::CLEAN_EFFECTS,
        "attached_pic" => disp::ATTACHED_PIC,
        "timed_thumbnails" => disp::TIMED_THUMBNAILS,
        "captions" => disp::CAPTIONS,
        "descriptions" => disp::DESCRIPTIONS,
        "metadata" => disp::METADATA,
        "dependent" => disp::DEPENDENT,
        "still_image" => disp::STILL_IMAGE,
        _ => {
            let (v, used) = crate::ffmpeg_demux::c_strtol(s, 0);
            if used == 0 || used != s.len() {
                return None;
            }
            v as i32
        }
    };
    Some(v)
}

/// Names consumed by fftools itself (never forwarded to a codec's option
/// table). Local stand-in for `av_opt_find()` over `AVCodecContext`.
const FFTOOLS_CONSUMED_OPTS: &[&str] = &[
    "c", "ss", "t", "to", "sseof", "itsoffset", "itsscale", "map", "map_metadata",
    "map_chapters", "metadata", "filter", "filter_complex", "disposition",
    "frames", "stream_loop", "discard", "tag", "q", "fps_mode", "fpsmax",
    "pass", "passlogfile", "stats_enc_pre", "stats_enc_post", "stats_mux_pre",
    "stats_enc_pre_fmt", "stats_enc_post_fmt", "stats_mux_pre_fmt",
    "enc_time_base", "shortest", "reinit_filter", "drop_changed", "attach",
    "program", "stream_group", "copytb", "copyts", "start_at_zero",
];

/// `filter_codec_opts()` reduced to the local model: per-stream matched
/// options that are not consumed by fftools become encoder options.
pub fn collect_codec_opts(
    o: &MuxOptions,
    s: &AVFormatContext,
    st: usize,
    dst: &mut Option<AVDictionary>,
    opts_used: &mut Option<AVDictionary>,
) {
    for (k, v) in &o.options {
        let (base, spec) = match k.find(':') {
            Some(p) => (&k[..p], &k[p + 1..]),
            None => (k.as_str(), ""),
        };
        let matched = match check_stream_specifier(s, st, spec) {
            Ok(m) => m > 0,
            Err(_) => continue,
        };
        if !matched {
            continue;
        }
        if FFTOOLS_CONSUMED_OPTS.contains(&base) {
            continue;
        }
        av_dict_set(dst, Some(base), Some(v), 0);
        av_dict_set(opts_used, Some(k), Some(""), 0);
    }
}

/// `check_avoptions()`: fail on the first leftover option.
pub fn check_avoptions(m: &Option<AVDictionary>) -> Result<(), i32> {
    if let Some(e) = av_dict_iterate(m.as_ref(), None) {
        eprintln!("Option {} not found.", e.key);
        return Err(rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND);
    }
    Ok(())
}

/// `ost_add()`: create one output stream, wire it to its source and
/// initialize codec/filter parameters.
pub fn ost_add(
    mux: &mut Muxer,
    o: &MuxOptions,
    inputs: &mut [Demuxer],
    type_: i32,
    ist: Option<InputStreamRef>,
    ofilter: Option<OutputFilterRef>,
) -> Result<usize, i32> {
    // st = avformat_new_stream(oc, NULL)
    mux.fc.new_stream();
    let st_idx = mux.fc.streams.len() - 1;
    let ms_idx = mux_stream_alloc(mux, type_);

    if ist.is_some() || ofilter.is_some() {
        let sch_idx = mux.nb_sch_stream_idx as i32;
        mux.nb_sch_stream_idx += 1;
        mux.sch_stream_idx.push(mux.of.streams[ms_idx].ost.index);
        mux.of.streams[ms_idx].sch_idx = sch_idx;
    }

    if let Some((_, v)) = o
        .opt_list("streamid")
        .into_iter()
        .find(|(spec, _)| spec.parse::<usize>().ok() == Some(ms_idx))
    {
        let (id, consumed) = crate::ffmpeg_demux::c_strtol(&v, 0);
        if v.is_empty() || consumed != v.len() {
            eprintln!("Invalid stream id: {v}");
            return Err(AVERROR_EINVAL);
        }
        mux.fc.streams[st_idx].id = id as i32;
    }

    {
        let ms = &mut mux.of.streams[ms_idx];
        ms.par_in = AVCodecParameters::default();
        ms.last_mux_dts = AV_NOPTS_VALUE;
        ms.ost.st = st_idx;
        ms.ost.ist = ist;
        ms.ost.kf.ref_pts = AV_NOPTS_VALUE;
        ms.par_in.codec_type = type_;
        ms.par_in.codec_id = AV_CODEC_ID_NONE;
    }
    mux.fc.streams[st_idx].codecpar.codec_type = type_;

    if type_ == AVMEDIA_TYPE_VIDEO {
        if let Some(ir) = ist {
            mux.fc.streams[st_idx].disposition =
                inputs[ir.file].f.ctx.streams[ir.stream].disposition;
        }
        if let Some(disp) =
            opt_match_per_stream_str(&o.options, "disposition", &mux.fc, st_idx).map(str::to_string)
        {
            match parse_disposition(&disp) {
                Some(v) => mux.fc.streams[st_idx].disposition = v,
                None => return Err(AVERROR_EINVAL),
            }
        }
        mux.fc.streams[st_idx].disposition &=
            rustmpeg_format_core::context::disposition::ATTACHED_PIC;
    }

    let desc = choose_encoder(o, &mux.fc, &mut mux.of.streams[ms_idx])?;
    if let Some(desc) = desc.as_ref() {
        let enc_idx = mux.next_sch_idx_enc;
        mux.next_sch_idx_enc += 1;
        let mut enc = Encoder::alloc(desc.id, "enc")?;
        if let Some(ctx) = enc.enc_ctx.as_mut() {
            ctx.codec_type = type_;
        }
        mux.of.streams[ms_idx].ost.enc = Some(enc);
        mux.of.streams[ms_idx].sch_idx_enc = enc_idx;
        mux.of.streams[ms_idx].log_name =
            format!("{}/{}", mux.of.streams[ms_idx].log_name, desc.name);
    } else {
        if ofilter.is_some() {
            eprintln!(
                "Streamcopy requested for output stream fed from a complex filtergraph. Filtering and streamcopy cannot be used together."
            );
            return Err(AVERROR_EINVAL);
        }
        mux.of.streams[ms_idx].log_name = format!("{}/copy", mux.of.streams[ms_idx].log_name);
    }

    // av_log(ost, AV_LOG_VERBOSE, "Created %s stream from ...") is dropped:
    // log levels are not modelled by this CLI.

    mux.of.streams[ms_idx].pkt = Some(AVPacket::default());

    let mut encoder_opts: Option<AVDictionary> = None;
    let mut enc_tb = AVRational::new(0, 1);

    if mux.of.streams[ms_idx].ost.enc.is_some() {
        // filter_codec_opts()
        collect_codec_opts(
            o,
            &mux.fc,
            st_idx,
            &mut encoder_opts,
            &mut mux.enc_opts_used,
        );

        // preset file
        let preset = opt_match_per_stream_str(&o.options, "pre", &mux.fc, st_idx).map(str::to_string);
        if let Some(preset) = preset {
            let codec_name = mux.of.streams[ms_idx]
                .ost
                .enc
                .as_ref()
                .and_then(|e| e.codec.as_ref().map(|c| c.name().to_string()));
            match get_preset_file_2(&preset, codec_name.as_deref()) {
                Ok(data) => {
                    let mut data: &[u8] = &data;
                    loop {
                        let Some(line) = get_line(&mut data) else { break };
                        if line.is_empty() || line.starts_with('#') {
                            continue;
                        }
                        let Some((k, v)) = line.split_once('=') else {
                            eprintln!("Invalid line found in the preset file.");
                            return Err(AVERROR_EINVAL);
                        };
                        av_dict_set(&mut encoder_opts, Some(k), Some(v), AV_DICT_DONT_OVERWRITE);
                        if data.is_empty() {
                            break;
                        }
                    }
                }
                Err(_) => {
                    eprintln!("Preset {preset} specified, but could not be opened.");
                    return Err(AVERROR_EINVAL);
                }
            }
        }

        // -reinit_opts
        if let Some(r) = opt_match_per_stream_str(&o.options, "reinit_opts", &mux.fc, st_idx) {
            if type_ == AVMEDIA_TYPE_VIDEO || type_ == AVMEDIA_TYPE_AUDIO {
                mux.of.streams[ms_idx].enc_reinit_opts = Some(r.to_string());
            }
        }

        // encoder stats
        let enc_stats_pre =
            opt_match_per_stream_str(&o.options, "stats_enc_pre", &mux.fc, st_idx).map(str::to_string);
        if let Some(path) = enc_stats_pre {
            if type_ == AVMEDIA_TYPE_VIDEO || type_ == AVMEDIA_TYPE_AUDIO {
                let mut format = "{fidx} {sidx} {n} {t}".to_string();
                if let Some(f) =
                    opt_match_per_stream_str(&o.options, "stats_enc_pre_fmt", &mux.fc, st_idx)
                {
                    format = f.to_string();
                }
                let has_ist = mux.of.streams[ms_idx].ost.ist.is_some();
                let mut es = EncStats::default();
                enc_stats_init(has_ist, &mut es, true, &path, &format, &mut mux.enc_stats_files)?;
                mux.of.streams[ms_idx].ost.enc_stats_pre = Some(es);
            }
        }
        let enc_stats_post =
            opt_match_per_stream_str(&o.options, "stats_enc_post", &mux.fc, st_idx).map(str::to_string);
        if let Some(path) = enc_stats_post {
            if type_ == AVMEDIA_TYPE_VIDEO || type_ == AVMEDIA_TYPE_AUDIO {
                let mut format = "{fidx} {sidx} {n} {t}".to_string();
                if let Some(f) =
                    opt_match_per_stream_str(&o.options, "stats_enc_post_fmt", &mux.fc, st_idx)
                {
                    format = f.to_string();
                }
                let has_ist = mux.of.streams[ms_idx].ost.ist.is_some();
                let mut es = EncStats::default();
                enc_stats_init(has_ist, &mut es, false, &path, &format, &mut mux.enc_stats_files)?;
                mux.of.streams[ms_idx].ost.enc_stats_post = Some(es);
            }
        }
        let mux_stats =
            opt_match_per_stream_str(&o.options, "stats_mux_pre", &mux.fc, st_idx).map(str::to_string);
        if let Some(path) = mux_stats {
            if type_ == AVMEDIA_TYPE_VIDEO || type_ == AVMEDIA_TYPE_AUDIO {
                let mut format = "{fidx} {sidx} {n} {t}".to_string();
                if let Some(f) =
                    opt_match_per_stream_str(&o.options, "stats_mux_pre_fmt", &mux.fc, st_idx)
                {
                    format = f.to_string();
                }
                let has_ist = mux.of.streams[ms_idx].ost.ist.is_some();
                enc_stats_init(has_ist, &mut mux.of.streams[ms_idx].stats, false, &path, &format,
                               &mut mux.enc_stats_files)?;
            }
        }

        // -enc_time_base
        if let Some(tb) =
            opt_match_per_stream_str(&o.options, "enc_time_base", &mux.fc, st_idx).map(str::to_string)
        {
            if type_ == AVMEDIA_TYPE_SUBTITLE {
                eprintln!("-enc_time_base not supported for subtitles, ignoring");
            } else if tb == "demux" {
                enc_tb = AVRational::new(crate::ffmpeg_enc::ENC_TIME_BASE_DEMUX, 0);
            } else if tb == "filter" {
                enc_tb = AVRational::new(crate::ffmpeg_enc::ENC_TIME_BASE_FILTER, 0);
            } else {
                match av_parse_ratio(&tb, i32::MAX) {
                    Ok(q) if q.den > 0 && q.num >= 0 => enc_tb = q,
                    _ => {
                        eprintln!("Invalid time base: {tb}");
                        return Err(AVERROR_EINVAL);
                    }
                }
            }
        }

        // Apply encoder options to the codec parameters.
        let btree: BTreeMap<String, String> = encoder_opts
            .as_ref()
            .map(|d| {
                d.entries()
                    .iter()
                    .filter_map(|e| e.value.as_ref().map(|v| (e.key.clone(), v.clone())))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(enc) = mux.of.streams[ms_idx].ost.enc.as_mut() {
            enc.encoder_opts = btree.clone();
            enc.apply_enc_options(&btree)?;
        }
        check_avoptions(&encoder_opts)?;
    } else {
        collect_codec_opts(
            o,
            &mux.fc,
            st_idx,
            &mut encoder_opts,
            &mut mux.enc_opts_used,
        );
    }

    if o.bitexact {
        mux.of.streams[ms_idx].ost.bitexact = true;
    } else {
        let enc_bitexact = mux.of.streams[ms_idx]
            .ost
            .enc
            .as_ref()
            .is_some_and(|enc| (enc.flags & codec_flag::BITEXACT) != 0);
        mux.of.streams[ms_idx].ost.bitexact = enc_bitexact;
    }

    if let Some(desc) = desc.as_ref() {
        set_encoder_id(&mut mux.of.streams[ms_idx], desc, mux.of.bitexact);
    }

    if let Some(tb) =
        opt_match_per_stream_str(&o.options, "time_base", &mux.fc, st_idx).map(str::to_string)
    {
        match av_parse_ratio(&tb, i32::MAX) {
            Ok(q) if q.num > 0 && q.den > 0 => mux.fc.streams[st_idx].time_base = q,
            _ => {
                eprintln!("Invalid time base: {tb}");
                return Err(AVERROR_EINVAL);
            }
        }
    }

    mux.of.streams[ms_idx].max_frames =
        opt_match_per_stream_int(&o.options, "frames", &mux.fc, st_idx).unwrap_or(INT64_MAX);
    for (spec, _) in o.opt_list("frames") {
        if spec.is_empty() && type_ != AVMEDIA_TYPE_VIDEO {
            eprintln!("Applying unspecific -frames to non video streams, maybe you meant -vframes?");
            break;
        }
    }

    mux.of.streams[ms_idx].copy_prior_start = opt_match_per_stream_int(
        &o.options,
        "copy_prior_start",
        &mux.fc,
        st_idx,
    )
    .map_or(-1, |v| v as i32);

    if let Some(bsfs) = opt_match_per_stream_str(&o.options, "bsf", &mux.fc, st_idx) {
        if !bsfs.is_empty() {
            crate::ffmpeg_demux::BsfChain::parse(bsfs).map_err(|e| {
                eprintln!(
                    "Error parsing bitstream filter sequence '{}': {}",
                    bsfs,
                    rustmpeg_util::av_err2str(e)
                );
                e
            })?;
            mux.of.streams[ms_idx].bsf_ctx = Some(bsfs.to_string());
        }
    }

    if let Some(codec_tag) =
        opt_match_per_stream_str(&o.options, "tag", &mux.fc, st_idx).map(str::to_string)
    {
        let (tag, consumed) = crate::ffmpeg_demux::c_strtol(&codec_tag, 0);
        let tag = if consumed != codec_tag.len() {
            let mut buf = [0u8; 4];
            let n = codec_tag.len().min(4);
            buf[..n].copy_from_slice(&codec_tag.as_bytes()[..n]);
            u32::from_le_bytes(buf)
        } else {
            tag as u32
        };
        mux.fc.streams[st_idx].codecpar.codec_tag = tag;
        mux.of.streams[ms_idx].par_in.codec_tag = tag;
        if let Some(enc) = mux.of.streams[ms_idx].ost.enc.as_mut() {
            enc.codec_tag = tag;
        }
    }

    let qscale = opt_match_per_stream_dbl(&o.options, "q", &mux.fc, st_idx).unwrap_or(-1.0);
    if let Some(enc) = mux.of.streams[ms_idx].ost.enc.as_mut() {
        if qscale >= 0.0 {
            enc.flags |= codec_flag::QSCALE;
            enc.global_quality = (f64::from(FF_QP2LAMBDA) * qscale) as i32;
        } else {
            enc.global_quality = 0; // enc_ctx->global_quality, not modelled
        }
    }

    // sch_mux_stream_buffering(): the synchronous sink has no queue.

    mux.of.streams[ms_idx].ost.bits_per_raw_sample = opt_match_per_stream_int(
        &o.options,
        "bits_per_raw_sample",
        &mux.fc,
        st_idx,
    )
    .map_or(0, |v| v as i32);
    mux.of.streams[ms_idx].ost.fix_sub_duration_heartbeat = opt_match_per_stream_int(
        &o.options,
        "fix_sub_duration_heartbeat",
        &mux.fc,
        st_idx,
    )
    .is_some_and(|v| v != 0);

    if mux.format_flags.global_header {
        if let Some(enc) = mux.of.streams[ms_idx].ost.enc.as_mut() {
            enc.flags |= codec_flag::GLOBAL_HEADER;
        }
    }
    // AVFMT_FIXED_FRAMESIZE flag2 is not part of the local Encoder model.

    mux.of.streams[ms_idx].copy_initial_nonkeyframes = opt_match_per_stream_int(
        &o.options,
        "copy_initial_nonkeyframes",
        &mux.fc,
        st_idx,
    )
    .is_some_and(|v| v != 0);

    let mut keep_pix_fmt = false;
    let mut vsync_method = VSYNC_AUTO;

    let copy_ts = get_bool(&o.options, "copyts").unwrap_or(false);
    let format_name = mux.format_name.clone();
    {
        let ctx = StreamInitCtx {
            o,
            inputs: &*inputs,
            format_name: &format_name,
            format_flags: mux.format_flags,
            copy_ts,
        };
        match type_ {
            AVMEDIA_TYPE_VIDEO => new_stream_video(
                &mut mux.fc,
                &ctx,
                &mut mux.of.streams[ms_idx],
                desc.as_ref(),
                &mut keep_pix_fmt,
                &mut vsync_method,
            )?,
            AVMEDIA_TYPE_AUDIO => {
                new_stream_audio(&mut mux.fc, o, &mut mux.of.streams[ms_idx])?
            }
            AVMEDIA_TYPE_SUBTITLE => {
                new_stream_subtitle(&mut mux.fc, o, &mut mux.of.streams[ms_idx], ctx.inputs)?
            }
            _ => {}
        }
    }
    let autoscale = !opt_match_per_stream_int(&o.options, "autoscale", &mux.fc, st_idx)
        .is_some_and(|v| v == 0);

    if mux.of.streams[ms_idx].ost.enc.is_some()
        && (type_ == AVMEDIA_TYPE_VIDEO || type_ == AVMEDIA_TYPE_AUDIO)
    {
        ost_bind_filter(
            mux,
            ms_idx,
            ofilter,
            o,
            &*inputs,
            enc_tb,
            vsync_method,
            keep_pix_fmt,
            autoscale,
            false,
            desc.as_ref(),
        )?;
    } else if let Some(ir) = ist {
        let mut src = crate::ffmpeg_demux::SchedulerNode::default();
        let decoding = if mux.of.streams[ms_idx].ost.enc.is_some() {
            crate::ffmpeg_demux::DECODING_FOR_OST
        } else {
            0
        };
        crate::ffmpeg_demux::ist_use(&mut inputs[ir.file], ir.stream, decoding, &mut src)?;
        mux.of.streams[ms_idx].sch_idx_src = src.idx;
    }

    if let Some(ir) = ist {
        if mux.of.streams[ms_idx].ost.enc.is_none() {
            let of_start_time = mux.of.start_time;
            streamcopy_init(
                o,
                &mut mux.fc,
                &mut mux.of.streams[ms_idx],
                &*inputs,
                of_start_time,
                copy_ts,
                &mut encoder_opts,
            )?;
        }
        // copy estimated duration as a hint to the muxer
        let in_st = &inputs[ir.file].f.ctx.streams[inputs[ir.file].f.streams[ir.stream].ist.st];
        if in_st.duration > 0 {
            mux.of.streams[ms_idx].stream_duration = in_st.duration;
            mux.of.streams[ms_idx].stream_duration_tb = in_st.time_base;
        }
    }

    // Encoder id metadata (av_dict_set with DONT_OVERWRITE).
    if let Some(id) = mux.of.streams[ms_idx].ost.encoder_id.clone() {
        let mut dict = metadata_to_dict(&mux.fc.streams[st_idx].metadata);
        av_dict_set(&mut dict, Some("encoder"), Some(&id), AV_DICT_DONT_OVERWRITE);
        mux.fc.streams[st_idx].metadata = dict_to_metadata(&dict);
    }

    Ok(ms_idx)
}

/// `av_parse_ratio(&q, s, max, 0, NULL)` wrapper returning the upstream error
/// code on failure.
pub fn parse_ratio(s: &str, max: i32) -> Result<AVRational, i32> {
    av_parse_ratio(s, max)
}

/// Convert `AVDictionary` to the local metadata vector.
#[must_use]
pub fn dict_to_metadata(d: &Option<AVDictionary>) -> Vec<(String, String)> {
    d.as_ref().map_or_else(Vec::new, |d| {
        d.entries()
            .iter()
            .filter_map(|e| e.value.as_ref().map(|v| (e.key.clone(), v.clone())))
            .collect()
    })
}

/// Convert the local metadata vector to an `AVDictionary`.
#[must_use]
pub fn metadata_to_dict(m: &[(String, String)]) -> Option<AVDictionary> {
    let mut d = None;
    for (k, v) in m {
        av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    d
}

// ---------------------------------------------------------------------
// Metadata

/// Result of `parse_meta_type()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMetaType {
    pub type_: char,
    pub index: i32,
    pub stream_spec: String,
}

/// `parse_meta_type()`: parse a `[g|s[:spec]|c[:idx]|p[:idx]]` specifier.
pub fn parse_meta_type(arg: &str) -> Result<ParsedMetaType, i32> {
    let mut out = ParsedMetaType {
        type_: 'g',
        index: 0,
        stream_spec: String::new(),
    };
    let mut chars = arg.chars();
    let Some(first) = chars.next() else {
        return Ok(out);
    };
    out.type_ = first;
    let rest = chars.as_str();
    match first {
        'g' => {}
        's' => {
            if !rest.is_empty() && !rest.starts_with(':') {
                eprintln!("Invalid metadata specifier {rest}.");
                return Err(AVERROR_EINVAL);
            }
            out.stream_spec = rest.strip_prefix(':').unwrap_or("").to_string();
        }
        'c' | 'p' => {
            if let Some(idx) = rest.strip_prefix(':') {
                let (v, _) = crate::ffmpeg_demux::c_strtol(idx, 0);
                out.index = v as i32;
            }
        }
        _ => {
            eprintln!("Invalid metadata type {first}.");
            return Err(AVERROR_EINVAL);
        }
    }
    Ok(out)
}

/// `of_add_metadata()`: apply `-metadata[:spec] key=value` to the output.
pub fn of_add_metadata(mux: &mut Muxer, o: &MuxOptions) -> Result<(), i32> {
    for meta in &o.metadata {
        let Some((key, val)) = meta.raw.split_once('=') else {
            eprintln!("No '=' character in metadata string {}.", meta.raw);
            return Err(AVERROR_EINVAL);
        };
        let parsed = parse_meta_type(&meta.spec)?;

        if parsed.type_ == 's' {
            let mut matched = false;
            for j in 0..mux.fc.streams.len() {
                let ret = check_stream_specifier(&mux.fc, j, &parsed.stream_spec)?;
                if ret > 0 {
                    let mut dict = metadata_to_dict(&mux.fc.streams[j].metadata);
                    av_dict_set(&mut dict, Some(key), if val.is_empty() { None } else { Some(val) }, 0);
                    mux.fc.streams[j].metadata = dict_to_metadata(&dict);
                    matched = true;
                }
            }
            if !matched {
                // upstream silently does nothing when the specifier matches
                // no stream in of_add_metadata (only of_map_metadata errors)
            }
        } else {
            let mut dict = match parsed.type_ {
                'g' => metadata_to_dict(&mux.format_metadata),
                'c' => {
                    if parsed.index < 0 || parsed.index as usize >= mux.chapters.len() {
                        eprintln!("Invalid chapter index {} in metadata specifier.", parsed.index);
                        return Err(AVERROR_EINVAL);
                    }
                    metadata_to_dict(&mux.chapters[parsed.index as usize].metadata)
                }
                'p' => {
                    if parsed.index < 0 || parsed.index as usize >= mux.programs.len() {
                        eprintln!("Invalid program index {} in metadata specifier.", parsed.index);
                        return Err(AVERROR_EINVAL);
                    }
                    metadata_to_dict(&mux.programs[parsed.index as usize].metadata)
                }
                _ => {
                    eprintln!("Invalid metadata specifier {}.", meta.spec);
                    return Err(AVERROR_EINVAL);
                }
            };
            av_dict_set(&mut dict, Some(key), if val.is_empty() { None } else { Some(val) }, 0);
            match parsed.type_ {
                'g' => mux.format_metadata = dict_to_metadata(&dict),
                'c' => mux.chapters[parsed.index as usize].metadata = dict_to_metadata(&dict),
                'p' => mux.programs[parsed.index as usize].metadata = dict_to_metadata(&dict),
                _ => {}
            }
        }
    }
    Ok(())
}

/// `copy_chapters()`: rescale chapter timestamps into the output timeline.
pub fn copy_chapters(
    in_chapters: &[AVChapter],
    ifile_ts_offset: i64,
    ofile_start_time: i64,
    ofile_recording_time: i64,
    out_chapters: &mut Vec<AVChapter>,
    copy_metadata: bool,
) {
    for in_ch in in_chapters {
        let start_time = if ofile_start_time == AV_NOPTS_VALUE {
            0
        } else {
            ofile_start_time
        };
        let ts_off = av_rescale_q(
            start_time - ifile_ts_offset,
            AV_TIME_BASE_Q,
            in_ch.time_base,
        );
        let rt = if ofile_recording_time == INT64_MAX {
            INT64_MAX
        } else {
            av_rescale_q(ofile_recording_time, AV_TIME_BASE_Q, in_ch.time_base)
        };

        if in_ch.end < ts_off {
            continue;
        }
        if rt != INT64_MAX && in_ch.start > rt + ts_off {
            break;
        }

        let mut out_ch = in_ch.clone();
        out_ch.start = 0.max(in_ch.start - ts_off);
        out_ch.end = rt.min(in_ch.end - ts_off);
        if !copy_metadata {
            out_ch.metadata.clear();
        }
        out_chapters.push(out_ch);
    }
}

/// Location of a metadata dictionary for `copy_metadata()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictLoc {
    InFormat(usize),
    InStream(usize, usize),
    OutFormat,
    OutStream(usize),
    OutChapter(usize),
    OutProgram(usize),
}

fn dict_get(inputs: &[Demuxer], mux: &Muxer, loc: DictLoc) -> Option<AVDictionary> {
    match loc {
        DictLoc::InFormat(i) => metadata_to_dict(&inputs[i].f.format_metadata),
        DictLoc::InStream(f, s) => {
            let st = inputs[f].f.streams[s].ist.st;
            metadata_to_dict(&inputs[f].f.ctx.streams[st].metadata)
        }
        DictLoc::OutFormat => metadata_to_dict(&mux.format_metadata),
        DictLoc::OutStream(i) => {
            let st = mux.of.streams[i].ost.st;
            metadata_to_dict(&mux.fc.streams[st].metadata)
        }
        DictLoc::OutChapter(i) => mux.chapters.get(i).and_then(|c| metadata_to_dict(&c.metadata)),
        DictLoc::OutProgram(i) => mux.programs.get(i).and_then(|p| metadata_to_dict(&p.metadata)),
    }
}

fn dict_set(mux: &mut Muxer, loc: DictLoc, d: Option<AVDictionary>) {
    let v = dict_to_metadata(&d);
    match loc {
        DictLoc::OutFormat => mux.format_metadata = v,
        DictLoc::OutStream(i) => {
            let st = mux.of.streams[i].ost.st;
            mux.fc.streams[st].metadata = v;
        }
        DictLoc::OutChapter(i) => {
            if let Some(c) = mux.chapters.get_mut(i) {
                c.metadata = v;
            }
        }
        DictLoc::OutProgram(i) => {
            if let Some(p) = mux.programs.get_mut(i) {
                p.metadata = v;
            }
        }
        DictLoc::InFormat(_) | DictLoc::InStream(_, _) => {}
    }
}

/// `copy_metadata()`: copy one metadata dictionary from input to output.
#[allow(clippy::too_many_arguments)]
pub fn copy_metadata(
    mux: &mut Muxer,
    ic: Option<usize>,
    inputs: &[Demuxer],
    outspec: &str,
    inspec: &str,
    metadata_global_manual: &mut bool,
    metadata_streams_manual: &mut bool,
    metadata_chapters_manual: &mut bool,
) -> Result<(), i32> {
    let type_in = parse_meta_type(inspec)?;
    let type_out = parse_meta_type(outspec)?;

    if type_in.type_ == 'g' || type_out.type_ == 'g' || (outspec.is_empty() && ic.is_none()) {
        *metadata_global_manual = true;
    }
    if type_in.type_ == 's' || type_out.type_ == 's' || (outspec.is_empty() && ic.is_none()) {
        *metadata_streams_manual = true;
    }
    if type_in.type_ == 'c' || type_out.type_ == 'c' || (outspec.is_empty() && ic.is_none()) {
        *metadata_chapters_manual = true;
    }

    let Some(ic) = ic else {
        return Ok(());
    };

    let loc_in = match type_in.type_ {
        'g' => DictLoc::InFormat(ic),
        's' => {
            let mut found = None;
            for i in 0..inputs[ic].f.ctx.streams.len() {
                let ret = check_stream_specifier(&inputs[ic].f.ctx, i, &type_in.stream_spec)?;
                if ret > 0 {
                    found = Some(DictLoc::InStream(ic, i));
                    break;
                }
            }
            match found {
                Some(l) => l,
                None => {
                    eprintln!(
                        "Stream specifier {} does not match  any streams.",
                        type_in.stream_spec
                    );
                    return Err(AVERROR_EINVAL);
                }
            }
        }
        'c' => {
            eprintln!(
                "Invalid chapter index {} while processing metadata maps.",
                type_in.index
            );
            return Err(AVERROR_EINVAL);
        }
        'p' => {
            eprintln!(
                "Invalid program index {} while processing metadata maps.",
                type_in.index
            );
            return Err(AVERROR_EINVAL);
        }
        _ => return Err(AVERROR_EINVAL),
    };

    let meta_in = dict_get(inputs, mux, loc_in);

    match type_out.type_ {
        's' => {
            let mut any = false;
            for i in 0..mux.of.streams.len() {
                let st = mux.of.streams[i].ost.st;
                let ret = check_stream_specifier(&mux.fc, st, &type_out.stream_spec)?;
                if ret > 0 {
                    let mut dst = dict_get(inputs, mux, DictLoc::OutStream(i));
                    av_dict_copy(&mut dst, meta_in.as_ref(), AV_DICT_DONT_OVERWRITE);
                    dict_set(mux, DictLoc::OutStream(i), dst);
                    any = true;
                }
            }
            let _ = any;
        }
        'g' => {
            let mut dst = dict_get(inputs, mux, DictLoc::OutFormat);
            av_dict_copy(&mut dst, meta_in.as_ref(), AV_DICT_DONT_OVERWRITE);
            dict_set(mux, DictLoc::OutFormat, dst);
        }
        'c' => {
            if type_out.index < 0 || type_out.index as usize >= mux.chapters.len() {
                eprintln!(
                    "Invalid chapter index {} while processing metadata maps.",
                    type_out.index
                );
                return Err(AVERROR_EINVAL);
            }
            let loc = DictLoc::OutChapter(type_out.index as usize);
            let mut dst = dict_get(inputs, mux, loc);
            av_dict_copy(&mut dst, meta_in.as_ref(), AV_DICT_DONT_OVERWRITE);
            dict_set(mux, loc, dst);
        }
        'p' => {
            if type_out.index < 0 || type_out.index as usize >= mux.programs.len() {
                eprintln!(
                    "Invalid program index {} while processing metadata maps.",
                    type_out.index
                );
                return Err(AVERROR_EINVAL);
            }
            let loc = DictLoc::OutProgram(type_out.index as usize);
            let mut dst = dict_get(inputs, mux, loc);
            av_dict_copy(&mut dst, meta_in.as_ref(), AV_DICT_DONT_OVERWRITE);
            dict_set(mux, loc, dst);
        }
        _ => return Err(AVERROR_EINVAL),
    }
    Ok(())
}

/// `REENC_MASK()`.
fn reenc_mask(type_: i32) -> u32 {
    1u32 << (type_ as u32)
}

/// One entry of the `reenc_delete_keys` table.
struct ReencDeleteKey {
    key: &'static str,
    flags: i32,
    reenc_mask: u32,
}

const REENC_AUDIO_ONLY: u32 = 1u32 << (AVMEDIA_TYPE_AUDIO as u32);
const REENC_VIDEO_ONLY: u32 = 1u32 << (AVMEDIA_TYPE_VIDEO as u32);
const REENC_ANY: u32 = REENC_AUDIO_ONLY | REENC_VIDEO_ONLY;

/// `reenc_delete_keys[]` (ffmpeg_mux_init.c), in order.
const REENC_DELETE_KEYS: &[ReencDeleteKey] = &[
    ReencDeleteKey { key: "iTunPGAP", flags: 0, reenc_mask: REENC_AUDIO_ONLY },
    ReencDeleteKey { key: "comment-iTunPGAP-eng", flags: 0, reenc_mask: REENC_AUDIO_ONLY },
    ReencDeleteKey { key: "iTunSMPB", flags: 0, reenc_mask: REENC_AUDIO_ONLY },
    ReencDeleteKey { key: "comment-iTunSMPB-eng", flags: 0, reenc_mask: REENC_AUDIO_ONLY },
    ReencDeleteKey { key: "gapless_playback", flags: 0, reenc_mask: REENC_AUDIO_ONLY },
    ReencDeleteKey { key: "iTunNORM", flags: 0, reenc_mask: REENC_AUDIO_ONLY },
    ReencDeleteKey { key: "comment-iTunNORM-eng", flags: 0, reenc_mask: REENC_AUDIO_ONLY },
    ReencDeleteKey { key: "encoded_by", flags: 0, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "encoding_tool", flags: 0, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "vendor_id", flags: 0, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "BPS", flags: AV_DICT_IGNORE_SUFFIX, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "DURATION", flags: AV_DICT_IGNORE_SUFFIX, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "NUMBER_OF_BYTES", flags: AV_DICT_IGNORE_SUFFIX, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "NUMBER_OF_FRAMES", flags: AV_DICT_IGNORE_SUFFIX, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "_STATISTICS_TAGS", flags: AV_DICT_IGNORE_SUFFIX, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "_STATISTICS_WRITING_APP", flags: AV_DICT_IGNORE_SUFFIX, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "_STATISTICS_WRITING_DATE_UTC", flags: AV_DICT_IGNORE_SUFFIX, reenc_mask: REENC_ANY },
    ReencDeleteKey { key: "major_brand", flags: 0, reenc_mask: 0 },
    ReencDeleteKey { key: "minor_version", flags: 0, reenc_mask: 0 },
    ReencDeleteKey { key: "compatible_brands", flags: 0, reenc_mask: 0 },
];

/// `meta_spec_matches()`.
pub fn meta_spec_matches(
    oc: &AVFormatContext,
    st: Option<usize>,
    spec: &str,
) -> Result<bool, i32> {
    let parsed = parse_meta_type(spec)?;
    if !spec.is_empty() {
        if parsed.type_ == 'g' && st.is_some() {
            return Ok(false);
        }
        if parsed.type_ == 's' {
            let Some(st) = st else {
                return Ok(false);
            };
            let ret = check_stream_specifier(oc, st, &parsed.stream_spec)?;
            return Ok(ret > 0);
        }
        if parsed.type_ == 'c' || parsed.type_ == 'p' {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `reenc_delete_metadata_key()`: 1 = delete, 0 = keep.
pub fn reenc_delete_metadata_key(
    o: &MuxOptions,
    oc: &AVFormatContext,
    st: Option<usize>,
    family: &str,
    key: &str,
    flags: i32,
) -> Result<bool, i32> {
    for (spec, keep) in o.opt_list("keep_metadata") {
        if !meta_spec_matches(oc, st, &spec)? {
            continue;
        }
        if flags & AV_DICT_IGNORE_SUFFIX != 0 {
            if keep == family || keep == key {
                return Ok(false);
            }
        } else if key == keep {
            return Ok(false);
        }
    }
    for meta in &o.metadata {
        if meta.spec.is_empty() && st.is_some() {
            continue;
        }
        if !meta_spec_matches(oc, st, &meta.spec)? {
            continue;
        }
        let klen = meta.raw.find('=').unwrap_or(meta.raw.len());
        if key.len() == klen && key.starts_with(&meta.raw[..klen]) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `reenc_delete_stale_metadata()`: drop metadata invalidated by re-encoding.
pub fn reenc_delete_stale_metadata(
    o: &MuxOptions,
    oc: &AVFormatContext,
    st: Option<usize>,
    dict: &mut Option<AVDictionary>,
    kind: &str,
    mask: u32,
) -> Result<(), i32> {
    for entry in REENC_DELETE_KEYS {
        if entry.reenc_mask != 0 && (entry.reenc_mask & mask) == 0 {
            continue;
        }
        let mut prev: Option<AVDictionaryEntry> = None;
        loop {
            let e = av_dict_get(dict.as_ref(), entry.key, prev.as_ref(), entry.flags | AV_DICT_MATCH_CASE)
                .cloned();
            let Some(e) = e else { break };
            let ret = reenc_delete_metadata_key(o, oc, st, entry.key, &e.key, entry.flags)?;
            if !ret {
                prev = Some(e);
                continue;
            }
            if (mask & entry.reenc_mask) != 0 {
                eprintln!(
                    "Discarding {} metadata '{}' because {} stream is being re-encoded. Use '-keep_metadata {}' to keep it.",
                    kind,
                    e.key,
                    if kind == "stream" { "the" } else { "a" },
                    e.key
                );
            }
            av_dict_set(dict, Some(&e.key), None, 0);
            prev = None;
        }
    }
    Ok(())
}

/// `copy_meta()`: copy metadata/chapters from inputs and prune stale keys.
pub fn copy_meta(mux: &mut Muxer, o: &MuxOptions, inputs: &[Demuxer]) -> Result<(), i32> {
    let mut metadata_global_manual = false;
    let mut metadata_streams_manual = false;
    let mut metadata_chapters_manual = false;

    for (spec, val) in o.opt_list("map_metadata") {
        let (in_file_index, used) = crate::ffmpeg_demux::c_strtol(&val, 0);
        if in_file_index >= inputs.len() as i64 {
            eprintln!(
                "Invalid input file index {} while processing metadata maps",
                in_file_index
            );
            return Err(AVERROR_EINVAL);
        }
        let inspec = if used < val.len() {
            val[used..].trim_start_matches(':')
        } else {
            ""
        };
        copy_metadata(
            mux,
            Some(in_file_index as usize),
            inputs,
            &spec,
            inspec,
            &mut metadata_global_manual,
            &mut metadata_streams_manual,
            &mut metadata_chapters_manual,
        )?;
    }

    let mut chapters_input_file = o.chapters_input_file;
    if chapters_input_file >= inputs.len() as i32 {
        if chapters_input_file == i32::MAX {
            // first input file that has chapters; none in the local model
            chapters_input_file = -1;
        } else {
            eprintln!("Invalid input file index {chapters_input_file} in chapter mapping.");
            return Err(AVERROR_EINVAL);
        }
    }
    if chapters_input_file >= 0 {
        // Input chapters are not modelled by the local demuxers, so the
        // source list is empty (upstream would iterate ctx->chapters).
        let mut out = std::mem::take(&mut mux.chapters);
        copy_chapters(
            &[],
            inputs[chapters_input_file as usize].f.ts_offset,
            mux.of.start_time,
            mux.of.recording_time,
            &mut out,
            !metadata_chapters_manual,
        );
        mux.chapters = out;
    }

    if !metadata_global_manual && !inputs.is_empty() {
        let mut dict = metadata_to_dict(&mux.format_metadata);
        let src = metadata_to_dict(&inputs[0].f.format_metadata);
        av_dict_copy(&mut dict, src.as_ref(), AV_DICT_DONT_OVERWRITE);
        if mux.of.recording_time != INT64_MAX {
            av_dict_set(&mut dict, Some("duration"), None, 0);
        }
        for k in ["creation_time", "company_name", "product_name", "product_version"] {
            av_dict_set(&mut dict, Some(k), None, 0);
        }
        mux.format_metadata = dict_to_metadata(&dict);
    }

    for (spec, _) in o.opt_list("keep_metadata") {
        let parsed = parse_meta_type(&spec)?;
        if parsed.type_ == 'c' || parsed.type_ == 'p' {
            eprintln!(
                "-keep_metadata:{}: chapter and program metadata filtering is not supported and will be ignored.",
                spec
            );
        } else if parsed.type_ == 's' {
            for j in 0..mux.fc.streams.len() {
                check_stream_specifier(&mux.fc, j, &parsed.stream_spec)?;
            }
        }
    }

    // Prune format-level metadata when audio/video is re-encoded.
    let mut mask = 0u32;
    for ms in &mux.of.streams {
        if ms.ost.enc.is_some() {
            mask |= reenc_mask(ms.ost.type_);
        }
    }
    {
        let mut dict = metadata_to_dict(&mux.format_metadata);
        reenc_delete_stale_metadata(o, &mux.fc, None, &mut dict, "format", mask)?;
        mux.format_metadata = dict_to_metadata(&dict);
    }

    if !metadata_streams_manual {
        for i in 0..mux.of.streams.len() {
            let Some(ist) = mux.of.streams[i].ost.ist else {
                continue;
            };
            let st_idx = mux.of.streams[i].ost.st;
            let in_st = inputs[ist.file].f.streams[ist.stream].ist.st;
            let mut dict = metadata_to_dict(&mux.fc.streams[st_idx].metadata);
            let src = metadata_to_dict(&inputs[ist.file].f.ctx.streams[in_st].metadata);
            av_dict_copy(&mut dict, src.as_ref(), AV_DICT_DONT_OVERWRITE);
            mux.fc.streams[st_idx].metadata = dict_to_metadata(&dict);
        }
    }

    for i in 0..mux.of.streams.len() {
        let is_enc = mux.of.streams[i].ost.enc.is_some();
        let type_ = mux.of.streams[i].ost.type_;
        let st_idx = mux.of.streams[i].ost.st;
        let mut dict = metadata_to_dict(&mux.fc.streams[st_idx].metadata);
        reenc_delete_stale_metadata(
            o,
            &mux.fc,
            Some(st_idx),
            &mut dict,
            "stream",
            if is_enc { reenc_mask(type_) } else { 0 },
        )?;
        mux.fc.streams[st_idx].metadata = dict_to_metadata(&dict);
    }

    Ok(())
}

/// `set_dispositions()`: copy input dispositions, apply manual overrides and
/// mark one default stream per media type.
pub fn set_dispositions(
    fc: &mut AVFormatContext,
    of: &mut OutputFile,
    o: &MuxOptions,
    inputs: &[Demuxer],
) -> Result<(), i32> {
    use rustmpeg_format_core::context::disposition as disp;

    let nb = fc.streams.len();
    let mut dispositions: Vec<Option<String>> = vec![None; nb];
    let mut nb_streams = [0i32; (AVMEDIA_TYPE_NB as usize) + 1];
    let mut have_default = [false; (AVMEDIA_TYPE_NB as usize) + 1];
    let mut have_manual = false;
    let mut ret = Ok(());

    // reset any apic flag set for option stream-spec matching in ost_add
    for st in &mut fc.streams {
        st.disposition = 0;
    }

    for i in 0..nb {
        let type_ = of.streams[i].ost.type_;
        nb_streams[(type_ + 1) as usize] += 1;
        dispositions[i] = opt_match_per_stream_str(&o.options, "disposition", fc, i).map(str::to_string);
        have_manual |= dispositions[i].is_some();
        if let Some(ist) = of.streams[i].ost.ist {
            let in_st = &inputs[ist.file].f.ctx.streams[inputs[ist.file].f.streams[ist.stream].ist.st];
            fc.streams[i].disposition = in_st.disposition;
            if (fc.streams[i].disposition & disp::DEFAULT) != 0 {
                have_default[(type_ + 1) as usize] = true;
            }
        }
    }

    if have_manual {
        for i in 0..nb {
            let Some(d) = dispositions[i].clone() else {
                continue;
            };
            match apply_disposition_string(fc.streams[i].disposition, &d) {
                Some(v) => fc.streams[i].disposition = v,
                None => {
                    ret = Err(AVERROR_EINVAL);
                    break;
                }
            }
        }
    } else {
        for i in 0..nb {
            let type_ = of.streams[i].ost.type_;
            let idx = (type_ + 1) as usize;
            if nb_streams[idx] < 2
                || have_default[idx]
                || (fc.streams[i].disposition & disp::ATTACHED_PIC) != 0
            {
                continue;
            }
            fc.streams[i].disposition |= disp::DEFAULT;
            have_default[idx] = true;
        }
    }

    ret
}

/// `av_opt_set(st, "disposition", ...)`: flags-style string with optional
/// `+`/`-` prefixes and bare names.
pub fn apply_disposition_string(existing: i32, s: &str) -> Option<i32> {
    let mut v = existing;
    for tok in s.split('+') {
        if tok.is_empty() {
            continue;
        }
        if let Some(rest) = tok.strip_prefix('-') {
            let flag = parse_disposition(rest)?;
            v &= !flag;
        } else if let Some(rest) = tok.strip_prefix('+') {
            v |= parse_disposition(rest)?;
        } else {
            v |= parse_disposition(tok)?;
        }
    }
    Some(v)
}

// ---------------------------------------------------------------------
// Forced keyframes

/// `parse_forced_key_frames()`: comma-separated timestamps or
/// `chapters[+offset]`, sorted.
pub fn parse_forced_key_frames(
    kf: &mut KeyframeForceCtx,
    chapters: &[AVChapter],
    spec: &str,
) -> Result<(), i32> {
    let mut pts: Vec<i64> = Vec::new();
    for p in spec.split(',') {
        if let Some(rest) = p.strip_prefix("chapters") {
            let mut t = 0i64;
            if !rest.is_empty() {
                if av_parse_time(&mut t, rest, true) < 0 {
                    eprintln!("Invalid chapter time offset: {rest}");
                    return Err(AVERROR_EINVAL);
                }
            }
            for c in chapters {
                pts.push(av_rescale_q(c.start, c.time_base, AV_TIME_BASE_Q) + t);
            }
        } else {
            let mut t = 0i64;
            if av_parse_time(&mut t, p, true) < 0 {
                eprintln!("Invalid keyframe time: {p}");
                return Err(AVERROR_EINVAL);
            }
            pts.push(t);
        }
    }
    pts.sort_unstable();
    kf.pts = pts;
    kf.index = 0;
    Ok(())
}

/// `process_forced_keyframes()`: parse `-force_key_frames` per stream.
pub fn process_forced_keyframes(mux: &mut Muxer, o: &MuxOptions) -> Result<(), i32> {
    for i in 0..mux.of.streams.len() {
        let st_idx = mux.of.streams[i].ost.st;
        let spec = opt_match_per_stream_str(&o.options, "force_key_frames", &mux.fc, st_idx)
            .map(str::to_string);
        let is_video_enc = mux.of.streams[i].ost.type_ == AVMEDIA_TYPE_VIDEO
            && mux.of.streams[i].ost.enc.is_some();
        let Some(spec) = spec else { continue };
        if !is_video_enc {
            continue;
        }
        if let Some(expr) = spec.strip_prefix("expr:") {
            match rustmpeg_util::eval::AVExpr::parse(expr, &FORCED_KEYFRAMES_CONST_NAMES) {
                Ok(e) => mux.of.streams[i].ost.kf.pexpr = Some(e),
                Err(e) => {
                    eprintln!("Invalid force_key_frames expression '{expr}'");
                    return Err(e);
                }
            }
            let kf = &mut mux.of.streams[i].ost.kf;
            kf.expr_const_values[FKF_N] = 0.0;
            kf.expr_const_values[FKF_N_FORCED] = 0.0;
            kf.expr_const_values[FKF_PREV_FORCED_N] = f64::NAN;
            kf.expr_const_values[FKF_PREV_FORCED_T] = f64::NAN;
        } else if spec == "source" {
            mux.of.streams[i].ost.kf.type_ = KF_FORCE_SOURCE;
        } else if spec == "scd_metadata" {
            mux.of.streams[i].ost.kf.type_ = KF_FORCE_SCD_METADATA;
        } else {
            parse_forced_key_frames(&mut mux.of.streams[i].ost.kf, &mux.chapters, &spec)?;
        }
    }
    Ok(())
}

/// `of_add_programs()`: build `AVProgram` objects from `-program` specs.
pub fn of_add_programs(mux: &mut Muxer, o: &MuxOptions) -> Result<(), i32> {
    for (i, (_spec, val)) in o.opt_list("program").into_iter().enumerate() {
        let mut dict: Option<AVDictionary> = None;
        let ret = av_dict_parse_string(&mut dict, Some(&val), "=", ":", AV_DICT_MULTIKEY);
        if ret < 0 {
            eprintln!("Error parsing program specification {val}");
            return Err(ret);
        }
        let mut progid = i as i32 + 1;
        if let Some(e) = av_dict_get(dict.as_ref(), "program_num", None, 0) {
            let (id, _) = crate::ffmpeg_demux::c_strtol(e.value.as_deref().unwrap_or("0"), 0);
            progid = id as i32;
            av_dict_set(&mut dict, Some("program_num"), None, 0);
        }
        let prog_idx = match mux.programs.iter().position(|p| p.id == progid) {
            Some(p) => p,
            None => {
                mux.programs.push(AVProgram {
                    id: progid,
                    ..AVProgram::default()
                });
                mux.programs.len() - 1
            }
        };
        if let Some(e) = av_dict_get(dict.as_ref(), "title", None, 0) {
            let mut md = metadata_to_dict(&mux.programs[prog_idx].metadata);
            av_dict_set(&mut md, Some(&e.key), e.value.as_deref(), 0);
            mux.programs[prog_idx].metadata = dict_to_metadata(&md);
            av_dict_set(&mut dict, Some("title"), None, 0);
        }
        let mut prev: Option<AVDictionaryEntry> = None;
        loop {
            let e = av_dict_get(dict.as_ref(), "st", prev.as_ref(), 0).cloned();
            let Some(e) = e else { break };
            let (st_num, _) = crate::ffmpeg_demux::c_strtol(e.value.as_deref().unwrap_or("0"), 0);
            if st_num >= 0 && (st_num as usize) < mux.fc.streams.len() {
                let st_num = st_num as usize;
                if !mux.programs[prog_idx].stream_indexes.contains(&st_num) {
                    mux.programs[prog_idx].stream_indexes.push(st_num);
                }
            }
            prev = Some(e);
        }
        for e in dict.as_ref().map(|d| d.entries().to_vec()).unwrap_or_default() {
            if e.key == "st" {
                continue;
            }
            eprintln!("Unknown program key {}.", e.key);
            return Err(AVERROR_EINVAL);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Muxer allocation / opening

impl Muxer {
    /// `mux_alloc()`: a fresh output file object.
    #[must_use]
    pub fn new(index: usize) -> Self {
        Self {
            of: OutputFile::new(index),
            log_name: format!("out#{index}"),
            fc: AVFormatContext::new(""),
            mux: None,
            pb: None,
            sub_heartbeats: Vec::new(),
            sch_idx: index as i32,
            sch_stream_idx: Vec::new(),
            nb_sch_stream_idx: 0,
            opts: None,
            enc_opts_used: None,
            limit_filesize: INT64_MAX,
            last_filesize: 0,
            header_written: false,
            sq_enc: None,
            sq_mux: None,
            sq_pkt: None,
            next_sch_idx_enc: 0,
            enc_stats_files: EncStatsFiles::default(),
            filtergraphs: Vec::new(),
            chapters: Vec::new(),
            programs: Vec::new(),
            format_name: String::new(),
            format_metadata: Vec::new(),
            format_flags: MuxFormatFlags::default(),
            has_codec_tag_table: false,
        }
    }
}

/// `mux_alloc()` into the caller's output file list.
pub fn mux_alloc(muxers: &mut Vec<Muxer>) -> usize {
    let index = muxers.len();
    muxers.push(Muxer::new(index));
    index
}

/// `of_stream_init()` (ffmpeg_mux.c) subset: finalize codec parameters for a
/// muxer stream (called by `of_open` for stream copy and after encoder open).
pub fn of_stream_init(
    fc: &mut AVFormatContext,
    ms: &mut MuxStream,
    format_name: &str,
) -> Result<(), i32> {
    let st_idx = ms.ost.st;

    if let Some(enc) = ms.ost.enc.as_ref() {
        if let Some(par) = enc.enc_ctx.as_ref() {
            let st = &mut fc.streams[st_idx];
            if st.time_base.num <= 0 || st.time_base.den <= 0 {
                st.time_base = av_add_q(enc.time_base, AVRational::new(0, 1));
            }
            st.avg_frame_rate = par.framerate;
            st.sample_aspect_ratio = par.sample_aspect_ratio;
            ms.par_in = par.clone();
        }
    }

    // bsf_init(): the BSF runtime is not linked in this CLI; the chain was
    // parsed in ost_add.

    if ms.stereo3d_set {
        // AV_PKT_DATA_STEREO3D side data is not modelled by the local
        // AVCodecParameters; Matroska keeps the tag it reads.
        if format_name == "matroska" || format_name == "webm" {
            let stereo_mode = match ms.stereo3d_type {
                stereo3d_type::TWO_D => "mono",
                stereo3d_type::SIDEBYSIDE => "left_right",
                _ => "top_bottom",
            };
            let mut dict = metadata_to_dict(&fc.streams[st_idx].metadata);
            av_dict_set(&mut dict, Some("stereo_mode"), Some(stereo_mode), 0);
            fc.streams[st_idx].metadata = dict_to_metadata(&dict);
        }
    }

    if ms.stream_duration != 0 {
        fc.streams[st_idx].duration = av_rescale_q(
            ms.stream_duration,
            ms.stream_duration_tb,
            fc.streams[st_idx].time_base,
        );
    }

    // avcodec_parameters_copy(st->codecpar, ms->par_in)
    fc.streams[st_idx].codecpar = ms.par_in.clone();
    Ok(())
}

/// `of_add_groups()`: stream groups are not part of the local model and the
/// CLI parser does not accept `-stream_group`, so the loop is empty.
pub fn of_add_groups(_mux: &mut Muxer, _o: &MuxOptions) -> Result<(), i32> {
    Ok(())
}

/// `of_open()`: build one output file object (streams, metadata,
/// dispositions, keyframes, sync queues). Writing the header/packets is the
/// job of the muxer (ffmpeg_mux.c), not this function.
pub fn of_open(
    muxers: &mut Vec<Muxer>,
    inputs: &mut [Demuxer],
    o: &MuxOptions,
    filename: &str,
    format_name: &str,
) -> Result<usize, i32> {
    let idx = mux_alloc(muxers);

    let recording_time =
        crate::ffmpeg_demux::resolve_recording_time(o.start_time, o.stop_time, o.recording_time)?;
    let mux = &mut muxers[idx];
    mux.of.recording_time = recording_time;
    mux.of.start_time = o.start_time;
    mux.limit_filesize = o.limit_filesize;
    mux.format_name = format_name.to_string();
    mux.format_flags = mux_format_flags(format_name);

    // av_dict_copy(&mux->opts, o->g->format_opts, 0)
    {
        let mut dict = None;
        for (k, v) in &o.options {
            av_dict_set(&mut dict, Some(k), Some(v), 0);
        }
        mux.opts = dict;
    }

    let filename = if filename == "-" { "pipe:" } else { filename };
    mux.fc = AVFormatContext::new(filename);
    mux.fc.format_name = format_name.to_string();
    mux.fc.format_long_name = String::new();
    mux.log_name = format!("{}/{}", mux.log_name, format_name);

    if recording_time != INT64_MAX {
        mux.fc.duration = recording_time;
    }

    if o.bitexact {
        mux.fc.flags |= AVFMT_FLAG_BITEXACT;
        mux.of.bitexact = true;
    } else {
        mux.of.bitexact = check_opt_bitexact(&o.options, "fflags", AVFMT_FLAG_BITEXACT);
    }

    // -mux_preload / -mux_max_delay go to the muxer options.
    if let Some(preload) = o.options.get("muxpreload").and_then(|v| v.parse::<f64>().ok()) {
        if let Some(dict) = mux.opts.as_mut() {
            let mut d = Some(dict.clone());
            av_dict_set(&mut d, Some("preload"), Some(&((preload * AV_TIME_BASE as f64) as i64).to_string()), 0);
            *dict = d.unwrap();
        }
    }

    // create all output streams for this file
    create_streams(mux, o, inputs)?;

    // check if all codec options have been used
    check_avoptions_used(&o.options, &mux.enc_opts_used)?;
    mux.enc_opts_used = None;

    // NEEDNUMBER / overwrite checks belong to the IO layer (caller).

    // copy metadata and chapters from input files
    copy_meta(mux, o, inputs)?;

    of_add_groups(mux, o)?;
    of_add_programs(mux, o)?;
    of_add_metadata(mux, o)?;

    set_dispositions(&mut mux.fc, &mut mux.of, o, inputs)?;

    process_forced_keyframes(mux, o)?;

    setup_sync_queues(
        mux,
        (o.shortest_buf_duration * AV_TIME_BASE as f32) as i64,
        o.shortest,
    )?;

    mux.of.url = filename.to_string();

    // initialize streamcopy streams
    for i in 0..mux.of.streams.len() {
        if mux.of.streams[i].ost.enc.is_none() {
            of_stream_init(&mut mux.fc, &mut mux.of.streams[i], format_name)?;
        }
    }

    Ok(idx)
}

/// `check_avoptions_used()` (ffmpeg.c) subset: warn about codec options that
/// never matched a stream. There are no AVOption tables in the local model, so
/// only names in [`KNOWN_CODEC_OPTIONS`] are considered.
pub fn check_avoptions_used(
    opts: &SpecMap,
    opts_used: &Option<AVDictionary>,
) -> Result<(), i32> {
    for (key, _v) in opts {
        if av_dict_get(opts_used.as_ref(), key, None, 0).is_some() {
            continue;
        }
        let name = key.split(':').next().unwrap_or(key);
        if !KNOWN_CODEC_OPTIONS.contains(&name) {
            continue;
        }
        eprintln!(
            "Codec AVOption {} has not been used for any stream. The most likely reason is either wrong type (e.g. a video option with no video streams) or that it is a private option of some decoder which was not actually used for any stream.",
            name
        );
    }
    Ok(())
}

/// Codec option names the local `AVCodecParameters`/`Encoder` model knows.
pub const KNOWN_CODEC_OPTIONS: &[&str] = &[
    "b", "ab", "ar", "ac", "sample_fmt", "pix_fmt", "q", "profile", "level",
    "preset", "threads", "compression_level", "channel_layout", "sample_rate",
    "channels", "frame_size", "block_align", "bit_rate",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg_demux::{DemuxGlobals, DemuxOptions};
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_formats_wav::WavDemuxer;

    fn test_wav_bytes(n: usize, sr: u32, ch: u16) -> Vec<u8> {
        let mut v = Vec::new();
        let data_len = (n * 2 * ch as usize) as u32;
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data_len).to_le_bytes());
        v.extend_from_slice(b"WAVE");
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&ch.to_le_bytes());
        v.extend_from_slice(&sr.to_le_bytes());
        v.extend_from_slice(&(sr * u32::from(ch) * 2).to_le_bytes());
        v.extend_from_slice(&(ch * 2).to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..n * ch as usize {
            v.extend_from_slice(&((i as i16).wrapping_mul(3)).to_le_bytes());
        }
        v
    }

    fn make_inputs() -> Vec<Demuxer> {
        let bytes = test_wav_bytes(800, 8000, 1);
        let mut inputs = Vec::new();
        let mut io = MemoryIo::from_slice(&bytes);
        let mut demux = WavDemuxer::new();
        crate::ffmpeg_demux::ifile_open(
            &mut inputs,
            &DemuxOptions::default(),
            "in.wav",
            &mut demux,
            &mut io,
            &DemuxGlobals::default(),
        )
        .unwrap();
        inputs
    }

    /// Parse the real CLI argv so the option map is built exactly like the
    /// binary does, then take the (single) output group.
    fn make_opts(args: &[&str]) -> MuxOptions {
        let argv: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        match crate::opts::parse_commandline(&argv) {
            crate::opts::ParseOutcome::Run(cmd) => {
                MuxOptions::from_output_file(cmd.outputs.last().unwrap())
            }
            other => panic!("expected Run, got {other:?}"),
        }
    }

    fn open_wav_mux(args: &[&str]) -> (Vec<Muxer>, Vec<Demuxer>, usize) {
        let o = make_opts(args);
        let mut inputs = make_inputs();
        let mut muxers = Vec::new();
        let idx = of_open(&mut muxers, &mut inputs, &o, "out.wav", "wav").unwrap();
        (muxers, inputs, idx)
    }

    fn try_open_wav_mux(args: &[&str]) -> Result<usize, i32> {
        let o = make_opts(args);
        let mut inputs = make_inputs();
        let mut muxers = Vec::new();
        of_open(&mut muxers, &mut inputs, &o, "out.wav", "wav")
    }

    #[test]
    fn auto_maps_audio_stream() {
        let (muxers, _inputs, idx) =
            open_wav_mux(&["-i", "in.wav", "-c:a", "pcm_s16le", "out.wav"]);
        let mux = &muxers[idx];
        assert_eq!(mux.of.streams.len(), 1);
        let ms = &mux.of.streams[0];
        assert_eq!(ms.ost.type_, AVMEDIA_TYPE_AUDIO);
        assert_eq!(ms.ost.ist, Some(InputStreamRef { file: 0, stream: 0 }));
        assert!(ms.ost.enc.is_some());
        assert_eq!(mux.fc.streams[0].codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        // set_encoder_id stamps the "encoder" tag on the output stream.
        assert_eq!(
            av_dict_get(
                metadata_to_dict(&mux.fc.streams[0].metadata).as_ref(),
                "encoder",
                None,
                0
            )
            .and_then(|e| e.value.clone()),
            Some(format!("{LIBAVCODEC_IDENT} pcm_s16le"))
        );
    }

    #[test]
    fn manual_map_and_negative_map() {
        let (muxers, _inputs, idx) = open_wav_mux(&[
            "-i", "in.wav", "-map", "0:a", "-c:a", "pcm_s16le", "out.wav",
        ]);
        assert_eq!(muxers[idx].of.streams.len(), 1);

        // A negative map disables the earlier one -> no output streams.
        assert_eq!(
            try_open_wav_mux(&[
                "-i", "in.wav", "-map", "0:a", "-map", "-0:a", "-c:a", "pcm_s16le", "out.wav",
            ]),
            Err(AVERROR_EINVAL)
        );
    }

    #[test]
    fn stream_map_parsing() {
        let inputs = make_inputs();
        let m = parse_stream_map("0:a", &inputs).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].file_index, m[0].stream_index), (0, 0));
        let m = parse_stream_map("0", &inputs).unwrap();
        assert_eq!(m[0].stream_index, 0);
        // ignoring an unused specifier with '?'
        assert!(parse_stream_map("0:v?", &inputs).unwrap().is_empty());
        // invalid input index / non-matching specifier
        assert!(parse_stream_map("1:a", &inputs).is_err());
        assert!(parse_stream_map("0:v", &inputs).is_err());
    }

    #[test]
    fn metadata_global_stream_and_copy() {
        let o = make_opts(&[
            "-i", "in.wav", "-metadata", "title=Hello", "-metadata:s:a", "language=eng",
            "-c:a", "pcm_s16le", "out.wav",
        ]);
        let mut inputs = make_inputs();
        inputs[0].f.ctx.streams[0]
            .metadata
            .push(("artist".into(), "Someone".into()));
        let mut muxers = Vec::new();
        let idx = of_open(&mut muxers, &mut inputs, &o, "out.wav", "wav").unwrap();
        let mux = &muxers[idx];
        let fmt = metadata_to_dict(&mux.format_metadata);
        assert_eq!(
            av_dict_get(fmt.as_ref(), "title", None, 0).and_then(|e| e.value.clone()),
            Some("Hello".into())
        );
        let st = metadata_to_dict(&mux.fc.streams[0].metadata);
        assert_eq!(
            av_dict_get(st.as_ref(), "language", None, 0).and_then(|e| e.value.clone()),
            Some("eng".into())
        );
        // input stream metadata copied by default
        assert_eq!(
            av_dict_get(st.as_ref(), "artist", None, 0).and_then(|e| e.value.clone()),
            Some("Someone".into())
        );
    }

    #[test]
    fn reenc_prunes_stale_metadata() {
        let mut inputs = make_inputs();
        inputs[0].f.ctx.streams[0]
            .metadata
            .push(("encoded_by".into(), "old".into()));

        // Re-encoding an audio stream discards the stale key.
        {
            let o = make_opts(&["-i", "in.wav", "-c:a", "pcm_s16le", "out.wav"]);
            let mut muxers = Vec::new();
            let idx = of_open(&mut muxers, &mut inputs, &o, "out.wav", "wav").unwrap();
            let st = metadata_to_dict(&muxers[idx].fc.streams[0].metadata);
            assert!(av_dict_get(st.as_ref(), "encoded_by", None, 0).is_none());
        }
        // Stream copy keeps it.
        {
            let o = make_opts(&["-i", "in.wav", "-c:a", "copy", "out.wav"]);
            let mut muxers = Vec::new();
            let idx = of_open(&mut muxers, &mut inputs, &o, "out.wav", "wav").unwrap();
            let st = metadata_to_dict(&muxers[idx].fc.streams[0].metadata);
            assert!(av_dict_get(st.as_ref(), "encoded_by", None, 0).is_some());
        }
    }

    #[test]
    fn streamcopy_copies_codecpar() {
        let (muxers, inputs, idx) =
            open_wav_mux(&["-i", "in.wav", "-c:a", "copy", "out.wav"]);
        let mux = &muxers[idx];
        let in_par = &inputs[0].f.ctx.streams[0].codecpar;
        let out_par = &mux.fc.streams[0].codecpar;
        assert_eq!(out_par.codec_id, in_par.codec_id);
        assert_eq!(out_par.codec_type, in_par.codec_type);
        assert_eq!(out_par.sample_rate, in_par.sample_rate);
        assert_eq!(out_par.ch_layout, in_par.ch_layout);
        assert_eq!(out_par.extradata, in_par.extradata);
        assert_eq!(mux.fc.streams[0].time_base, AVRational::new(1, 8000));
    }

    #[test]
    fn dispositions_mark_first_default() {
        let (muxers, _inputs, idx) = open_wav_mux(&[
            "-i", "in.wav", "-map", "0:a", "-map", "0:a", "-c:a", "pcm_s16le", "out.wav",
        ]);
        let fc = &muxers[idx].fc;
        assert_eq!(fc.streams.len(), 2);
        assert!(
            fc.streams[0].disposition
                & rustmpeg_format_core::context::disposition::DEFAULT
                != 0
        );
        assert!(
            fc.streams[1].disposition
                & rustmpeg_format_core::context::disposition::DEFAULT
                == 0
        );

        // Manual disposition overrides the automatic default.
        let (muxers, _inputs, idx) = open_wav_mux(&[
            "-i", "in.wav", "-map", "0:a", "-map", "0:a", "-c:a", "pcm_s16le",
            "-disposition:a:1", "default", "out.wav",
        ]);
        let fc = &muxers[idx].fc;
        assert_eq!(
            fc.streams[0].disposition & rustmpeg_format_core::context::disposition::DEFAULT,
            0
        );
        assert!(
            fc.streams[1].disposition
                & rustmpeg_format_core::context::disposition::DEFAULT
                != 0
        );
    }

    #[test]
    fn meta_type_parsing() {
        let m = parse_meta_type("").unwrap();
        assert_eq!((m.type_, m.index, m.stream_spec.as_str()), ('g', 0, ""));
        let m = parse_meta_type("s:a:0").unwrap();
        assert_eq!((m.type_, m.stream_spec.as_str()), ('s', "a:0"));
        let m = parse_meta_type("c:2").unwrap();
        assert_eq!((m.type_, m.index), ('c', 2));
        let m = parse_meta_type("p:0").unwrap();
        assert_eq!((m.type_, m.index), ('p', 0));
        assert!(parse_meta_type("x").is_err());
        assert!(parse_meta_type("sx").is_err());
    }

    #[test]
    fn enc_stats_format_parsing() {
        let path = std::env::temp_dir()
            .join(format!("rustmpeg-stats-{}.txt", std::process::id()));
        let path = path.to_str().unwrap();
        let mut es = EncStats::default();
        let mut files = EncStatsFiles::default();
        enc_stats_init(true, &mut es, true, path, "pre={n} t={t}", &mut files).unwrap();
        assert_eq!(es.components.len(), 4);
        assert_eq!(es.components[0].type_, EncStatsType::Literal);
        assert_eq!(es.components[1].type_, EncStatsType::FrameNum);
        assert_eq!(es.components[2].type_, EncStatsType::Literal);
        assert_eq!(es.components[3].type_, EncStatsType::PtsTime);
        assert_eq!(es.path.as_deref(), Some(path));

        let mut es2 = EncStats::default();
        assert_eq!(
            enc_stats_init(true, &mut es2, true, path, "{bogus}", &mut files),
            Err(AVERROR_EINVAL)
        );
        // post-only directive in a pre format string
        let mut es3 = EncStats::default();
        assert_eq!(
            enc_stats_init(true, &mut es3, true, path, "{dts}", &mut files),
            Err(AVERROR_EINVAL)
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn matrix_coeffs_parsing() {
        let spec = (0..64)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut dest = [0u16; 64];
        parse_matrix_coeffs(&mut dest, &spec).unwrap();
        assert_eq!(dest[0], 0);
        assert_eq!(dest[63], 63);
        let mut dest = [0u16; 64];
        assert_eq!(parse_matrix_coeffs(&mut dest, "1,2"), Err(AVERROR_EINVAL));
    }

    #[test]
    fn pix_fmt_selection() {
        use rustmpeg_util::pixfmt::{AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P};
        assert!(pixfmt_in_list(&[AV_PIX_FMT_YUV420P], AV_PIX_FMT_YUV420P));
        assert!(!pixfmt_in_list(&[AV_PIX_FMT_YUV420P], AV_PIX_FMT_RGB24));
        assert_eq!(
            choose_pixel_fmt(&[AV_PIX_FMT_YUV420P], AV_PIX_FMT_RGB24, "x"),
            AV_PIX_FMT_YUV420P
        );
        let mut ost = OutputStream::new(0, 0, AVMEDIA_TYPE_VIDEO);
        ost.enc = Some(Encoder::alloc(AV_CODEC_ID_RAWVIDEO, "enc:rawvideo").unwrap());
        assert_eq!(
            pix_fmt_parse(&ost, "yuv420p", &[AV_PIX_FMT_YUV420P]),
            AV_PIX_FMT_YUV420P
        );
        assert_eq!(
            pix_fmt_parse(&ost, "bogusfmt", &[AV_PIX_FMT_YUV420P]),
            rustmpeg_util::pixfmt::AV_PIX_FMT_NONE
        );
    }

    #[test]
    fn forced_keyframes_parse() {
        let mut kf = KeyframeForceCtx::default();
        parse_forced_key_frames(&mut kf, &[], "1.0,0.5,0.25").unwrap();
        assert_eq!(kf.pts, vec![250_000, 500_000, 1_000_000]);
        let chapters = vec![AVChapter {
            start: 2,
            time_base: AVRational::new(1, 1),
            ..AVChapter::default()
        }];
        let mut kf = KeyframeForceCtx::default();
        parse_forced_key_frames(&mut kf, &chapters, "chapters+0.5").unwrap();
        assert_eq!(kf.pts, vec![2_500_000]);
        let mut kf = KeyframeForceCtx::default();
        assert_eq!(
            parse_forced_key_frames(&mut kf, &[], "bogus"),
            Err(AVERROR_EINVAL)
        );
    }

    #[test]
    fn process_forced_keyframes_expr() {
        // The WAV input only has audio, so build a video output stream
        // directly to exercise the video-only keyframe path.
        let mut mux = Muxer::new(0);
        mux.fc.new_stream();
        let ms_idx = mux_stream_alloc(&mut mux, AVMEDIA_TYPE_VIDEO);
        mux.of.streams[ms_idx].ost.st = 0;
        mux.of.streams[ms_idx].ost.enc =
            Some(Encoder::alloc(AV_CODEC_ID_RAWVIDEO, "enc:rawvideo").unwrap());
        let o = make_opts(&[
            "-i", "in.wav", "-force_key_frames", "expr:gte(t,1)", "out.wav",
        ]);
        process_forced_keyframes(&mut mux, &o).unwrap();
        let kf = &mux.of.streams[0].ost.kf;
        assert!(kf.pexpr.is_some());
        assert_eq!(kf.expr_const_values[FKF_N], 0.0);

        // Static timestamps are sorted.
        let mut mux = Muxer::new(0);
        mux.fc.new_stream();
        let ms_idx = mux_stream_alloc(&mut mux, AVMEDIA_TYPE_VIDEO);
        mux.of.streams[ms_idx].ost.st = 0;
        mux.of.streams[ms_idx].ost.enc =
            Some(Encoder::alloc(AV_CODEC_ID_RAWVIDEO, "enc:rawvideo").unwrap());
        let o = make_opts(&["-i", "in.wav", "-force_key_frames", "1,0.5", "out.wav"]);
        process_forced_keyframes(&mut mux, &o).unwrap();
        assert_eq!(mux.of.streams[0].ost.kf.pts, vec![500_000, 1_000_000]);
    }

    #[test]
    fn sync_queues_for_frames_limit() {
        let (muxers, _inputs, idx) = open_wav_mux(&[
            "-i", "in.wav", "-c:a", "pcm_s16le", "-frames:a", "10", "out.wav",
        ]);
        assert_eq!(muxers[idx].of.streams[0].max_frames, 10);
        assert!(muxers[idx].sq_enc.is_some());
    }

    #[test]
    fn copy_chapters_rescales() {
        let in_ch = vec![AVChapter {
            id: 1,
            time_base: AVRational::new(1, 1000),
            start: 1000,
            end: 2000,
            metadata: vec![("title".into(), "c".into())],
        }];
        let mut out = Vec::new();
        copy_chapters(&in_ch, 0, 500_000, INT64_MAX, &mut out, true);
        assert_eq!(out.len(), 1);
        // start 1s - 0.5s offset = 0.5s in a 1/1000 time base
        assert_eq!(out[0].start, 500);
        assert_eq!(out[0].end, 1500);
        assert_eq!(out[0].metadata.len(), 1);

        let mut out = Vec::new();
        copy_chapters(&in_ch, 0, 0, 1_200_000, &mut out, false);
        assert_eq!(out[0].start, 1000);
        assert_eq!(out[0].end, 1200);
        assert!(out[0].metadata.is_empty());
    }

    #[test]
    fn disposition_strings() {
        use rustmpeg_format_core::context::disposition as disp;
        assert_eq!(apply_disposition_string(0, "default"), Some(disp::DEFAULT));
        assert_eq!(
            apply_disposition_string(disp::DEFAULT, "+forced"),
            Some(disp::DEFAULT | disp::FORCED)
        );
        assert_eq!(apply_disposition_string(disp::DEFAULT, "-default"), Some(0));
        assert_eq!(apply_disposition_string(0, "bogus"), None);
    }
}


/// `StreamMap` (ffmpeg.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamMap {
    /// 1 if this mapping is disabled by a negative map.
    pub disabled: bool,
    pub file_index: i32,
    pub stream_index: i32,
    pub group_index: i32,
    /// Name of an output link, for mapping lavfi outputs.
    pub linklabel: Option<String>,
    pub vs: ViewSpecifier,
}

/// `ViewSpecifier` (ffmpeg.h). Parsing lives in ffmpeg_opt.c, not ported;
/// only the "no specifier" value is produced here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ViewSpecifier {
    pub type_: i32,
    pub val: u32,
}

/// `VIEW_SPECIFIER_TYPE_NONE`.
pub const VIEW_SPECIFIER_TYPE_NONE: i32 = 0;

/// `opt_map()` reduced to the local stream model (no groups/programs):
/// parse one `-map` argument into [`StreamMap`] entries.
pub fn parse_stream_map(arg: &str, inputs: &[Demuxer]) -> Result<Vec<StreamMap>, i32> {
    let mut out: Vec<StreamMap> = Vec::new();
    let mut negative = false;
    let mut arg = arg;
    if let Some(rest) = arg.strip_prefix('-') {
        negative = true;
        arg = rest;
    }

    let mut allow_unused = false;
    let mut disabled = false;

    if arg.starts_with('[') {
        // Mapping refers to a lavfi output.
        let close = arg.find(']').ok_or(AVERROR_EINVAL)?;
        let label = &arg[1..close];
        let rest = &arg[close + 1..];
        let (file_idx, spec) = if rest.is_empty() {
            (0i32, "")
        } else {
            let (idx, used) = crate::ffmpeg_demux::c_strtol(rest, 0);
            (idx as i32, rest[used..].trim_start_matches(':').trim_end_matches(']'))
        };
        if file_idx < 0 || file_idx as usize >= inputs.len() {
            eprintln!("Invalid input file index: {file_idx}.");
            return Err(AVERROR_EINVAL);
        }
        let stream_index = inputs[file_idx as usize]
            .f
            .streams
            .iter()
            .position(|_| true)
            .map_or(-1, |_| {
                // The specifier, when present, selects the stream.
                inputs[file_idx as usize]
                    .f
                    .ctx
                    .streams
                    .iter()
                    .enumerate()
                    .find(|(i, _)| {
                        spec.is_empty()
                            || check_stream_specifier(
                                &inputs[file_idx as usize].f.ctx,
                                *i,
                                spec,
                            )
                            .unwrap_or(0)
                                > 0
                    })
                    .map(|(i, _)| i as i32)
                    .unwrap_or(-1)
            });
        out.push(StreamMap {
            disabled: false,
            file_index: file_idx,
            stream_index,
            group_index: -1,
            linklabel: Some(label.to_string()),
            vs: ViewSpecifier::default(),
        });
        return Ok(out);
    }

    let (file_idx, used) = crate::ffmpeg_demux::c_strtol(arg, 0);
    let file_idx = file_idx as i32;
    if file_idx < 0 || file_idx as usize >= inputs.len() {
        eprintln!("Invalid input file index: {file_idx}.");
        return Err(AVERROR_EINVAL);
    }
    arg = &arg[used..];
    let spec = arg.strip_prefix(':').unwrap_or(arg);
    let spec = spec.trim_end_matches('?');
    if arg.ends_with('?') {
        allow_unused = true;
    }
    // Reject trailing garbage beyond an optional '?'.
    let spec_wo_q = spec;
    if spec_wo_q.contains(' ') {
        eprintln!("Trailing garbage after stream specifier: {arg}");
        return Err(AVERROR_EINVAL);
    }

    if negative {
        for m in &mut out {
            if file_idx == m.file_index
                && m.linklabel.is_none()
                && m.stream_index >= 0
                && (m.stream_index as usize) < inputs[file_idx as usize].f.nb_streams
                && check_stream_specifier(
                    &inputs[file_idx as usize].f.ctx,
                    m.stream_index as usize,
                    spec,
                )
                .unwrap_or(0)
                    > 0
            {
                m.disabled = true;
            }
        }
    } else {
        for i in 0..inputs[file_idx as usize].f.nb_streams {
            if check_stream_specifier(&inputs[file_idx as usize].f.ctx, i, spec).unwrap_or(0) <= 0
            {
                continue;
            }
            if inputs[file_idx as usize].f.streams[i].ist.user_set_discard
                == crate::ffmpeg_demux::discard::ALL
            {
                disabled = true;
                continue;
            }
            out.push(StreamMap {
                disabled: false,
                file_index: file_idx,
                stream_index: i as i32,
                group_index: -1,
                linklabel: None,
                vs: ViewSpecifier::default(),
            });
        }
    }

    if out.is_empty() {
        if allow_unused {
            // AV_LOG_VERBOSE: dropped by the CLI's log model
        } else if disabled {
            eprintln!(
                "Stream map '{arg}' matches disabled streams.\nTo ignore this, add a trailing '?' to the map."
            );
            return Err(AVERROR_EINVAL);
        } else {
            eprintln!(
                "Stream map '{arg}' matches no streams.\nTo ignore this, add a trailing '?' to the map."
            );
            return Err(AVERROR_EINVAL);
        }
    }
    Ok(out)
}

fn apply_negative_map(maps: &mut [StreamMap], arg: &str, inputs: &[Demuxer]) -> Result<bool, i32> {
    let mut a = arg;
    if let Some(r) = a.strip_prefix('-') {
        a = r;
    }
    let (file_idx, used) = crate::ffmpeg_demux::c_strtol(a, 0);
    let file_idx = file_idx as i32;
    if file_idx < 0 || file_idx as usize >= inputs.len() {
        eprintln!("Invalid input file index: {file_idx}.");
        return Err(AVERROR_EINVAL);
    }
    let spec = a[used..].trim_start_matches(':');
    let spec = spec.trim_end_matches('?');
    let mut any = false;
    for m in maps.iter_mut() {
        if file_idx == m.file_index
            && m.linklabel.is_none()
            && m.stream_index >= 0
            && (m.stream_index as usize) < inputs[file_idx as usize].f.nb_streams
            && check_stream_specifier(
                &inputs[file_idx as usize].f.ctx,
                m.stream_index as usize,
                spec,
            )
            .unwrap_or(0)
                > 0
        {
            m.disabled = true;
            any = true;
        }
    }
    if !any {
        eprintln!(
            "Stream map '{a}' matches no streams.\nTo ignore this, add a trailing '?' to the map."
        );
        return Err(AVERROR_EINVAL);
    }
    Ok(any)
}

fn st_par<'a>(inputs: &'a [Demuxer], ist: InputStreamRef) -> &'a AVCodecParameters {
    &inputs[ist.file].f.streams[ist.stream].ist.par
}

fn st_time_base<'a>(inputs: &'a [Demuxer], ist: InputStreamRef) -> AVRational {
    let st = inputs[ist.file].f.streams[ist.stream].ist.st;
    inputs[ist.file].f.ctx.streams[st].time_base
}

fn st_stream<'a>(
    inputs: &'a [Demuxer],
    ist: InputStreamRef,
) -> &'a rustmpeg_format_core::context::AVStream {
    let st = inputs[ist.file].f.streams[ist.stream].ist.st;
    &inputs[ist.file].f.ctx.streams[st]
}

/// `map_auto_video()`: pick the "best" video stream (highest resolution,
/// default disposition bonus). Stream groups are absent in the local model.
pub fn map_auto_video(
    mux: &mut Muxer,
    o: &MuxOptions,
    inputs: &mut [Demuxer],
) -> Result<(), i32> {
    if av_guess_codec(&mux.format_name, Some(mux.fc.url.as_str()), AVMEDIA_TYPE_VIDEO) == AV_CODEC_ID_NONE
    {
        return Ok(());
    }

    let mut best_ist: Option<InputStreamRef> = None;
    let mut best_score: i64 = 0;
    for (fi, d) in inputs.iter().enumerate() {
        let mut file_best_ist: Option<InputStreamRef> = None;
        let mut file_best_score: i64 = 0;
        for (si, ds) in d.f.streams.iter().enumerate() {
            if ds.ist.user_set_discard == crate::ffmpeg_demux::discard::ALL
                || ds.ist.par.codec_type != AVMEDIA_TYPE_VIDEO
            {
                continue;
            }
            let desc = avcodec_descriptor_get(ds.ist.par.codec_id);
            if desc.is_some_and(|d| {
                (d.props & rustmpeg_codec_core::codec_desc::AV_CODEC_PROP_ENHANCEMENT) != 0
            }) {
                continue;
            }
            let st = &d.f.ctx.streams[ds.ist.st];
            // No AVSTREAM_EVENT_FLAG_NEW_PACKETS in the local model.
            let score = i64::from(ds.ist.par.width) * i64::from(ds.ist.par.height)
                + 5_000_000 * i64::from((st.disposition & rustmpeg_format_core::context::disposition::DEFAULT) != 0);
            // qcr is unknown here (no codec query API), so the attached-pic
            // exception is not applied.
            if score > file_best_score {
                file_best_score = score;
                file_best_ist = Some(InputStreamRef {
                    file: fi,
                    stream: si,
                });
            }
        }
        if let Some(ist) = file_best_ist {
            let st = st_stream(inputs, ist);
            file_best_score -= 5_000_000
                * i64::from(
                    (st.disposition & rustmpeg_format_core::context::disposition::DEFAULT) != 0,
                );
            if file_best_score > best_score {
                best_score = file_best_score;
                best_ist = Some(ist);
            }
        }
    }
    if let Some(ist) = best_ist {
        ost_add(mux, o, inputs, AVMEDIA_TYPE_VIDEO, Some(ist), None)?;
    }
    Ok(())
}

/// `map_auto_audio()`: pick the stream with the most channels.
pub fn map_auto_audio(
    mux: &mut Muxer,
    o: &MuxOptions,
    inputs: &mut [Demuxer],
) -> Result<(), i32> {
    if av_guess_codec(&mux.format_name, Some(mux.fc.url.as_str()), AVMEDIA_TYPE_AUDIO) == AV_CODEC_ID_NONE
    {
        return Ok(());
    }
    let mut best_ist: Option<InputStreamRef> = None;
    let mut best_score: i32 = 0;
    for (fi, d) in inputs.iter().enumerate() {
        let mut file_best_ist: Option<InputStreamRef> = None;
        let mut file_best_score: i32 = 0;
        for (si, ds) in d.f.streams.iter().enumerate() {
            if ds.ist.user_set_discard == crate::ffmpeg_demux::discard::ALL
                || ds.ist.par.codec_type != AVMEDIA_TYPE_AUDIO
            {
                continue;
            }
            let st = &d.f.ctx.streams[ds.ist.st];
            let score = ds.ist.par.ch_layout.nb_channels
                + 5_000_000
                    * i32::from(
                        (st.disposition & rustmpeg_format_core::context::disposition::DEFAULT) != 0,
                    );
            if score > file_best_score {
                file_best_score = score;
                file_best_ist = Some(InputStreamRef {
                    file: fi,
                    stream: si,
                });
            }
        }
        if let Some(ist) = file_best_ist {
            let st = st_stream(inputs, ist);
            file_best_score -= 5_000_000
                * i32::from(
                    (st.disposition & rustmpeg_format_core::context::disposition::DEFAULT) != 0,
                );
            if file_best_score > best_score {
                best_score = file_best_score;
                best_ist = Some(ist);
            }
        }
    }
    if let Some(ist) = best_ist {
        ost_add(mux, o, inputs, AVMEDIA_TYPE_AUDIO, Some(ist), None)?;
    }
    Ok(())
}

/// `map_auto_subtitle()`: pick the first compatible subtitle stream.
pub fn map_auto_subtitle(
    mux: &mut Muxer,
    o: &MuxOptions,
    inputs: &mut [Demuxer],
) -> Result<(), i32> {
    use rustmpeg_codec_core::codec_desc::{AV_CODEC_PROP_BITMAP_SUB, AV_CODEC_PROP_TEXT_SUB};

    // No subtitle encoder is linked, so only an explicit -c:s can map.
    let subtitle_codec_name = opt_match_per_stream_str(&o.options, "c", &mux.fc, 0);
    let have_enc = false;
    if !have_enc && subtitle_codec_name.is_none() {
        return Ok(());
    }
    let subtitle_codec_name = subtitle_codec_name.map(str::to_string);

    for (fi, d) in inputs.iter().enumerate() {
        for (si, ds) in d.f.streams.iter().enumerate() {
            if ds.ist.par.codec_type != AVMEDIA_TYPE_SUBTITLE {
                continue;
            }
            if ds.ist.user_set_discard == crate::ffmpeg_demux::discard::ALL {
                continue;
            }
            let input_desc = avcodec_descriptor_get(ds.ist.par.codec_id);
            // No subtitle encoder: output descriptor is None.
            let input_props = input_desc
                .map(|d| d.props & (AV_CODEC_PROP_TEXT_SUB | AV_CODEC_PROP_BITMAP_SUB))
                .unwrap_or(0);
            if subtitle_codec_name.is_some() || input_props == 0 {
                ost_add(
                    mux,
                    o,
                    inputs,
                    AVMEDIA_TYPE_SUBTITLE,
                    Some(InputStreamRef {
                        file: fi,
                        stream: si,
                    }),
                    None,
                )?;
                return Ok(());
            }
        }
    }
    Ok(())
}

/// `map_auto_data()`: map data streams whose codec id matches the muxer's
/// guessed data codec.
pub fn map_auto_data(
    mux: &mut Muxer,
    o: &MuxOptions,
    inputs: &mut [Demuxer],
) -> Result<(), i32> {
    let codec_id = av_guess_codec(&mux.format_name, Some(mux.fc.url.as_str()), AVMEDIA_TYPE_DATA);
    if codec_id == AV_CODEC_ID_NONE {
        return Ok(());
    }
    let mut found: Vec<InputStreamRef> = Vec::new();
    for (fi, d) in inputs.iter().enumerate() {
        for (si, ds) in d.f.streams.iter().enumerate() {
            if ds.ist.user_set_discard == crate::ffmpeg_demux::discard::ALL {
                continue;
            }
            if ds.ist.par.codec_type == AVMEDIA_TYPE_DATA && ds.ist.par.codec_id == codec_id {
                found.push(InputStreamRef {
                    file: fi,
                    stream: si,
                });
            }
        }
    }
    for ist in found {
        ost_add(mux, o, inputs, AVMEDIA_TYPE_DATA, Some(ist), None)?;
    }
    Ok(())
}

/// `map_manual()`: map one parsed [`StreamMap`].
pub fn map_manual(
    mux: &mut Muxer,
    o: &MuxOptions,
    inputs: &mut [Demuxer],
    map: &StreamMap,
) -> Result<(), i32> {
    if map.disabled {
        return Ok(());
    }

    if let Some(label) = &map.linklabel {
        // OutputFilter.linklabel is not part of the local filter object;
        // `output_name` is the stand-in used by ost_bind_filter.
        let mut found: Option<OutputFilterRef> = None;
        'outer: for (fg_idx, fg) in mux.filtergraphs.iter().enumerate() {
            for (of_idx, ofp) in fg.outputs.iter().enumerate() {
                if ofp.output_name == *label {
                    found = Some(OutputFilterRef {
                        fg: fg_idx,
                        idx: of_idx,
                    });
                    break 'outer;
                }
            }
        }
        let Some(ofr) = found else {
            eprintln!(
                "Output with label '{}' does not exist in any defined filter graph, or was already used elsewhere.",
                label
            );
            return Err(AVERROR_EINVAL);
        };
        let type_ = mux.filtergraphs[ofr.fg].outputs[ofr.idx].type_;
        ost_add(mux, o, inputs, type_, None, Some(ofr))?;
    } else {
        if map.file_index < 0 || map.file_index as usize >= inputs.len() {
            eprintln!("Invalid input file index: {}.", map.file_index);
            return Err(AVERROR_EINVAL);
        }
        let fi = map.file_index as usize;
        if map.stream_index < 0 || map.stream_index as usize >= inputs[fi].f.nb_streams {
            eprintln!(
                "Invalid stream index {} for input file {}.",
                map.stream_index, fi
            );
            return Err(AVERROR_EINVAL);
        }
        let si = map.stream_index as usize;
        if inputs[fi].f.streams[si].ist.user_set_discard == crate::ffmpeg_demux::discard::ALL {
            eprintln!(
                "Stream #{}:{} is disabled and cannot be mapped.",
                map.file_index, map.stream_index
            );
            return Err(AVERROR_EINVAL);
        }
        let codec_type = inputs[fi].f.streams[si].ist.par.codec_type;
        if (o.subtitle_disable && codec_type == AVMEDIA_TYPE_SUBTITLE)
            || (o.audio_disable && codec_type == AVMEDIA_TYPE_AUDIO)
            || (o.video_disable && codec_type == AVMEDIA_TYPE_VIDEO)
            || (o.data_disable && codec_type == AVMEDIA_TYPE_DATA)
        {
            return Ok(());
        }
        if codec_type == AVMEDIA_TYPE_UNKNOWN && !copy_unknown_streams() {
            eprintln!(
                "Cannot map stream #{}:{} - unsupported type.",
                map.file_index, map.stream_index
            );
            if !ignore_unknown_streams() {
                eprintln!(
                    "If you want unsupported types ignored instead of failing, please use the -ignore_unknown option\nIf you want them copied, please use -copy_unknown"
                );
                return Err(AVERROR_EINVAL);
            }
            return Ok(());
        }
        let ist = InputStreamRef {
            file: fi,
            stream: si,
        };
        ost_add(mux, o, inputs, codec_type, Some(ist), None)?;
    }
    Ok(())
}

/// `-copy_unknown` / `-ignore_unknown` global flags. The local parser stores
/// them in a file group's option map; the defaults (both off) are used here.
#[must_use]
pub fn copy_unknown_streams() -> bool {
    false
}

#[must_use]
pub fn ignore_unknown_streams() -> bool {
    false
}

/// `of_add_attachments()`: create one attachment stream per `-attach`.
pub fn of_add_attachments(mux: &mut Muxer, o: &MuxOptions, inputs: &mut [Demuxer]) -> Result<(), i32> {
    for path in &o.attachments {
        let data = match std::fs::read(path) {
            Ok(d) => d,
            Err(_) => {
                eprintln!("Could not open attachment file {path}.");
                return Err(AVERROR_EINVAL);
            }
        };
        if data.is_empty() {
            eprintln!("Could not get size of the attachment {path}.");
            return Err(AVERROR_EINVAL);
        }
        if data.len() > i32::MAX as usize - 64 {
            eprintln!("Attachment {path} too large.");
            return Err(AVERROR_ERANGE);
        }
        let ms_idx = ost_add(mux, o, inputs, AVMEDIA_TYPE_ATTACHMENT, None, None)?;
        mux.of.streams[ms_idx].par_in.extradata = data;
        let st_idx = mux.of.streams[ms_idx].ost.st;
        let filename = path.rsplit('/').next().unwrap_or(path).to_string();
        let mut dict = metadata_to_dict(&mux.fc.streams[st_idx].metadata);
        av_dict_set(
            &mut dict,
            Some("filename"),
            Some(&filename),
            AV_DICT_DONT_OVERWRITE,
        );
        mux.fc.streams[st_idx].metadata = dict_to_metadata(&dict);
    }
    Ok(())
}

/// `create_streams()`: build all output streams (filter outputs, automatic or
/// manual mapping, attachments).
pub fn create_streams(
    mux: &mut Muxer,
    o: &MuxOptions,
    inputs: &mut [Demuxer],
) -> Result<(), i32> {
    let mut auto_disable: i32 = 0;
    if o.video_disable {
        auto_disable |= 1 << AVMEDIA_TYPE_VIDEO;
    }
    if o.audio_disable {
        auto_disable |= 1 << AVMEDIA_TYPE_AUDIO;
    }
    if o.subtitle_disable {
        auto_disable |= 1 << AVMEDIA_TYPE_SUBTITLE;
    }
    if o.data_disable {
        auto_disable |= 1 << AVMEDIA_TYPE_DATA;
    }

    // Create streams for all unlabeled output pads.
    let mut fg_idx = 0;
    while fg_idx < mux.filtergraphs.len() {
        let mut of_idx = 0;
        while of_idx < mux.filtergraphs[fg_idx].outputs.len() {
            let ofp = &mux.filtergraphs[fg_idx].outputs[of_idx];
            if ofp.bound {
                of_idx += 1;
                continue;
            }
            let type_ = ofp.type_;
            auto_disable |= 1 << type_;
            ost_add(
                mux,
                o,
                inputs,
                type_,
                None,
                Some(OutputFilterRef {
                    fg: fg_idx,
                    idx: of_idx,
                }),
            )?;
            of_idx += 1;
        }
        fg_idx += 1;
    }

    if o.stream_maps.is_empty() {
        if auto_disable & (1 << AVMEDIA_TYPE_VIDEO) == 0 {
            map_auto_video(mux, o, inputs)?;
        }
        if auto_disable & (1 << AVMEDIA_TYPE_AUDIO) == 0 {
            map_auto_audio(mux, o, inputs)?;
        }
        if auto_disable & (1 << AVMEDIA_TYPE_SUBTITLE) == 0 {
            map_auto_subtitle(mux, o, inputs)?;
        }
        if auto_disable & (1 << AVMEDIA_TYPE_DATA) == 0 {
            map_auto_data(mux, o, inputs)?;
        }
    } else {
        let mut stream_maps: Vec<StreamMap> = Vec::new();
        for m in &o.stream_maps {
            if m.starts_with('-') {
                apply_negative_map(&mut stream_maps, m, inputs)?;
            } else {
                let mut parsed = parse_stream_map(m, inputs)?;
                stream_maps.append(&mut parsed);
            }
        }
        for m in &stream_maps {
            map_manual(mux, o, inputs, m)?;
        }
    }

    of_add_attachments(mux, o, inputs)?;

    // fix_sub_duration_heartbeat mappings and -apad need the scheduler /
    // OutputFilter.apad field; documented as not modelled.

    if mux.fc.streams.is_empty() && !mux.format_flags.nostreams {
        eprintln!("Output file does not contain any stream");
        return Err(AVERROR_EINVAL);
    }

    check_stereo3d_leftovers(mux, o)
}

/// `setup_sync_queues()`: decide which streams need synchronization. The
/// scheduler's encoder queue is a plain [`SyncQueue`] here.
pub fn setup_sync_queues(
    mux: &mut Muxer,
    buf_size_us: i64,
    shortest: bool,
) -> Result<(), i32> {
    let mut nb_av_enc = 0;
    let mut nb_audio_fs = 0;
    let mut nb_interleaved = 0;
    let mut limit_frames = false;
    let mut limit_frames_av_enc = false;

    let is_av_enc = |ms: &MuxStream| {
        ms.ost.enc.is_some()
            && (ms.ost.type_ == AVMEDIA_TYPE_VIDEO || ms.ost.type_ == AVMEDIA_TYPE_AUDIO)
    };
    let is_interleaved = |type_: i32| type_ != AVMEDIA_TYPE_ATTACHMENT;

    for ms in &mut mux.of.streams {
        let type_ = ms.ost.type_;
        ms.sq_idx_mux = -1;
        if is_interleaved(type_) {
            nb_interleaved += 1;
        }
        if is_av_enc(ms) {
            nb_av_enc += 1;
        }
        // No capability query: treat every audio encoder as requiring constant
        // frame sizes (the conservative upstream default).
        if ms.ost.enc.is_some() && type_ == AVMEDIA_TYPE_AUDIO {
            nb_audio_fs += 1;
        }
        if ms.max_frames < INT64_MAX {
            limit_frames = true;
            if is_av_enc(ms) {
                limit_frames_av_enc = true;
            }
        }
    }

    let need_enc_queue = (shortest && nb_av_enc > 1) || limit_frames_av_enc || nb_audio_fs > 0;
    if need_enc_queue {
        let mut sq = SyncQueue::new(buf_size_us);
        for ms in &mux.of.streams {
            if !is_av_enc(ms) {
                continue;
            }
            let idx = sq.add_stream(shortest || ms.max_frames < INT64_MAX);
            if ms.max_frames != INT64_MAX {
                sq.limit_frames(idx, ms.max_frames);
            }
        }
        mux.sq_enc = Some(sq);
    }

    if (nb_interleaved > 1 && shortest) || (nb_interleaved > 0 && limit_frames) || nb_audio_fs > 0
    {
        if nb_interleaved > nb_av_enc {
            let mut sq = SyncQueue::new(buf_size_us);
            mux.sq_pkt = Some(AVPacket::default());
            for i in 0..mux.of.streams.len() {
                let type_ = mux.of.streams[i].ost.type_;
                if !is_interleaved(type_) {
                    continue;
                }
                let limit = shortest || mux.of.streams[i].max_frames < INT64_MAX;
                let idx = sq.add_stream(limit);
                mux.of.streams[i].sq_idx_mux = idx;
                let max_frames = mux.of.streams[i].max_frames;
                if max_frames != INT64_MAX {
                    sq.limit_frames(idx, max_frames);
                }
            }
            mux.sq_mux = Some(sq);
        }
    }

    Ok(())
}
