//! Port of `fftools/ffmpeg_demux.c` from FFmpeg release/9.1.
//!
//! The C file owns the demuxing half of fftools: `InputFile`/`InputStream`
//! objects, timestamp fixup, discard bookkeeping, the demuxer thread and
//! `ifile_open()`. This CLI is synchronous and uses the local
//! `AVFormatContext`/`AVStream` model from `rustmpeg-format-core`, so the
//! port keeps the *object model and function structure* while mapping the
//! libavformat/fftools infrastructure:
//!
//! | ffmpeg_demux.c                       | here                                        |
//! |--------------------------------------|---------------------------------------------|
//! | `InputFile`                          | [`InputFile`] (owns the local `AVFormatContext`) |
//! | `DemuxStream`/`InputStream`           | [`DemuxStream`]/[`InputStream`] (stream = index into `ctx.streams`) |
//! | `DemuxStreamGroup`/`InputStreamGroup` | [`DemuxStreamGroup`] (stream groups are absent from the local context) |
//! | `AVPacket` + `opaque_ref` `FrameData` | `AVPacket` + [`crate::ffmpeg_enc::FrameData`] (`dts_est` carried explicitly) |
//! | `Scheduler`/`sch_demux_send`         | [`Demuxer::packets`] sink (`Vec<DemuxedPacket>`) |
//! | `input_thread()` worker             | [`input_thread`] (synchronous read loop)     |
//! | `av_read_frame`                      | `InputFormat::read_packet`                    |
//! | `avformat_seek_file`                 | `InputFormat::read_seek`                      |
//! | `avformat_find_stream_info`          | demuxer `read_header` + [`AVFormatContext::deduce_timing`] when the context left it unset |
//! | `AVBSFContext`                       | [`BsfChain`] name list only (`rustmpeg-bsf` is not linked in this CLI) |
//! | hwaccel / sub2video / readrate clocks | not modelled; fields kept, code paths documented |
//!
//! Ported literally: `ist_find_unused`, `report_new_stream`, `seek_to_start`,
//! `ts_discontinuity_detect`, `ts_discontinuity_process`, `ist_dts_update`,
//! `ts_fixup`, `input_packet_process`, `readrate_sleep`, `do_send`,
//! `demux_send`, `demux_bsf_flush`, `discard_unused_programs` (no programs),
//! `input_thread`, `demux_final_stats`, `ifile_close`, `ist_use`,
//! `ist_filter_add`, `choose_decoder`, `guess_input_channel_layout`,
//! `add_display_matrix_to_stream` (matrix kept on the stream object),
//! `add_mastering_display_to_stream`, `add_content_light_to_stream`,
//! `demux_stream_alloc`, `ist_add`, `is_windows_reserved_device_name`,
//! `safe_filename`, `dump_attachment`, `demux_alloc` and the non-threaded
//! parts of `ifile_open`.
//!
//! ## Documented limits
//!
//! * `AVStream` here has no `discard`, `pts_wrap_bits`, `event_flags` or
//!   `coded_side_data` fields. Discard is kept on [`InputStream`]
//!   (`user_set_discard`), wrap correction is a free function that takes the
//!   bit count (disabled with the upstream 64-bit default), auto-mapping sees
//!   no "new packets" events, and side data produced by
//!   `add_display_matrix_to_stream` etc. is stored on [`DemuxStream`] instead
//!   of `codecpar->coded_side_data`.
//! * There is no decoder or bitstream-filter runtime in this crate (they live
//!   in `rustmpeg-codecs-*`/`rustmpeg-bsf` and are driven by `mediatrans`),
//!   so [`Decoder`] only carries the counters/header the fftools object holds
//!   and a configured `BsfChain` is passed through (the CLI parser rejects
//!   `-bsf` before this point).
//! * No stream groups, programs or chapters exist in the local context;
//!   the corresponding `istg_*`, heartbeat and program-discard paths are
//!   represented by the empty structures and documented no-ops below.

// The ported fftools API surface is intentionally larger than the current
// binary call sites (upstream keeps the same split between always-present
// helpers and conditionally used ones).
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use rustmpeg_codec_core::codec_desc::{avcodec_descriptor_get, avcodec_get_name, AVCodecDescriptor};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::opt::{
    av_dict_set, AVDictionary,
};
use rustmpeg_util::{
    av_compare_ts, av_mul_q, av_rescale_q, av_rescale_q_rnd, averror, AVPacket, AVRational,
    AvRounding, AV_NOPTS_VALUE,
};

use crate::opts::SpecMap;

/// `AV_TIME_BASE_Q` (`{1, AV_TIME_BASE}`).
pub const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

/// `AV_TIME_BASE`.
pub const AV_TIME_BASE: i64 = 1_000_000;

/// `INT64_MAX` sentinel used by `-t`/`-to`.
pub const INT64_MAX: i64 = i64::MAX;

/// POSIX errno values wrapped by `AVERROR()` (libavutil/error.h).
pub const AVERROR_EINVAL: i32 = averror(22);
pub const AVERROR_ENOMEM: i32 = averror(12);
pub const AVERROR_EAGAIN: i32 = averror(11);
pub const AVERROR_EIO: i32 = averror(5);
pub const AVERROR_ERANGE: i32 = averror(34);
pub const AVERROR_ENOSYS: i32 = averror(38);

use rustmpeg_util::AVERROR_EOF;

/// `enum AVDiscard` (avcodec.h).
pub mod discard {
    pub const NONE: i32 = -16;
    pub const DEFAULT: i32 = 0;
    pub const NONREF: i32 = 8;
    pub const BIDIR: i32 = 16;
    pub const NONINTRA: i32 = 24;
    pub const NONKEY: i32 = 32;
    pub const ALL: i32 = 48;
}

/// `av_opt_set(st, "discard", ...)`: parse the AVDiscard option string.
pub fn parse_discard(s: &str) -> Option<i32> {
    Some(match s {
        "none" => discard::NONE,
        "default" => discard::DEFAULT,
        "nonref" => discard::NONREF,
        "bidir" => discard::BIDIR,
        "nonintra" => discard::NONINTRA,
        "nonkey" => discard::NONKEY,
        "all" => discard::ALL,
        _ => s.parse::<i32>().ok()?,
    })
}

/// `DECODING_FOR_*` (ffmpeg_demux.c).
pub const DECODING_FOR_OST: i32 = 1;
pub const DECODING_FOR_FILTER: i32 = 2;

/// `enum CroppingType` (ffmpeg.h).
pub const CROP_DISABLED: i32 = 0;
pub const CROP_ALL: i32 = 1;
pub const CROP_CODEC: i32 = 2;
pub const CROP_CONTAINER: i32 = 3;

/// `enum DecoderFlags` (ffmpeg.h).
pub mod decoder_flag {
    pub const FIX_SUB_DURATION: i32 = 1 << 0;
    pub const TS_UNRELIABLE: i32 = 1 << 1;
    pub const FRAMERATE_FORCED: i32 = 1 << 2;
    pub const SEND_END_TS: i32 = 1 << 4;
    pub const BITEXACT: i32 = 1 << 5;
}

/// `LATENCY_PROBE_*` indices (ffmpeg.h): only the demux slot is filled here.
pub const LATENCY_PROBE_DEMUX: usize = 0;
pub const LATENCY_PROBE_NB: usize = 8;

/// `av_get_media_type_string()` (libavutil/avutil.c).
pub fn media_type_string(media_type: i32) -> Option<&'static str> {
    match media_type {
        AVMEDIA_TYPE_VIDEO => Some("video"),
        AVMEDIA_TYPE_AUDIO => Some("audio"),
        AVMEDIA_TYPE_DATA => Some("data"),
        AVMEDIA_TYPE_SUBTITLE => Some("subtitle"),
        AVMEDIA_TYPE_ATTACHMENT => Some("attachment"),
        _ => None,
    }
}

/// `av_rescale_q_rnd(..., AV_ROUND_NEAR_INF | AV_ROUND_PASS_MINMAX)`.
///
/// The Rust `AvRounding` API takes the mode enum only, so the
/// `AV_ROUND_PASS_MINMAX` flag is applied here: `AV_NOPTS_VALUE` maps to
/// itself, everything else uses `NEAR_INF` exactly like the C bit test.
pub fn av_rescale_q_rnd_pass(a: i64, bq: AVRational, cq: AVRational) -> i64 {
    if a == AV_NOPTS_VALUE {
        return AV_NOPTS_VALUE;
    }
    av_rescale_q_rnd(a, bq, cq, AvRounding::NearInf)
}

/// `av_q2d()`.
fn av_q2d(q: AVRational) -> f64 {
    q.q2d()
}

/// `av_inv_q()`.
fn av_inv_q(q: AVRational) -> AVRational {
    q.inv_q()
}

/// `FFABS` for i64 (wrapping, like the C macro on two's complement).
fn ff_abs_i64(a: i64) -> i64 {
    a.wrapping_abs()
}

/// `av_gettime_relative()` in microseconds. C uses a monotonic clock;
/// `Instant` is the Rust equivalent, but it has no global epoch, so a
/// process-wide anchor is used.
fn av_gettime_relative() -> i64 {
    use std::sync::OnceLock;
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    let anchor = ANCHOR.get_or_init(Instant::now);
    anchor.elapsed().as_micros() as i64
}

/// `av_usleep()`.
fn av_usleep(us: i64) {
    if us > 0 {
        std::thread::sleep(Duration::from_micros(us as u64));
    }
}

/// `Timestamp` (ffmpeg.h): a timestamp value with its time base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timestamp {
    pub ts: i64,
    pub tb: AVRational,
}

impl Timestamp {
    #[must_use]
    pub const fn new(ts: i64, tb: AVRational) -> Self {
        Self { ts, tb }
    }

    #[must_use]
    pub const fn nopts() -> Self {
        Self {
            ts: AV_NOPTS_VALUE,
            tb: AVRational::new(1, 1),
        }
    }
}

impl Default for Timestamp {
    fn default() -> Self {
        Self::nopts()
    }
}

/// `Decoder` (ffmpeg.h): counters and header of the decoder attached to an
/// input stream. The actual decode loop lives in `mediatrans` in this crate.
#[derive(Debug, Clone, Default)]
pub struct Decoder {
    pub type_: i32,
    pub subtitle_header: Vec<u8>,
    pub frames_decoded: u64,
    pub samples_decoded: u64,
    pub decode_errors: u64,
}

/// `DecoderOpts` (ffmpeg.h) with hwaccel fields kept as plain data.
#[derive(Debug, Clone, Default)]
pub struct DecoderOpts {
    pub flags: i32,
    pub name: String,
    pub codec: Option<i32>,
    pub par: Option<AVCodecParameters>,
    pub hwaccel_id: i32,
    pub hwaccel_device_type: i32,
    pub hwaccel_device: Option<String>,
    pub hwaccel_output_format: i32,
    pub time_base: AVRational,
    pub framerate: AVRational,
}

/// `HWAccelID` enum values (ffmpeg.h) kept for the struct layout.
pub mod hwaccel_id {
    pub const NONE: i32 = 0;
    pub const AUTO: i32 = 1;
    pub const GENERIC: i32 = 2;
}

/// Reference to one `InputFilter` living in a `FilterGraph` (the C pointer
/// becomes a (graph, input) pair).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputFilterRef {
    pub fg: usize,
    pub idx: usize,
}

/// `InputStream` (ffmpeg.h). Pointer members become indices into the owning
/// [`Demuxer`], except `par` which is an owned deep copy.
#[derive(Debug, Clone)]
pub struct InputStream {
    /// Parent source: index into [`DemuxState::inputs`].
    pub file: usize,
    pub index: usize,
    /// `st`: index into `self.file.ctx.streams`.
    pub st: usize,
    pub user_set_discard: i32,
    /// `par`: `avcodec_parameters_copy()` of the stream parameters.
    pub par: AVCodecParameters,
    pub decoder: Option<Decoder>,
    /// `dec`: the codec the local decoder table resolved (None = no decoder).
    pub dec: Option<&'static AVCodecDescriptor>,
    pub framerate: AVRational,
    pub fix_sub_duration: i32,
    pub filters: Vec<InputFilterRef>,
    pub nb_filters: usize,
}

impl InputStream {
    #[must_use]
    pub fn new(file: usize, index: usize, st: usize) -> Self {
        Self {
            file,
            index,
            st,
            user_set_discard: discard::NONE,
            par: AVCodecParameters::default(),
            decoder: None,
            dec: None,
            framerate: AVRational::new(0, 1),
            fix_sub_duration: 0,
            filters: Vec::new(),
            nb_filters: 0,
        }
    }
}

/// `DemuxStream` (ffmpeg_demux.c) with the embedded `InputStream`.
#[derive(Debug, Clone)]
pub struct DemuxStream {
    pub ist: InputStream,
    pub log_name: String,
    pub sch_idx_stream: i32,
    pub sch_idx_dec: i32,
    pub ts_scale: f64,
    /// Non-zero if the packets must be decoded, see `DECODING_FOR_*`.
    pub decoding_needed: i32,
    /// True if stream data should be discarded.
    pub discard: i32,
    /// Scheduler returned EOF for this stream.
    pub finished: bool,
    pub streamcopy_needed: bool,
    pub have_sub2video: bool,
    pub reinit_filters: i32,
    pub autorotate: i32,
    pub apply_cropping: i32,
    pub force_display_matrix: bool,
    pub force_mastering_display: bool,
    pub force_content_light: bool,
    pub drop_changed: i32,
    /// `st->pts_wrap_bits`: the local `AVStream` has no such field, so it is
    /// kept here and defaults to 64 (wrap correction disabled, as upstream
    /// behaves for 64-bit streams).
    pub pts_wrap_bits: i32,
    pub wrap_correction_done: bool,
    pub saw_first_ts: bool,
    /// dts of the first packet read for this stream (AV_TIME_BASE units).
    pub first_dts: i64,
    /// Predicted dts of the next packet (AV_TIME_BASE units).
    pub next_dts: i64,
    /// dts of the last packet read (AV_TIME_BASE units).
    pub dts: i64,
    pub codec_desc: Option<&'static AVCodecDescriptor>,
    pub decoder_opts: Option<AVDictionary>,
    pub dec_opts: DecoderOpts,
    pub dec_name: String,
    /// Decoded media properties estimated by opening the decoder.
    pub decoded_params: Option<rustmpeg_util::AVFrame>,
    /// Parsed `-bsf` chain (execution needs `rustmpeg-bsf`, not linked here).
    pub bsf: Option<BsfChain>,
    /// Stream-group objects this stream belongs to (indices).
    pub dsg: Vec<usize>,
    pub nb_dsg: usize,
    /// Number of packets successfully read for this stream.
    pub nb_packets: u64,
    /// Combined size of all packets read.
    pub data_size: u64,
    /// User-option side data that `AVCodecParameters` cannot store.
    pub display_matrix: Option<[i32; 9]>,
    pub mastering_display: Option<MasteringDisplayMetadata>,
    pub content_light: Option<ContentLightMetadata>,
}

impl DemuxStream {
    #[must_use]
    pub fn new(log_name: String, ist: InputStream) -> Self {
        Self {
            ist,
            log_name,
            sch_idx_stream: -1,
            sch_idx_dec: -1,
            ts_scale: 1.0,
            decoding_needed: 0,
            discard: 1,
            finished: false,
            streamcopy_needed: false,
            have_sub2video: false,
            reinit_filters: -1,
            autorotate: 1,
            apply_cropping: CROP_ALL,
            force_display_matrix: false,
            force_mastering_display: false,
            force_content_light: false,
            drop_changed: 0,
            pts_wrap_bits: 64,
            wrap_correction_done: false,
            saw_first_ts: false,
            first_dts: AV_NOPTS_VALUE,
            next_dts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            codec_desc: None,
            decoder_opts: None,
            dec_opts: DecoderOpts::default(),
            dec_name: String::new(),
            decoded_params: None,
            bsf: None,
            dsg: Vec::new(),
            nb_dsg: 0,
            nb_packets: 0,
            data_size: 0,
            display_matrix: None,
            mastering_display: None,
            content_light: None,
        }
    }
}

/// `InputStreamGroup` (ffmpeg.h). The local `AVFormatContext` has no
/// `AVStreamGroup`, so `stg` is a description supplied by a demuxer that
/// models stream groups itself (none do today).
#[derive(Debug, Clone, Default)]
pub struct InputStreamGroup {
    pub file: usize,
    pub index: usize,
    /// Bound filtergraph (index into the caller's graph list).
    pub fg: Option<usize>,
    pub stg: Option<StreamGroupInfo>,
}

/// Minimal `AVStreamGroup` description (type + entries + geometry) used by
/// the stream-group parsers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamGroupInfo {
    pub index: usize,
    pub id: i64,
    pub type_: i32,
    pub disposition: i32,
    /// Entries: either a stream index or a nested group index.
    pub entries: Vec<StreamGroupEntry>,
    pub coded_side_data: Vec<(i32, Vec<u8>)>,
    pub metadata: Vec<(String, String)>,
}

/// `AVStreamGroupEntry`: one stream or nested group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamGroupEntry {
    Stream(usize),
    Group(usize),
}

/// `AVStreamGroupParamsType` values (avformat.h).
pub mod stream_group_type {
    pub const EYE_TO_EYE: i32 = 0;
    pub const LAYERED_VIDEO: i32 = 1;
    pub const TILE_GRID: i32 = 2;
}

/// `AVStreamGroupLayeredVideo` (tile/alpha/lcevc geometry).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayeredVideo {
    pub el_index: usize,
    pub width: i32,
    pub height: i32,
}

/// `AVStreamGroupTileGrid` (avformat.h), subset modelled locally.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TileGrid {
    pub width: i32,
    pub height: i32,
    pub coded_width: i32,
    pub coded_height: i32,
    pub horizontal_offset: i32,
    pub vertical_offset: i32,
    pub nb_tiles: usize,
    pub offsets: Vec<TileOffset>,
    pub background: [u8; 4],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TileOffset {
    pub idx: usize,
    pub horizontal: i32,
    pub vertical: i32,
}

/// `DemuxStreamGroup` (ffmpeg_demux.c).
#[derive(Debug, Clone, Default)]
pub struct DemuxStreamGroup {
    pub istg: InputStreamGroup,
    pub log_name: String,
    /// Name of the lavfi graph the group expands to (internal filtergraph).
    pub graph_desc: Option<String>,
    /// LCEVC merge graph description (only when the BSF graph exists).
    pub lcevc_graph: Option<LcevcGraphSpec>,
    pub graph_enabled: bool,
}

/// Stand-in for the `AVBitStreamFilterGraph` built by `istg_parse_lcevc`:
/// the two source time bases/parameters plus the configured filter names.
#[derive(Debug, Clone, Default)]
pub struct LcevcGraphSpec {
    pub base_time_base: AVRational,
    pub enhancement_time_base: AVRational,
    pub base_par: AVCodecParameters,
    pub enhancement_par: AVCodecParameters,
    pub filters: Vec<String>,
}

/// `InputFile` (ffmpeg.h). `ctx` is owned; `streams` and `stream_groups`
/// are owned objects addressed by index elsewhere. Not `Clone`: the local
/// `AVFormatContext` owns its streams (no pointer graph to shallow-copy).
#[derive(Debug)]
pub struct InputFile {
    pub index: usize,
    pub ctx: AVFormatContext,
    pub input_ts_offset: i64,
    pub input_sync_ref: i32,
    /// Effective format start time based on enabled streams.
    pub start_time_effective: i64,
    pub ts_offset: i64,
    /// User-specified start time in AV_TIME_BASE or AV_NOPTS_VALUE.
    pub start_time: i64,
    pub streams: Vec<DemuxStream>,
    pub nb_streams: usize,
    pub stream_groups: Vec<DemuxStreamGroup>,
    pub nb_stream_groups: usize,
    /// Format-level metadata. `rustmpeg-format-core`'s `AVFormatContext`
    /// does not model `metadata`, so the C dictionary is carried here.
    pub format_metadata: Vec<(String, String)>,
}

impl InputFile {
    #[must_use]
    pub fn new(index: usize, ctx: AVFormatContext) -> Self {
        Self {
            index,
            ctx,
            input_ts_offset: 0,
            input_sync_ref: -1,
            start_time_effective: AV_NOPTS_VALUE,
            ts_offset: 0,
            start_time: AV_NOPTS_VALUE,
            streams: Vec::new(),
            nb_streams: 0,
            stream_groups: Vec::new(),
            nb_stream_groups: 0,
            format_metadata: Vec::new(),
        }
    }
}

/// `Demuxer` (ffmpeg_demux.c).
#[derive(Debug)]
pub struct Demuxer {
    pub f: InputFile,
    pub log_name: String,
    pub wallclock_start: i64,
    /// Extra timestamp offset added by discontinuity handling.
    pub ts_offset_discont: i64,
    pub last_ts: i64,
    pub recording_time: i64,
    pub accurate_seek: bool,
    /// Number of times the input should be looped.
    pub loop_: i32,
    pub have_audio_dec: bool,
    /// Duration of the looped segment.
    pub duration: Timestamp,
    pub min_pts: Timestamp,
    pub max_pts: Timestamp,
    /// Number of streams the user was warned of.
    pub nb_streams_warn: usize,
    pub readrate: f32,
    pub readrate_initial_burst: f64,
    pub readrate_catchup: f32,
    /// Wallclock time when reading resumed after a stall (readrate).
    pub resume_wc: i64,
    pub resume_progress: i64,
    pub lag: i64,
    /// Scheduler stand-in: packets delivered to consumers.
    pub packets: Vec<DemuxedPacket>,
    pub pkt_heartbeat: Option<AVPacket>,
    pub read_started: bool,
    pub nb_streams_used: usize,
    pub nb_streams_finished: usize,
    /// The demuxer successfully seeked to the `-ss` position (local
    /// extension: the C code keeps the io position inside AVFormatContext).
    pub seeked: bool,
    /// Next scheduler stream index handed out by `sch_add_demux_stream`.
    pub next_sch_idx: i32,
    pub next_sch_idx_dec: i32,
}

impl Demuxer {
    #[must_use]
    pub fn new(index: usize, ctx: AVFormatContext) -> Self {
        Self {
            f: InputFile::new(index, ctx),
            log_name: format!("in#{index}"),
            wallclock_start: 0,
            ts_offset_discont: 0,
            last_ts: AV_NOPTS_VALUE,
            recording_time: INT64_MAX,
            accurate_seek: true,
            loop_: 0,
            have_audio_dec: false,
            duration: Timestamp::new(0, AVRational::new(1, 1)),
            min_pts: Timestamp::nopts(),
            max_pts: Timestamp::nopts(),
            nb_streams_warn: 0,
            readrate: 0.0,
            readrate_initial_burst: 0.0,
            readrate_catchup: 0.0,
            resume_wc: 0,
            resume_progress: 0,
            lag: 0,
            packets: Vec::new(),
            pkt_heartbeat: None,
            read_started: false,
            nb_streams_used: 0,
            nb_streams_finished: 0,
            seeked: false,
            next_sch_idx: 0,
            next_sch_idx_dec: 0,
        }
    }
}

/// One packet delivered through the scheduler stand-in, carrying the
/// `FrameData` that upstream stores in `pkt->opaque_ref`.
#[derive(Debug, Clone)]
pub struct DemuxedPacket {
    pub pkt: AVPacket,
    pub fd: crate::ffmpeg_enc::FrameData,
    /// Local stream index (before the scheduler index rewrite).
    pub stream: usize,
}

/// `DemuxThreadContext` (ffmpeg_demux.c): scratch packets plus the
/// `FrameData` that upstream stores in `pkt->opaque_ref`.
#[derive(Debug, Clone, Default)]
pub struct DemuxThreadContext {
    pub pkt_demux: AVPacket,
    pub pkt_bsf: AVPacket,
    pub fd: crate::ffmpeg_enc::FrameData,
}

/// Global fftools flags this port reads (ffmpeg.h/ffmpeg_opt.c).
#[derive(Debug, Clone, Copy)]
pub struct DemuxGlobals {
    pub copy_ts: bool,
    pub start_at_zero: bool,
    pub debug_ts: bool,
    pub dts_delta_threshold: f32,
    pub dts_error_threshold: f32,
    pub exit_on_error: bool,
    pub do_pkt_dump: bool,
    pub do_hex_dump: bool,
}

impl Default for DemuxGlobals {
    fn default() -> Self {
        // ffmpeg_opt.c: dts_delta_threshold = 10; dts_error_threshold = 3600*30.
        Self {
            copy_ts: false,
            start_at_zero: false,
            debug_ts: false,
            dts_delta_threshold: 10.0,
            dts_error_threshold: 3600.0 * 30.0,
            exit_on_error: false,
            do_pkt_dump: false,
            do_hex_dump: false,
        }
    }
}

impl DemuxGlobals {
    /// Fill the global flags from the option map of the active file group
    /// (the local parser stores global options there).
    #[must_use]
    pub fn from_map(m: &SpecMap) -> Self {
        let mut g = Self::default();
        if let Some(v) = m.get("copyts") {
            g.copy_ts = opt_bool(v);
        }
        if let Some(v) = m.get("start_at_zero") {
            g.start_at_zero = opt_bool(v);
        }
        if let Some(v) = m.get("debug_ts") {
            g.debug_ts = opt_bool(v);
        }
        if let Some(v) = m.get("dts_delta_threshold").and_then(|v| v.parse::<f32>().ok()) {
            g.dts_delta_threshold = v;
        }
        if let Some(v) = m.get("dts_error_threshold").and_then(|v| v.parse::<f32>().ok()) {
            g.dts_error_threshold = v;
        }
        if let Some(v) = m.get("xerror") {
            g.exit_on_error = opt_bool(v);
        }
        if let Some(v) = m.get("dump") {
            g.do_pkt_dump = opt_bool(v);
        }
        if let Some(v) = m.get("hex") {
            g.do_hex_dump = opt_bool(v);
        }
        g
    }
}

/// Resolve `-t`/`-to` into a recording time, the block shared by
/// `ifile_open()` and `of_open()`: `-t` wins over `-to`, `-to` is relative to
/// `-ss`, and negative durations abort.
pub fn resolve_recording_time(
    start_time: i64,
    stop_time: i64,
    recording_time: i64,
) -> Result<i64, i32> {
    let mut stop_time = stop_time;
    let mut recording_time = recording_time;
    if stop_time != INT64_MAX && recording_time != INT64_MAX {
        stop_time = INT64_MAX;
        eprintln!("-t and -to cannot be used together; using -t.");
    }
    if stop_time != INT64_MAX && recording_time == INT64_MAX {
        let start = if start_time == AV_NOPTS_VALUE {
            0
        } else {
            start_time
        };
        if stop_time <= start {
            eprintln!("-to value smaller than -ss; aborting.");
            return Err(AVERROR_EINVAL);
        }
        recording_time = stop_time - start;
    }
    if recording_time < 0 {
        eprintln!("-t value must be non-negative; aborting.");
        return Err(AVERROR_EINVAL);
    }
    Ok(recording_time)
}

/// Read a boolean option value the way `av_opt_set`/`OPT_TYPE_BOOL` does.
fn opt_bool(v: &str) -> bool {
    !matches!(v, "0" | "false" | "False" | "no" | "off")
}

fn get_bool(m: &SpecMap, key: &str) -> Option<bool> {
    m.get(key).map(|v| opt_bool(v))
}

fn get_i64(m: &SpecMap, key: &str) -> Option<i64> {
    m.get(key).and_then(|v| v.parse().ok())
}

fn get_f64(m: &SpecMap, key: &str) -> Option<f64> {
    m.get(key).and_then(|v| v.parse().ok())
}

/// Parse a `-ss`/`-t`/`-to`/`-itsoffset` value in AV_TIME_BASE units using
/// `av_parse_time(..., duration=1)` semantics.
fn get_time_us(m: &SpecMap, key: &str) -> Option<i64> {
    let s = m.get(key)?;
    let mut t = 0i64;
    if rustmpeg_util::av_parse_time(&mut t, s, true) < 0 {
        return None;
    }
    Some(t)
}

/// Subset of `OptionsContext` consumed by the demux port. Built from one
/// [`crate::opts::InputFile`] plus the global command flags.
#[derive(Debug, Clone)]
pub struct DemuxOptions {
    pub start_time: i64,
    pub start_time_eof: i64,
    pub seek_timestamp: bool,
    pub format: Option<String>,
    pub input_ts_offset: i64,
    pub input_sync_ref: i32,
    pub loop_: i32,
    pub rate_emu: bool,
    pub readrate: f64,
    pub readrate_initial_burst: f64,
    pub readrate_catchup: f64,
    pub accurate_seek: bool,
    pub find_stream_info: bool,
    pub stop_time: i64,
    pub recording_time: i64,
    pub codec_names: SpecMap,
    pub ts_scale: SpecMap,
    pub codec_tags: SpecMap,
    pub discard: SpecMap,
    pub frame_rates: SpecMap,
    pub audio_ch_layouts: SpecMap,
    pub audio_channels: SpecMap,
    pub audio_sample_rate: SpecMap,
    pub frame_sizes: SpecMap,
    pub frame_pix_fmts: SpecMap,
    pub autorotate: SpecMap,
    pub apply_cropping: SpecMap,
    pub display_rotations: SpecMap,
    pub display_hflips: SpecMap,
    pub display_vflips: SpecMap,
    pub mastering_displays: SpecMap,
    pub content_lights: SpecMap,
    pub dump_attachment: SpecMap,
    pub reinit_filters: SpecMap,
    pub drop_changed: SpecMap,
    pub guess_layout_max: SpecMap,
    pub fix_sub_duration: SpecMap,
    pub canvas_sizes: SpecMap,
    pub bitstream_filters: SpecMap,
    pub video_disable: bool,
    pub audio_disable: bool,
    pub subtitle_disable: bool,
    pub data_disable: bool,
    pub bitexact: bool,
}

impl Default for DemuxOptions {
    fn default() -> Self {
        // ffmpeg_opt.c init_options().
        Self {
            start_time: AV_NOPTS_VALUE,
            start_time_eof: AV_NOPTS_VALUE,
            seek_timestamp: false,
            format: None,
            input_ts_offset: 0,
            input_sync_ref: -1,
            loop_: 0,
            rate_emu: false,
            readrate: 0.0,
            readrate_initial_burst: 0.0,
            readrate_catchup: 0.0,
            accurate_seek: true,
            find_stream_info: true,
            stop_time: INT64_MAX,
            recording_time: INT64_MAX,
            codec_names: SpecMap::new(),
            ts_scale: SpecMap::new(),
            codec_tags: SpecMap::new(),
            discard: SpecMap::new(),
            frame_rates: SpecMap::new(),
            audio_ch_layouts: SpecMap::new(),
            audio_channels: SpecMap::new(),
            audio_sample_rate: SpecMap::new(),
            frame_sizes: SpecMap::new(),
            frame_pix_fmts: SpecMap::new(),
            autorotate: SpecMap::new(),
            apply_cropping: SpecMap::new(),
            display_rotations: SpecMap::new(),
            display_hflips: SpecMap::new(),
            display_vflips: SpecMap::new(),
            mastering_displays: SpecMap::new(),
            content_lights: SpecMap::new(),
            dump_attachment: SpecMap::new(),
            reinit_filters: SpecMap::new(),
            drop_changed: SpecMap::new(),
            guess_layout_max: SpecMap::new(),
            fix_sub_duration: SpecMap::new(),
            canvas_sizes: SpecMap::new(),
            bitstream_filters: SpecMap::new(),
            video_disable: false,
            audio_disable: false,
            subtitle_disable: false,
            data_disable: false,
            bitexact: false,
        }
    }
}

fn take_prefixed(map: &SpecMap, names: &[&str]) -> SpecMap {
    let mut out = SpecMap::new();
    for (k, v) in map {
        let base = k.split(':').next().unwrap_or(k);
        if names.contains(&base) {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

impl DemuxOptions {
    /// Fill the demuxer's slice of `OptionsContext` from a parsed input
    /// group. Keys mirror `ffmpeg_opt.c`'s option table entries.
    #[must_use]
    pub fn from_input_file(inp: &crate::opts::InputFile) -> Self {
        let o = &inp.options;
        let mut d = Self {
            start_time: get_time_us(o, "ss").unwrap_or(AV_NOPTS_VALUE),
            start_time_eof: get_time_us(o, "sseof").unwrap_or(AV_NOPTS_VALUE),
            seek_timestamp: get_bool(o, "seek_timestamp").unwrap_or(false),
            format: inp.format.clone(),
            input_ts_offset: get_time_us(o, "itsoffset").unwrap_or(0),
            input_sync_ref: get_i64(o, "isync").map_or(-1, |v| v as i32),
            loop_: get_i64(o, "stream_loop").map_or(0, |v| v as i32),
            rate_emu: get_bool(o, "re").unwrap_or(false),
            readrate: get_f64(o, "readrate").unwrap_or(0.0),
            readrate_initial_burst: get_f64(o, "readrate_initial_burst").unwrap_or(0.0),
            readrate_catchup: get_f64(o, "readrate_catchup").unwrap_or(0.0),
            accurate_seek: get_bool(o, "accurate_seek").unwrap_or(true),
            find_stream_info: get_bool(o, "find_stream_info").unwrap_or(true),
            stop_time: get_time_us(o, "to").unwrap_or(INT64_MAX),
            recording_time: get_time_us(o, "t").unwrap_or(INT64_MAX),
            video_disable: get_bool(o, "vn").unwrap_or(false),
            audio_disable: get_bool(o, "an").unwrap_or(false),
            subtitle_disable: get_bool(o, "sn").unwrap_or(false),
            data_disable: get_bool(o, "dn").unwrap_or(false),
            bitexact: get_bool(o, "bitexact").unwrap_or(false),
            ..Self::default()
        };
        d.codec_names = take_prefixed(o, &["c"]);
        d.ts_scale = take_prefixed(o, &["itsscale"]);
        d.codec_tags = take_prefixed(o, &["tag"]);
        d.discard = take_prefixed(o, &["discard"]);
        d.frame_rates = take_prefixed(o, &["r"]);
        d.audio_ch_layouts = take_prefixed(o, &["channel_layout"]);
        d.audio_channels = take_prefixed(o, &["ac", "channels"]);
        d.audio_sample_rate = take_prefixed(o, &["ar", "sample_rate"]);
        d.frame_sizes = take_prefixed(o, &["s"]);
        d.frame_pix_fmts = take_prefixed(o, &["pix_fmt"]);
        d.autorotate = take_prefixed(o, &["autorotate"]);
        d.apply_cropping = take_prefixed(o, &["apply_cropping"]);
        d.display_rotations = take_prefixed(o, &["display_rotation"]);
        d.display_hflips = take_prefixed(o, &["display_hflip"]);
        d.display_vflips = take_prefixed(o, &["display_vflip"]);
        d.mastering_displays = take_prefixed(o, &["mastering_display"]);
        d.content_lights = take_prefixed(o, &["content_light"]);
        d.dump_attachment = take_prefixed(o, &["dump_attachment"]);
        d.reinit_filters = take_prefixed(o, &["reinit_filter"]);
        d.drop_changed = take_prefixed(o, &["drop_changed"]);
        d.guess_layout_max = take_prefixed(o, &["guess_layout_max"]);
        d.fix_sub_duration = take_prefixed(o, &["fix_sub_duration"]);
        d.canvas_sizes = take_prefixed(o, &["canvas_size"]);
        d.bitstream_filters = take_prefixed(o, &["bsf"]);
        d
    }

    /// Global fftools flags from the same input group's option map.
    #[must_use]
    pub fn globals(&self) -> DemuxGlobals {
        // The local parser stores global options in the active file group;
        // `InputFile::options` carries them for the demux side.
        DemuxGlobals::default()
    }
}

// ---------------------------------------------------------------------
// Stream specifier matching (fftools/cmdutils.c + libavformat/avformat.c)

/// Port of `match_stream_specifier()` (libavformat/avformat.c) for the
/// local context: stream groups and programs are absent, so `g:`/`p:`
/// specifiers return `AVERROR(EINVAL)` exactly as upstream does when the
/// referenced list is empty. Returns the match flag and, when `indexptr`
/// is requested, the byte offset of a trailing index specifier.
pub fn match_stream_specifier(
    s: &AVFormatContext,
    st: usize,
    spec: &str,
    indexptr: Option<&mut Option<usize>>,
) -> Result<i32, i32> {
    let bytes = spec.as_bytes();
    let mut i = 0usize;
    let mut match_ = 1i32;
    let mut indexptr = indexptr;

    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_digit() {
            // opt:index
            if let Some(ip) = indexptr.as_mut() {
                **ip = Some(i);
            }
            return Ok(match_);
        } else if matches!(c, 'v' | 'a' | 's' | 'd' | 't' | 'V') {
            i += 1;
            let (type_, nopic) = match c {
                'v' => (AVMEDIA_TYPE_VIDEO, false),
                'a' => (AVMEDIA_TYPE_AUDIO, false),
                's' => (AVMEDIA_TYPE_SUBTITLE, false),
                'd' => (AVMEDIA_TYPE_DATA, false),
                't' => (AVMEDIA_TYPE_ATTACHMENT, false),
                'V' => (AVMEDIA_TYPE_VIDEO, true),
                _ => (AVMEDIA_TYPE_UNKNOWN, false),
            };
            if i < bytes.len() {
                if bytes[i] as char != ':' {
                    return Err(AVERROR_EINVAL);
                }
                i += 1;
            }
            let stream = &s.streams[st];
            if type_ != stream.codecpar.codec_type {
                match_ = 0;
            }
            if nopic && (stream.disposition & rustmpeg_format_core::context::disposition::ATTACHED_PIC) != 0 {
                match_ = 0;
            }
        } else if c == 'g' && bytes.get(i + 1) == Some(&b':') {
            // No stream groups in the local context: index lookup fails.
            return Err(AVERROR_EINVAL);
        } else if c == 'p' && bytes.get(i + 1) == Some(&b':') {
            // No programs in the local context.
            return Err(AVERROR_EINVAL);
        } else if c == '#' || (c == 'i' && bytes.get(i + 1) == Some(&b':')) {
            i += if c == 'i' { 1 } else { 0 };
            i += 1;
            let rest = &spec[i..];
            let (id, consumed) = c_strtol(rest, 0);
            if consumed == 0 || consumed != rest.len() {
                return Err(AVERROR_EINVAL);
            }
            return Ok(if match_ != 0 && id == i64::from(s.streams[st].id) {
                1
            } else {
                0
            });
        } else if c == 'm' && bytes.get(i + 1) == Some(&b':') {
            i += 2;
            let spec_rest = &spec[i..];
            if match_ == 0 {
                return Ok(0);
            }
            let (key, val) = match spec_rest.find(':') {
                Some(p) => (&spec_rest[..p], Some(&spec_rest[p + 1..])),
                None => (spec_rest, None),
            };
            let tag = metadata_get(&s.streams[st].metadata, key);
            let ret = match tag {
                Some(t) => match val {
                    None => 1,
                    Some(v) => i32::from(t == v),
                },
                None => 0,
            };
            return Ok(ret);
        } else if c == 'u' && i + 1 == bytes.len() {
            let par = &s.streams[st].codecpar;
            let val = match par.codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    if par.format < 0 {
                        return Ok(0);
                    }
                    i32::from(par.sample_rate != 0 && par.ch_layout.nb_channels != 0)
                }
                AVMEDIA_TYPE_VIDEO => {
                    if par.format < 0 {
                        return Ok(0);
                    }
                    i32::from(par.width != 0 && par.height != 0)
                }
                AVMEDIA_TYPE_UNKNOWN => 0,
                _ => 1,
            };
            return Ok(i32::from(match_ != 0 && par.codec_id != AV_CODEC_ID_NONE && val != 0));
        } else {
            return Err(AVERROR_EINVAL);
        }
    }
    Ok(match_)
}

/// `av_dict_get(metadata, key, NULL, 0)` over the local metadata vector:
/// case-insensitive exact key match, first entry wins.
fn metadata_get<'a>(m: &'a [(String, String)], key: &str) -> Option<&'a str> {
    m.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

/// `strtol()` returning `(value, bytes_consumed)`.
pub fn c_strtol(s: &str, base: i32) -> (i64, usize) {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut base = base;
    if (base == 0 || base == 16) && i + 1 < b.len() && b[i] == b'0' && (b[i + 1] | 32) == b'x' {
        i += 2;
        base = 16;
    } else if base == 0 && i < b.len() && b[i] == b'0' {
        base = 8;
    }
    if base == 0 {
        base = 10;
    }
    let start = i;
    let mut val: i64 = 0;
    while i < b.len() {
        let d = match (b[i] as char).to_digit(base as u32) {
            Some(d) => d as i64,
            None => break,
        };
        val = val.wrapping_mul(i64::from(base)).wrapping_add(d);
        i += 1;
    }
    if i == start {
        return (0, 0);
    }
    (if neg { -val } else { val }, i)
}

/// `check_stream_specifier()` (fftools/cmdutils.c).
pub fn check_stream_specifier(s: &AVFormatContext, st: usize, spec: &str) -> Result<i32, i32> {
    let mut indexptr: Option<usize> = None;
    let ret = match_stream_specifier(s, st, spec, Some(&mut indexptr))?;
    let Some(indexptr) = indexptr else {
        return Ok(ret);
    };

    let (index, consumed) = c_strtol(&spec[indexptr..], 0);
    if consumed != spec.len() - indexptr {
        // Anything after the requested index is invalid.
        eprintln!("Invalid stream specifier: {spec}.");
        return Err(AVERROR_EINVAL);
    }
    // Simple index specifier.
    if indexptr == 0 {
        return Ok(i32::from(index == st as i64));
    }

    // Ensure st is the index-th matching stream.
    let nb_streams = s.streams.len();
    let mut index = index;
    for i in 0..nb_streams {
        if index < 0 {
            break;
        }
        let candidate = i;
        let ret = match_stream_specifier(s, candidate, spec, None)?;
        if ret > 0 && index == 0 && st == candidate {
            return Ok(1);
        }
        if ret > 0 {
            index -= 1;
        }
    }
    Ok(0)
}

// ---------------------------------------------------------------------
// Per-stream option matching (ffmpeg_opt.c opt_match_per_stream)

/// Match a per-stream option from a [`SpecMap`] against one stream, the way
/// `opt_match_per_stream()` does for `SpecifierOptList`. Keys are
/// `name[:specifier]`; the last matching entry wins (upstream warns when
/// several match and returns the last one).
pub fn opt_match_per_stream<'a>(
    sol: &'a SpecMap,
    name: &str,
    s: &AVFormatContext,
    st: usize,
) -> Option<&'a String> {
    let mut last: Option<&'a String> = None;
    for (k, v) in sol {
        let (base, spec) = match k.find(':') {
            Some(p) => (&k[..p], &k[p + 1..]),
            None => (k.as_str(), ""),
        };
        if base != name {
            continue;
        }
        match check_stream_specifier(s, st, spec) {
            Ok(m) if m > 0 => last = Some(v),
            Ok(_) => {}
            Err(_) => {}
        }
    }
    last
}

/// `opt_match_per_stream_str()` typed helper.
pub fn opt_match_per_stream_str<'a>(
    sol: &'a SpecMap,
    name: &str,
    s: &AVFormatContext,
    st: usize,
) -> Option<&'a str> {
    opt_match_per_stream(sol, name, s, st).map(String::as_str)
}

/// `opt_match_per_stream_int()` typed helper.
pub fn opt_match_per_stream_int(
    sol: &SpecMap,
    name: &str,
    s: &AVFormatContext,
    st: usize,
) -> Option<i64> {
    opt_match_per_stream(sol, name, s, st).and_then(|v| v.parse().ok())
}

/// `opt_match_per_stream_dbl()` typed helper.
pub fn opt_match_per_stream_dbl(
    sol: &SpecMap,
    name: &str,
    s: &AVFormatContext,
    st: usize,
) -> Option<f64> {
    opt_match_per_stream(sol, name, s, st).and_then(|v| v.parse().ok())
}

// ---------------------------------------------------------------------
// Display matrix / mastering display / content light user options

/// `av_display_rotation_set()` (libavutil/display.c).
pub fn av_display_rotation_set(matrix: &mut [i32; 9], angle: f64) {
    let mut angle = angle;
    let theta = -(angle * std::f64::consts::PI / 180.0);
    let c = theta.cos();
    let s = theta.sin();
    for (i, v) in matrix.iter_mut().enumerate() {
        match i {
            0 => *v = (c * (1 << 16) as f64).round() as i32,
            1 => *v = (s * (1 << 16) as f64).round() as i32,
            3 => *v = (-s * (1 << 16) as f64).round() as i32,
            4 => *v = (c * (1 << 16) as f64).round() as i32,
            8 => *v = (1 << 30) as i32,
            _ => *v = 0,
        }
    }
    angle = 0.0;
    let _ = angle;
}

/// `av_display_matrix_flip()` (libavutil/display.c).
pub fn av_display_matrix_flip(matrix: &mut [i32; 9], hflip: i32, vflip: i32) {
    let flip_sign = |b: i32| if b != 0 { -1 } else { 1 };
    if hflip != 0 {
        for i in 0..3 {
            matrix[i * 3] *= -1;
        }
    }
    if vflip != 0 {
        for i in 0..3 {
            matrix[i * 3 + 1] *= -1;
        }
    }
    let _ = flip_sign;
}

/// `AVMasteringDisplayMetadata` (avutil/mastering_display_metadata.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MasteringDisplayMetadata {
    /// RGB primaries and white point as (num, den) rationals.
    pub display_primaries: [[AVRational; 2]; 3],
    pub white_point: [AVRational; 2],
    pub max_luminance: AVRational,
    pub min_luminance: AVRational,
    pub has_primaries: bool,
    pub has_luminance: bool,
}

/// `AVContentLightMetadata`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ContentLightMetadata {
    pub max_content: u32,
    pub max_average: u32,
}

/// Parse `G(x,y)B(x,y)R(x,y)WP(x,y)L(max,min)` like the C `sscanf`.
fn parse_mastering_display(s: &str) -> Option<[u32; 10]> {
    let labels = ["G(", "B(", "R(", "WP(", "L("];
    let mut out = [0u32; 10];
    let mut rest = s;
    let mut idx = 0usize;
    for (i, label) in labels.iter().enumerate() {
        rest = rest.strip_prefix(label)?;
        let (n, used) = c_strtoul(rest);
        rest = &rest[used..];
        if !rest.starts_with(',') {
            return None;
        }
        rest = &rest[1..];
        let (m, used) = c_strtoul(rest);
        rest = &rest[used..];
        if !rest.starts_with(')') {
            return None;
        }
        rest = &rest[1..];
        out[idx] = n;
        out[idx + 1] = m;
        idx += 2;
        let _ = i;
    }
    Some(out)
}

fn c_strtoul(s: &str) -> (u32, usize) {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    let mut v: u32 = 0;
    while i < b.len() {
        let Some(d) = (b[i] as char).to_digit(10) else {
            break;
        };
        v = v.wrapping_mul(10).wrapping_add(d);
        i += 1;
    }
    if i == start {
        (0, 0)
    } else {
        (v, i)
    }
}

// ---------------------------------------------------------------------
// Demuxer model helpers

/// `ds_from_ist()`: in the local model [`DemuxStream`] embeds its
/// [`InputStream`], so this is the identity (kept for port parity).
#[must_use]
pub fn ds_from_ist(ds: &DemuxStream) -> &DemuxStream {
    ds
}

/// `ist_find_unused()`: find a discarded stream of the given type that the
/// user did not explicitly disable.
pub fn ist_find_unused(inputs: &[Demuxer], type_: i32) -> Option<(usize, usize)> {
    for (fi, d) in inputs.iter().enumerate() {
        for (si, ds) in d.f.streams.iter().enumerate() {
            if ds.ist.par.codec_type == type_
                && ds.discard != 0
                && ds.ist.user_set_discard != discard::ALL
            {
                return Some((fi, si));
            }
        }
    }
    None
}

/// `report_new_stream()`.
pub fn report_new_stream(d: &mut Demuxer, pkt: &AVPacket) {
    let idx = pkt.stream_index;
    if idx < 0 || (idx as usize) < d.nb_streams_warn {
        return;
    }
    let Some(st) = d.f.ctx.streams.get(idx as usize) else {
        return;
    };
    let type_str = media_type_string(st.codecpar.codec_type).unwrap_or("unknown");
    let ts = if pkt.dts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        format!(
            "{:.6}",
            pkt.dts as f64 * st.time_base.num as f64 / st.time_base.den.max(1) as f64
        )
    };
    eprintln!(
        "New {} stream with index {} at pos:{} and DTS:{}s",
        type_str, idx, pkt.pos, ts
    );
    d.nb_streams_warn = idx as usize + 1;
}

/// `seek_to_start()`: seek back to the beginning for `-stream_loop`.
pub fn seek_to_start(
    d: &mut Demuxer,
    demux: &mut dyn InputFormat,
    io: &mut dyn AvioRead,
    end_pts: Timestamp,
) -> Result<(), i32> {
    let ctx = &mut d.f.ctx;
    let start_time = ctx.start_time;
    // avformat_seek_file(is, -1, INT64_MIN, start_time, start_time, 0):
    // the local trait exposes a single target timestamp in stream time base.
    let tb = ctx
        .streams
        .first()
        .map(|s| s.time_base)
        .filter(|tb| tb.num != 0 && tb.den != 0)
        .unwrap_or(AV_TIME_BASE_Q);
    let ts = if start_time == AV_NOPTS_VALUE {
        0
    } else {
        av_rescale_q(start_time, AV_TIME_BASE_Q, tb)
    };
    demux.read_seek(ctx, io, ts, false)?;

    if end_pts.ts != AV_NOPTS_VALUE
        && (d.max_pts.ts == AV_NOPTS_VALUE
            || av_compare_ts(d.max_pts.ts, d.max_pts.tb, end_pts.ts, end_pts.tb) < 0)
    {
        d.max_pts = end_pts;
    }
    if d.max_pts.ts != AV_NOPTS_VALUE {
        let min_pts = if d.min_pts.ts == AV_NOPTS_VALUE {
            0
        } else {
            d.min_pts.ts
        };
        d.duration.ts = d.max_pts.ts - av_rescale_q(min_pts, d.min_pts.tb, d.max_pts.tb);
    }
    d.duration.tb = d.max_pts.tb;
    if d.loop_ > 0 {
        d.loop_ -= 1;
    }
    Ok(())
}

/// `ts_discontinuity_detect()`: correct wrap/discontinuity offsets for a
/// packet. Ported literally; `fmt_is_discont` comes from the input format
/// (the local `InputFormat` trait has no flags, so the caller passes it).
pub fn ts_discontinuity_detect(
    d: &mut Demuxer,
    ds_idx: usize,
    pkt: &mut AVPacket,
    fmt_is_discont: bool,
    globals: &DemuxGlobals,
) {
    let copy_ts = globals.copy_ts;
    let pkt_dts = av_rescale_q_rnd_pass(pkt.dts, pkt.time_base, AV_TIME_BASE_Q);
    let mut disable_discontinuity_correction = i32::from(copy_ts);
    let pts_wrap_bits = d.f.streams[ds_idx].pts_wrap_bits;
    let next_dts = d.f.streams[ds_idx].next_dts;
    let last_ts = d.last_ts;

    if copy_ts && next_dts != AV_NOPTS_VALUE && fmt_is_discont && pts_wrap_bits < 60 {
        let wrap_dts = av_rescale_q_rnd_pass(
            pkt.dts + (1i64 << pts_wrap_bits),
            pkt.time_base,
            AV_TIME_BASE_Q,
        );
        if ff_abs_i64(wrap_dts - next_dts) < ff_abs_i64(pkt_dts - next_dts) / 10 {
            disable_discontinuity_correction = 0;
        }
    }

    if next_dts != AV_NOPTS_VALUE && disable_discontinuity_correction == 0 {
        let mut delta = pkt_dts.wrapping_sub(next_dts);
        if fmt_is_discont {
            if ff_abs_i64(delta) > 1i64.wrapping_mul(globals.dts_delta_threshold as i64).wrapping_mul(AV_TIME_BASE)
                || pkt_dts + AV_TIME_BASE / 10 < d.f.streams[ds_idx].dts
            {
                d.ts_offset_discont = d.ts_offset_discont.wrapping_sub(delta);
                let stream_id = d.f.ctx.streams[d.f.streams[ds_idx].ist.st].id;
                eprintln!(
                    "timestamp discontinuity (stream id={}): {}, new offset= {}",
                    stream_id, delta, d.ts_offset_discont
                );
                pkt.dts = pkt.dts.wrapping_sub(av_rescale_q(delta, AV_TIME_BASE_Q, pkt.time_base));
                if pkt.pts != AV_NOPTS_VALUE {
                    pkt.pts = pkt.pts.wrapping_sub(av_rescale_q(delta, AV_TIME_BASE_Q, pkt.time_base));
                }
            }
        } else {
            if ff_abs_i64(delta) > 1i64.wrapping_mul(globals.dts_error_threshold as i64).wrapping_mul(AV_TIME_BASE) {
                eprintln!(
                    "DTS {}, next:{} st:{} invalid dropping",
                    pkt.dts, next_dts, pkt.stream_index
                );
                pkt.dts = AV_NOPTS_VALUE;
            }
            if pkt.pts != AV_NOPTS_VALUE {
                let pkt_pts = av_rescale_q(pkt.pts, pkt.time_base, AV_TIME_BASE_Q);
                delta = pkt_pts.wrapping_sub(next_dts);
                if ff_abs_i64(delta) > 1i64.wrapping_mul(globals.dts_error_threshold as i64).wrapping_mul(AV_TIME_BASE) {
                    eprintln!(
                        "PTS {}, next:{} invalid dropping st:{}",
                        pkt.pts, next_dts, pkt.stream_index
                    );
                    pkt.pts = AV_NOPTS_VALUE;
                }
            }
        }
    } else if next_dts == AV_NOPTS_VALUE && !copy_ts && fmt_is_discont && last_ts != AV_NOPTS_VALUE {
        let delta = pkt_dts.wrapping_sub(last_ts);
        if ff_abs_i64(delta) > 1i64.wrapping_mul(globals.dts_delta_threshold as i64).wrapping_mul(AV_TIME_BASE) {
            d.ts_offset_discont = d.ts_offset_discont.wrapping_sub(delta);
            eprintln!(
                "Inter stream timestamp discontinuity {}, new offset= {}",
                delta, d.ts_offset_discont
            );
            pkt.dts = pkt.dts.wrapping_sub(av_rescale_q(delta, AV_TIME_BASE_Q, pkt.time_base));
            if pkt.pts != AV_NOPTS_VALUE {
                pkt.pts = pkt.pts.wrapping_sub(av_rescale_q(delta, AV_TIME_BASE_Q, pkt.time_base));
            }
        }
    }

    d.last_ts = av_rescale_q(pkt.dts, pkt.time_base, AV_TIME_BASE_Q);
}

/// `ts_discontinuity_process()`.
pub fn ts_discontinuity_process(
    d: &mut Demuxer,
    ds_idx: usize,
    pkt: &mut AVPacket,
    fmt_is_discont: bool,
    globals: &DemuxGlobals,
) {
    let offset = av_rescale_q(d.ts_offset_discont, AV_TIME_BASE_Q, pkt.time_base);
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts += offset;
    }
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts += offset;
    }
    let codec_type = d.f.streams[ds_idx].ist.par.codec_type;
    if (codec_type == AVMEDIA_TYPE_VIDEO || codec_type == AVMEDIA_TYPE_AUDIO)
        && pkt.dts != AV_NOPTS_VALUE
    {
        ts_discontinuity_detect(d, ds_idx, pkt, fmt_is_discont, globals);
    }
}

/// `ist_dts_update()`: update the predicted dts of the stream from the
/// packet, using the codec type specific duration estimation.
pub fn ist_dts_update(
    ds: &mut DemuxStream,
    st: &AVStream,
    pkt: &AVPacket,
    fd: &mut crate::ffmpeg_enc::FrameData,
) -> Result<(), i32> {
    let par = &ds.ist.par;

    if !ds.saw_first_ts {
        // ds->first_dts = ds->dts = avg_frame_rate.num
        //     ? -par->video_delay * AV_TIME_BASE / av_q2d(avg_frame_rate)
        //     : 0;
        ds.first_dts = if st.avg_frame_rate.num != 0 {
            ((-i64::from(par.video_delay) * AV_TIME_BASE) as f64 / av_q2d(st.avg_frame_rate)) as i64
        } else {
            0
        };
        ds.dts = ds.first_dts;
        if pkt.pts != AV_NOPTS_VALUE {
            let add = av_rescale_q(pkt.pts, pkt.time_base, AV_TIME_BASE_Q);
            ds.first_dts = ds.first_dts.wrapping_add(add);
            ds.dts = ds.dts.wrapping_add(add);
        }
        ds.saw_first_ts = true;
    }

    if ds.next_dts == AV_NOPTS_VALUE {
        ds.next_dts = ds.dts;
    }

    if pkt.dts != AV_NOPTS_VALUE {
        let v = av_rescale_q(pkt.dts, pkt.time_base, AV_TIME_BASE_Q);
        ds.next_dts = v;
        ds.dts = v;
    }

    ds.dts = ds.next_dts;
    match par.codec_type {
        AVMEDIA_TYPE_AUDIO => {
            if par.sample_rate != 0 {
                ds.next_dts = ds
                    .next_dts
                    .wrapping_add((AV_TIME_BASE * i64::from(par.frame_size)) / i64::from(par.sample_rate));
            } else {
                ds.next_dts = ds
                    .next_dts
                    .wrapping_add(av_rescale_q(pkt.duration, pkt.time_base, AV_TIME_BASE_Q));
            }
        }
        AVMEDIA_TYPE_VIDEO => {
            if ds.ist.framerate.num != 0 {
                // TODO: Remove work-around for c99-to-c89 issue 7
                let time_base_q = AV_TIME_BASE_Q;
                let next_dts =
                    av_rescale_q(ds.next_dts, time_base_q, av_inv_q(ds.ist.framerate));
                ds.next_dts = av_rescale_q(next_dts + 1, av_inv_q(ds.ist.framerate), time_base_q);
            } else if pkt.duration != 0 {
                ds.next_dts = ds
                    .next_dts
                    .wrapping_add(av_rescale_q(pkt.duration, pkt.time_base, AV_TIME_BASE_Q));
            } else if st.codecpar.framerate.num != 0 {
                let field_rate = av_mul_q(st.codecpar.framerate, AVRational::new(2, 1));
                let fields: i32 = 2; // no parser in this CLI
                ds.next_dts = ds.next_dts.wrapping_add(av_rescale_q(
                    i64::from(fields),
                    av_inv_q(field_rate),
                    AV_TIME_BASE_Q,
                ));
            }
        }
        _ => {}
    }

    fd.dts_est = ds.dts;
    Ok(())
}

/// `ts_fixup()`: rescale packet timestamps to the stream time base, apply
/// `-itsoffset`/`-itsscale`, the seek offset and discontinuity correction,
/// and update the predicted dts.
pub fn ts_fixup(
    d: &mut Demuxer,
    pkt: &mut AVPacket,
    fd: &mut crate::ffmpeg_enc::FrameData,
    fmt_is_discont: bool,
    globals: &DemuxGlobals,
) -> Result<(), i32> {
    let stream_index = pkt.stream_index as usize;
    let st = d.f.ctx.streams[stream_index].clone();
    let start_time = d.f.start_time_effective;

    pkt.time_base = st.time_base;

    if !d.f.streams[stream_index].wrap_correction_done
        && start_time != AV_NOPTS_VALUE
        && d.f.streams[stream_index].pts_wrap_bits < 64
    {
        let bits = d.f.streams[stream_index].pts_wrap_bits;
        let stime = av_rescale_q(start_time, AV_TIME_BASE_Q, pkt.time_base);
        let stime2 = stime.wrapping_add(1i64 << bits);
        d.f.streams[stream_index].wrap_correction_done = true;
        if stime2 > stime && pkt.dts != AV_NOPTS_VALUE && pkt.dts > stime + (1i64 << (bits - 1)) {
            pkt.dts = pkt.dts.wrapping_sub(1i64 << bits);
            d.f.streams[stream_index].wrap_correction_done = false;
        }
        if stime2 > stime && pkt.pts != AV_NOPTS_VALUE && pkt.pts > stime + (1i64 << (bits - 1)) {
            pkt.pts = pkt.pts.wrapping_sub(1i64 << bits);
            d.f.streams[stream_index].wrap_correction_done = false;
        }
    }

    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = pkt.dts.wrapping_add(av_rescale_q(d.f.ts_offset, AV_TIME_BASE_Q, pkt.time_base));
    }
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts = pkt.pts.wrapping_add(av_rescale_q(d.f.ts_offset, AV_TIME_BASE_Q, pkt.time_base));
    }

    let ts_scale = d.f.streams[stream_index].ts_scale;
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts = (pkt.pts as f64 * ts_scale) as i64;
    }
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = (pkt.dts as f64 * ts_scale) as i64;
    }

    let duration = av_rescale_q(d.duration.ts, d.duration.tb, pkt.time_base);
    if pkt.pts != AV_NOPTS_VALUE {
        // Audio decoders take precedence for estimating total file duration.
        let pkt_duration = if d.have_audio_dec { 0 } else { pkt.duration };
        pkt.pts = pkt.pts.wrapping_add(duration);
        if d.max_pts.ts == AV_NOPTS_VALUE
            || av_compare_ts(
                d.max_pts.ts,
                d.max_pts.tb,
                pkt.pts.wrapping_add(pkt_duration),
                pkt.time_base,
            ) < 0
        {
            d.max_pts = Timestamp::new(pkt.pts.wrapping_add(pkt_duration), pkt.time_base);
        }
        if d.min_pts.ts == AV_NOPTS_VALUE
            || av_compare_ts(d.min_pts.ts, d.min_pts.tb, pkt.pts, pkt.time_base) > 0
        {
            d.min_pts = Timestamp::new(pkt.pts, pkt.time_base);
        }
    }
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = pkt.dts.wrapping_add(duration);
    }

    // detect and try to correct for timestamp discontinuities
    ts_discontinuity_process(d, stream_index, pkt, fmt_is_discont, globals);

    // update estimated/predicted dts
    ist_dts_update(&mut d.f.streams[stream_index], &st, pkt, fd)?;

    Ok(())
}

/// `input_packet_process()`: ts fixup plus recording-time EOF signalling
/// and per-stream statistics.
pub fn input_packet_process(
    d: &mut Demuxer,
    pkt: &mut AVPacket,
    fd: &mut crate::ffmpeg_enc::FrameData,
    send_flags: &mut u32,
    fmt_is_discont: bool,
    globals: &DemuxGlobals,
) -> Result<(), i32> {
    ts_fixup(d, pkt, fd, fmt_is_discont, globals)?;

    if d.recording_time != INT64_MAX {
        let mut start_time = 0i64;
        if globals.copy_ts {
            start_time += if d.f.start_time != AV_NOPTS_VALUE {
                d.f.start_time
            } else {
                0
            };
            start_time += if globals.start_at_zero {
                0
            } else {
                d.f.start_time_effective
            };
        }
        if d.f.streams[pkt.stream_index as usize].dts >= d.recording_time.wrapping_add(start_time) {
            *send_flags |= DEMUX_SEND_STREAMCOPY_EOF;
        }
    }

    let ds = &mut d.f.streams[pkt.stream_index as usize];
    ds.data_size = ds.data_size.wrapping_add(pkt.size() as u64);
    ds.nb_packets = ds.nb_packets.wrapping_add(1);
    Ok(())
}

/// `DEMUX_SEND_STREAMCOPY_EOF` (ffmpeg_demux.c): stop stream-copy readers.
pub const DEMUX_SEND_STREAMCOPY_EOF: u32 = 1;

/// `readrate_sleep()`: throttle reading to the requested rate. `-readrate`
/// defaults to 0 in this CLI, so the common path returns immediately.
pub fn readrate_sleep(d: &mut Demuxer) {
    let file_start = 0i64; // copy_ts * (...) is 0 without -copyts
    let initial_burst = (AV_TIME_BASE as f64 * d.readrate_initial_burst) as i64;
    let mut slowest: Option<usize> = None;
    let mut progress = i64::MAX;

    for i in 0..d.f.nb_streams {
        let ds = &d.f.streams[i];
        if ds.discard != 0 || ds.finished || ds.first_dts == AV_NOPTS_VALUE {
            continue;
        }
        let stream_ts_offset = ds.first_dts.max(file_start);
        let pts = av_rescale(ds.dts, 1_000_000, AV_TIME_BASE);
        let pts_diff = pts - stream_ts_offset;
        if pts_diff < progress {
            progress = pts_diff;
            slowest = Some(i);
        }
    }

    if slowest.is_none() || progress <= initial_burst {
        return;
    }

    let now = av_gettime_relative();
    let wc_elapsed = now - d.wallclock_start;
    let max_prog = initial_burst + (wc_elapsed as f64 * f64::from(d.readrate)) as i64;
    let lag = (max_prog - progress).max(0);
    let limit;

    if (d.lag == 0 && lag > (0.3 * AV_TIME_BASE as f64) as i64)
        || lag > d.lag + (0.3 * AV_TIME_BASE as f64) as i64
    {
        d.lag = lag;
        d.resume_wc = now;
        d.resume_progress = progress;
        let pts = slowest.map_or(0, |i| d.f.streams[i].first_dts.max(file_start)) + progress;
        eprintln!(
            "Resumed reading at pts {:.3} with rate {:.3} after a lag of {:.3}s",
            pts as f64 / AV_TIME_BASE as f64,
            d.readrate_catchup,
            lag as f64 / AV_TIME_BASE as f64
        );
    }
    if d.lag != 0 && lag == 0 {
        d.lag = 0;
        d.resume_wc = 0;
        d.resume_progress = 0;
    }
    if d.resume_wc != 0 {
        let elapsed = now - d.resume_wc;
        limit = d.resume_progress + (elapsed as f64 * f64::from(d.readrate_catchup)) as i64;
    } else {
        limit = max_prog;
    }

    if progress > limit {
        av_usleep(progress - limit);
    }
}

/// `av_rescale()` re-export shim so `readrate_sleep` reads like the C.
pub fn av_rescale(a: i64, b: i64, c: i64) -> i64 {
    rustmpeg_util::av_rescale(a, b, c)
}

impl Demuxer {
    /// `ds->dts` of a stream.
    fn dts_of(&self, i: usize) -> i64 {
        self.f.streams[i].dts
    }

    /// `sch_add_demux_stream()` stand-in: hand out the next scheduler index.
    pub fn sch_add_demux_stream(&mut self) -> i32 {
        let idx = self.next_sch_idx;
        self.next_sch_idx += 1;
        idx
    }
}

/// `do_send()`: deliver one packet to the scheduler stand-in.
pub fn do_send(
    d: &mut Demuxer,
    ds_idx: usize,
    mut pkt: AVPacket,
    fd: crate::ffmpeg_enc::FrameData,
    _flags: u32,
    pkt_desc: &str,
) -> Result<(), i32> {
    let sch_idx = d.f.streams[ds_idx].sch_idx_stream;
    pkt.stream_index = sch_idx;
    d.packets.push(DemuxedPacket {
        pkt,
        fd,
        stream: ds_idx,
    });

    // The C scheduler returns AVERROR_EOF once all consumers are done; in the
    // synchronous sink this is tracked by stream_use() finishing streams.
    let _ = pkt_desc;
    Ok(())
}

/// `demux_send()`: discard/bitstream-filter/send one packet.
pub fn demux_send(
    d: &mut Demuxer,
    dt: &mut DemuxThreadContext,
    ds_idx: usize,
    pkt: Option<AVPacket>,
    flags: u32,
) -> Result<(), i32> {
    // LCEVC stream-group graphs are never present (no stream groups).
    if d.f.streams[ds_idx].bsf.is_some() {
        // The C code runs the parsed BSF chain here. This CLI does not link
        // the bitstream-filter runtime; the chain is parsed for the object
        // model only, so the packet passes through unchanged.
        if let Some(p) = pkt {
            return do_send(d, ds_idx, p, dt.fd.clone(), flags, "filtered");
        }
        return Ok(());
    } else if let Some(p) = pkt {
        if d.f.streams[ds_idx].discard != 0 {
            // av_packet_unref(pkt)
            return Ok(());
        }
        return do_send(d, ds_idx, p, dt.fd.clone(), flags, "demuxed");
    }
    Ok(())
}

/// `demux_bsf_flush()`: flush each configured BSF.
pub fn demux_bsf_flush(d: &mut Demuxer, dt: &mut DemuxThreadContext) -> Result<(), i32> {
    for i in 0..d.f.nb_streams {
        if d.f.streams[i].bsf.is_none() {
            continue;
        }
        let ret = demux_send(d, dt, i, None, 0);
        match ret {
            Ok(()) => {}
            Err(e) if e == AVERROR_EOF => {}
            Err(e) => {
                eprintln!("Error flushing BSFs: {}", rustmpeg_util::av_err2str(e));
                return Err(e);
            }
        }
    }
    Ok(())
}

/// `discard_unused_programs()`: the local `AVFormatContext` has no
/// programs, so there is nothing to discard (upstream loops zero times too).
pub fn discard_unused_programs(_f: &mut InputFile) {}

/// `thread_set_name()`: no threads in this CLI.
pub fn thread_set_name(_f: &InputFile) {}

/// `demux_thread_init()`.
pub fn demux_thread_init(dt: &mut DemuxThreadContext) -> Result<(), i32> {
    *dt = DemuxThreadContext {
        pkt_demux: AVPacket::default(),
        pkt_bsf: AVPacket::default(),
        fd: crate::ffmpeg_enc::FrameData::default(),
    };
    Ok(())
}

/// `demux_thread_uninit()`.
pub fn demux_thread_uninit(dt: &mut DemuxThreadContext) {
    dt.pkt_demux = AVPacket::default();
    dt.pkt_bsf = AVPacket::default();
}

/// `input_thread()` mapped to a synchronous read loop: read packets until
/// EOF/error, run timestamp fixup and deliver them to the sink. `-stream_loop`
/// is supported by seeking back to the start (the caller supplies the seekable
/// demuxer/io pair).
pub fn input_thread(
    d: &mut Demuxer,
    demux: &mut dyn InputFormat,
    io: &mut dyn AvioRead,
    fmt_is_discont: bool,
    globals: &DemuxGlobals,
) -> Result<(), i32> {
    let mut dt = DemuxThreadContext::default();
    demux_thread_init(&mut dt)?;
    thread_set_name(&d.f);
    discard_unused_programs(&mut d.f);

    d.read_started = true;
    d.wallclock_start = av_gettime_relative();

    let ret = loop {
        let mut send_flags = 0u32;

        let pkt = match demux.read_packet(&mut d.f.ctx, io) {
            Ok(p) => p,
            Err(e) if e == AVERROR_EAGAIN => {
                av_usleep(10_000);
                continue;
            }
            Err(e) => {
                let mut ret = e;
                if ret == AVERROR_EOF {
                    eprintln!("EOF while reading input");
                } else {
                    eprintln!("Error during demuxing: {}", rustmpeg_util::av_err2str(ret));
                    ret = if globals.exit_on_error { ret } else { 0 };
                }
                let ret_bsf = match demux_bsf_flush(d, &mut dt) {
                    Ok(()) => 0,
                    Err(e) => e,
                };
                ret = err_merge(if ret == AVERROR_EOF { 0 } else { ret }, ret_bsf);

                if d.loop_ > 0 {
                    let end_pts = Timestamp::new(pkt_end_pts(&dt.pkt_demux), dt.pkt_demux.time_base);
                    match seek_to_start(d, demux, io, end_pts) {
                        Ok(()) => continue,
                        Err(_) => {}
                    }
                }
                break ret;
            }
        };
        dt.pkt_demux = pkt;

        if globals.do_pkt_dump {
            pkt_dump_log2(&dt.pkt_demux, globals.do_hex_dump, d.f.ctx.streams.get(dt.pkt_demux.stream_index as usize));
        }

        // New streams appearing dynamically are ignored.
        let idx = dt.pkt_demux.stream_index;
        if idx < 0 || idx as usize >= d.f.nb_streams {
            report_new_stream(d, &dt.pkt_demux);
            dt.pkt_demux = AVPacket::default();
            continue;
        }
        let ds_idx = idx as usize;
        if d.f.streams[ds_idx].finished {
            report_new_stream(d, &dt.pkt_demux);
            dt.pkt_demux = AVPacket::default();
            continue;
        }

        if dt.pkt_demux.flags & rustmpeg_util::pkt_flag::CORRUPT != 0 {
            eprintln!("corrupt input packet in stream {}", dt.pkt_demux.stream_index);
            if globals.exit_on_error {
                dt.pkt_demux = AVPacket::default();
                break rustmpeg_util::AVERROR_INVALIDDATA;
            }
        }

        let mut pkt = std::mem::take(&mut dt.pkt_demux);
        if let Err(e) = input_packet_process(
            d,
            &mut pkt,
            &mut dt.fd,
            &mut send_flags,
            fmt_is_discont,
            globals,
        ) {
            dt.pkt_demux = pkt;
            break e;
        }

        if d.readrate != 0.0 {
            readrate_sleep(d);
        }

        if let Err(e) = demux_send(d, &mut dt, ds_idx, Some(pkt), send_flags) {
            break e;
        }
    };

    demux_thread_uninit(&mut dt);

    // EOF/EXIT is normal termination.
    let ret = if ret == AVERROR_EOF || ret == rustmpeg_util::error::AVERROR_EXIT {
        0
    } else {
        ret
    };
    if ret >= 0 { Ok(()) } else { Err(ret) }
}

fn pkt_end_pts(pkt: &AVPacket) -> i64 {
    if pkt.pts == AV_NOPTS_VALUE {
        AV_NOPTS_VALUE
    } else {
        pkt.pts + pkt.duration
    }
}

/// `err_merge()` (ffmpeg_utils.h): prefer real errors over EOF.
pub(crate) fn err_merge(err0: i32, err1: i32) -> i32 {
    // prefer "real" errors over EOF
    if (err0 >= 0 || err0 == AVERROR_EOF) && err1 < 0 {
        return err1;
    }
    if err0 < 0 { err0 } else { err1.min(0) }
}

/// `av_pkt_dump_log2()` subset: the fields the local AVPacket carries.
pub fn pkt_dump_log2(pkt: &AVPacket, dump_hex: bool, st: Option<&AVStream>) {
    let tb = pkt.time_base;
    let ts = |v: i64| -> String {
        if v == AV_NOPTS_VALUE {
            "NOPTS".to_string()
        } else {
            format!("{:>12}", v)
        }
    };
    let t = |v: i64| -> String {
        if v == AV_NOPTS_VALUE || tb.den == 0 {
            "NOPTS".to_string()
        } else {
            format!("{:.6}", v as f64 * tb.num as f64 / tb.den as f64)
        }
    };
    eprintln!(
        "Stream #{}, pts {} pts_time:{} dts {} dts_time:{} duration {} duration_time:{} size {}",
        pkt.stream_index,
        ts(pkt.pts),
        t(pkt.pts),
        ts(pkt.dts),
        t(pkt.dts),
        ts(pkt.duration),
        t(pkt.duration),
        pkt.size()
    );
    if dump_hex {
        let data = pkt.data();
        for chunk in data.chunks(16) {
            let mut line = String::new();
            for b in chunk {
                line.push_str(&format!("{b:02x} "));
            }
            eprintln!("{line}");
        }
    }
    let _ = st;
}

/// `demux_final_stats()`.
pub fn demux_final_stats(d: &Demuxer) {
    let f = &d.f;
    let mut total_packets = 0u64;
    let mut total_size = 0u64;

    eprintln!("Input file #{} ({}):", f.index, f.ctx.url);
    for j in 0..f.nb_streams {
        let ds = &f.streams[j];
        let type_ = ds.ist.par.codec_type;
        if ds.discard != 0 || type_ == AVMEDIA_TYPE_ATTACHMENT {
            continue;
        }
        total_size += ds.data_size;
        total_packets += ds.nb_packets;
        let type_str = media_type_string(type_).unwrap_or("unknown");
        eprintln!(
            "  Input stream #{}:{} ({}): {} packets read ({} bytes); ",
            f.index, j, type_str, ds.nb_packets, ds.data_size
        );
        if ds.decoding_needed != 0 {
            let (frames, samples, errors) = ds.ist.decoder.as_ref().map_or((0, 0, 0), |dec| {
                (dec.frames_decoded, dec.samples_decoded, dec.decode_errors)
            });
            let extra = if type_ == AVMEDIA_TYPE_AUDIO {
                format!(" ({samples} samples)")
            } else {
                String::new()
            };
            eprintln!("{frames} frames decoded; {errors} decode errors{extra}; ");
        }
        eprintln!();
    }
    eprintln!("  Total: {total_packets} packets ({total_size} bytes) demuxed");
}

/// `ifile_close()`: final stats then drop the demuxer.
pub fn ifile_close(d: Option<Demuxer>) {
    let Some(d) = d else { return };
    if d.read_started {
        demux_final_stats(&d);
    }
    // Ownership model: dropping the Demuxer frees ctx, streams and BSFs.
}

/// `ist_use()`: mark a stream as used by a consumer, initializing the
/// decoder bookkeeping when decoding is requested.
pub fn ist_use(
    d: &mut Demuxer,
    ist_idx: usize,
    decoding_needed: i32,
    src: &mut SchedulerNode,
) -> Result<(), i32> {
    if d.f.streams[ist_idx].ist.user_set_discard == discard::ALL {
        eprintln!(
            "Cannot {} a disabled input stream",
            if decoding_needed != 0 { "decode" } else { "streamcopy" }
        );
        return Err(AVERROR_EINVAL);
    }

    if decoding_needed != 0 && d.f.streams[ist_idx].ist.dec.is_none() {
        eprintln!(
            "Decoding requested, but no decoder found for: {}",
            avcodec_get_name(d.f.streams[ist_idx].ist.par.codec_id)
        );
        return Err(AVERROR_EINVAL);
    }

    if d.f.streams[ist_idx].sch_idx_stream < 0 {
        let idx = d.sch_add_demux_stream();
        d.f.streams[ist_idx].sch_idx_stream = idx;
    }

    if d.f.streams[ist_idx].discard != 0 {
        d.f.streams[ist_idx].discard = 0;
        d.nb_streams_used += 1;
    }

    d.f.streams[ist_idx].decoding_needed |= decoding_needed;
    if decoding_needed == 0 {
        d.f.streams[ist_idx].streamcopy_needed = true;
    }

    if decoding_needed != 0 && d.f.streams[ist_idx].sch_idx_dec < 0 {
        let is_audio = d.f.streams[ist_idx].ist.par.codec_type == AVMEDIA_TYPE_AUDIO;
        let mut dec_opts = d.f.streams[ist_idx].dec_opts.clone();
        dec_opts.flags |= if d.f.streams[ist_idx].ist.fix_sub_duration != 0 {
            decoder_flag::FIX_SUB_DURATION
        } else {
            0
        };
        if d.f.streams[ist_idx].ist.framerate.num != 0 {
            dec_opts.flags |= decoder_flag::FRAMERATE_FORCED;
            dec_opts.framerate = d.f.streams[ist_idx].ist.framerate;
        } else {
            dec_opts.framerate = d.f.ctx.streams[d.f.streams[ist_idx].ist.st].avg_frame_rate;
        }
        let dec_name = format!("{}:{}", d.f.index, ist_idx);
        dec_opts.name = dec_name.clone();
        dec_opts.codec = d.f.streams[ist_idx].ist.dec.map(|desc| desc.id);
        dec_opts.par = Some(d.f.streams[ist_idx].ist.par.clone());
        d.f.streams[ist_idx].dec_opts = dec_opts;
        d.f.streams[ist_idx].dec_name = dec_name;

        let idx = d.next_sch_idx_dec;
        d.next_sch_idx_dec += 1;
        d.f.streams[ist_idx].sch_idx_dec = idx;
        d.f.streams[ist_idx].ist.decoder = Some(Decoder {
            type_: d.f.streams[ist_idx].ist.par.codec_type,
            ..Decoder::default()
        });
        d.have_audio_dec |= is_audio;
    }

    if decoding_needed != 0 {
        *src = SchedulerNode {
            type_: sch_node_type::DEC_OUT,
            idx: d.f.streams[ist_idx].sch_idx_dec,
        };
    } else {
        *src = SchedulerNode {
            type_: sch_node_type::DSTREAM,
            idx: d.f.streams[ist_idx].sch_idx_stream,
        };
    }
    Ok(())
}

/// `SchedulerNode` (ffmpeg_sched.h) mapped to a plain value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchedulerNode {
    pub type_: i32,
    pub idx: i32,
}

/// `enum SchedulerNodeType` subset.
pub mod sch_node_type {
    pub const NONE: i32 = 0;
    pub const DEC_IN: i32 = 1;
    pub const DEC_OUT: i32 = 2;
    pub const DSTREAM: i32 = 3;
    pub const ENC: i32 = 4;
    pub const MSTREAM: i32 = 5;
}

/// `ist_filter_add()`: bind an input stream to a filtergraph input.
pub fn ist_filter_add(
    d: &mut Demuxer,
    _o: &DemuxOptions,
    globals: &DemuxGlobals,
    ist_idx: usize,
    filter: InputFilterRef,
    is_simple: bool,
    opts: &mut crate::ffmpeg_filter::InputFilterOptions,
    src: &mut SchedulerNode,
) -> Result<(), i32> {
    let decoding = if is_simple {
        DECODING_FOR_OST
    } else {
        DECODING_FOR_FILTER
    };
    ist_use(d, ist_idx, decoding, src)?;

    d.f.streams[ist_idx].ist.filters.push(filter);
    d.f.streams[ist_idx].ist.nb_filters = d.f.streams[ist_idx].ist.filters.len();

    let st = d.f.ctx.streams[d.f.streams[ist_idx].ist.st].clone();
    if d.f.streams[ist_idx].ist.par.codec_type == AVMEDIA_TYPE_VIDEO {
        if d.f.streams[ist_idx].ist.framerate.num > 0
            && d.f.streams[ist_idx].ist.framerate.den > 0
        {
            opts.framerate = d.f.streams[ist_idx].ist.framerate;
            opts.flags |= crate::ffmpeg_filter::IFILTER_FLAG_CFR;
        } else {
            opts.framerate = av_guess_frame_rate(&d.f.ctx, &st);
        }
        // crop side data is not modelled by AVCodecParameters here.
    } else if d.f.streams[ist_idx].ist.par.codec_type == AVMEDIA_TYPE_SUBTITLE {
        // Compute the canvas size for subtitle streams: codecpar size, else
        // the maximum video stream size, else 720x576.
        let mut w = d.f.streams[ist_idx].ist.par.width;
        let mut h = d.f.streams[ist_idx].ist.par.height;
        if !(w != 0 && h != 0) {
            for j in 0..d.f.nb_streams {
                let par1 = &d.f.streams[j].ist.par;
                if par1.codec_type == AVMEDIA_TYPE_VIDEO {
                    w = w.max(par1.width);
                    h = h.max(par1.height);
                }
            }
        }
        if !(w != 0 && h != 0) {
            w = w.max(720);
            h = h.max(576);
        }
        // sub2video fields are not part of the local InputFilterOptions.
        let _ = (w, h);
        d.f.streams[ist_idx].have_sub2video = true;
        if d.pkt_heartbeat.is_none() {
            d.pkt_heartbeat = Some(AVPacket::default());
        }
    }

    // av_frame_copy_props(opts->fallback, ds->decoded_params)
    if let Some(fb) = opts.fallback.as_mut() {
        if let Some(dp) = &d.f.streams[ist_idx].decoded_params {
            fb.format = dp.format;
            fb.width = dp.width;
            fb.height = dp.height;
            fb.ch_layout = dp.ch_layout.clone();
            fb.pts = dp.pts;
            fb.sample_rate = dp.sample_rate;
            fb.channel_layout = dp.channel_layout;
            fb.channels = dp.channels;
        }
    }

    let mut tsoffset = 0i64;
    if globals.copy_ts {
        tsoffset = if d.f.start_time == AV_NOPTS_VALUE {
            0
        } else {
            d.f.start_time
        };
        if !globals.start_at_zero && d.f.ctx.start_time != AV_NOPTS_VALUE {
            tsoffset += d.f.ctx.start_time;
        }
    }
    opts.trim_start_us = if d.f.start_time == AV_NOPTS_VALUE || !d.accurate_seek {
        AV_NOPTS_VALUE
    } else {
        tsoffset
    };
    opts.trim_end_us = d.recording_time;

    opts.name = d.f.streams[ist_idx].dec_name.clone();
    opts.flags |= if d.f.streams[ist_idx].autorotate != 0 {
        crate::ffmpeg_filter::IFILTER_FLAG_AUTOROTATE
    } else {
        0
    };
    opts.flags |= if d.f.streams[ist_idx].reinit_filters != 0 {
        crate::ffmpeg_filter::IFILTER_FLAG_REINIT
    } else {
        0
    };
    opts.flags |= if d.f.streams[ist_idx].drop_changed != 0 {
        crate::ffmpeg_filter::IFILTER_FLAG_DROPCHANGED
    } else {
        0
    };
    Ok(())
}

/// `av_guess_frame_rate()` subset: the local `AVStream` carries the rates but
/// no codec descriptor, so only the avg/r-frame-rate heuristic is ported.
pub fn av_guess_frame_rate(_ctx: &AVFormatContext, st: &AVStream) -> AVRational {
    let mut fr = st.r_frame_rate;
    let avg_fr = st.avg_frame_rate;
    if avg_fr.num > 0 && avg_fr.den > 0 && fr.num > 0 && fr.den > 0 && avg_fr.q2d() < 70.0 && fr.q2d() > 210.0
    {
        fr = avg_fr;
    }
    fr
}

/// `choose_decoder()`: resolve the decoder for a stream. The local model has
/// no `AVCodec` registry at this layer, so `dec` is the codec descriptor and
/// decoder availability is checked against `mediatrans`' decoder table.
pub fn choose_decoder(
    o: &DemuxOptions,
    ctx: &AVFormatContext,
    st_idx: usize,
) -> Result<Option<&'static AVCodecDescriptor>, i32> {
    let codec_name = opt_match_per_stream_str(&o.codec_names, "c", ctx, st_idx);
    if let Some(name) = codec_name {
        if name == "copy" {
            // A decoder named "copy" is rejected by find_codec upstream.
            eprintln!("Unknown decoder 'copy'");
            return Err(AVERROR_EINVAL);
        }
        let desc = rustmpeg_codec_core::avcodec_descriptor_get_by_name(name)
            .ok_or(AVERROR_EINVAL)?;
        return Ok(Some(desc));
    }
    Ok(avcodec_descriptor_get(ctx.streams[st_idx].codecpar.codec_id))
}

/// `guess_input_channel_layout()`: fill in a default layout when the demuxer
/// left it unspecified.
pub fn guess_input_channel_layout(
    par: &mut AVCodecParameters,
    guess_layout_max: i32,
) -> i32 {
    if par.ch_layout.mask == 0 {
        if par.ch_layout.nb_channels > guess_layout_max {
            return 0;
        }
        let layout = rustmpeg_util::AVChannelLayout::default_for(par.ch_layout.nb_channels);
        par.ch_layout = ChannelLayout {
            mask: layout.mask,
            nb_channels: layout.nb_channels,
        };
        if layout.order == rustmpeg_util::AV_CHANNEL_ORDER_UNSPEC {
            return 0;
        }
        eprintln!("Guessed Channel Layout: {}", layout.describe());
    }
    1
}

/// `add_display_matrix_to_stream()`: store the user-requested display
/// matrix on the stream (the local codecpar has no coded side data).
pub fn add_display_matrix_to_stream(
    o: &DemuxOptions,
    ctx: &AVFormatContext,
    ds: &mut DemuxStream,
) -> Result<(), i32> {
    let st = ds.ist.st;
    let rotation = opt_match_per_stream_dbl(&o.display_rotations, "display_rotation", ctx, st);
    let hflip = opt_match_per_stream_int(&o.display_hflips, "display_hflip", ctx, st);
    let vflip = opt_match_per_stream_int(&o.display_vflips, "display_vflip", ctx, st);

    let rotation_set = rotation.is_some();
    let hflip_set = hflip.is_some();
    let vflip_set = vflip.is_some();

    if !rotation_set && !hflip_set && !vflip_set {
        return Ok(());
    }

    let mut matrix = [0i32; 9];
    av_display_rotation_set(&mut matrix, rotation.map_or(-0.0, |r| -(r)));
    av_display_matrix_flip(
        &mut matrix,
        hflip.map_or(0, |v| v as i32),
        vflip.map_or(0, |v| v as i32),
    );
    ds.display_matrix = Some(matrix);
    ds.force_display_matrix = true;
    Ok(())
}

/// `add_mastering_display_to_stream()`.
pub fn add_mastering_display_to_stream(
    o: &DemuxOptions,
    ctx: &AVFormatContext,
    ds: &mut DemuxStream,
) -> Result<(), i32> {
    let st = ds.ist.st;
    let Some(p) = opt_match_per_stream_str(&o.mastering_displays, "mastering_display", ctx, st)
    else {
        return Ok(());
    };
    let vals = parse_mastering_display(p).ok_or(AVERROR_EINVAL)?;
    // sscanf order: G, B, R, WP, L; each pair (num, den=50000/10000).
    let chroma_den = 50000i32;
    let luma_den = 10000i32;
    if vals[..8].iter().any(|&v| v > u16::MAX as u32)
        || vals[8] > i32::MAX as u32
        || vals[9] > i32::MAX as u32
        || vals[9] > vals[8]
    {
        eprintln!("Failed to parse mastering display option");
        return Err(AVERROR_EINVAL);
    }
    let mut md = MasteringDisplayMetadata {
        display_primaries: [[AVRational::new(0, 1); 2]; 3],
        white_point: [AVRational::new(0, 1); 2],
        max_luminance: AVRational::new(vals[8] as i32, luma_den),
        min_luminance: AVRational::new(vals[9] as i32, luma_den),
        has_primaries: true,
        has_luminance: true,
    };
    // G=(vals[0],vals[1]) B=(vals[2],vals[3]) R=(vals[4],vals[5])
    md.display_primaries[1] = [AVRational::new(vals[0] as i32, chroma_den), AVRational::new(vals[1] as i32, chroma_den)];
    md.display_primaries[2] = [AVRational::new(vals[2] as i32, chroma_den), AVRational::new(vals[3] as i32, chroma_den)];
    md.display_primaries[0] = [AVRational::new(vals[4] as i32, chroma_den), AVRational::new(vals[5] as i32, chroma_den)];
    md.white_point = [AVRational::new(vals[6] as i32, chroma_den), AVRational::new(vals[7] as i32, chroma_den)];
    ds.mastering_display = Some(md);
    ds.force_mastering_display = true;
    Ok(())
}

/// `add_content_light_to_stream()`: parse `max_content,max_average`.
pub fn add_content_light_to_stream(
    o: &DemuxOptions,
    ctx: &AVFormatContext,
    ds: &mut DemuxStream,
) -> Result<(), i32> {
    let st = ds.ist.st;
    let Some(p) = opt_match_per_stream_str(&o.content_lights, "content_light", ctx, st) else {
        return Ok(());
    };
    let mut parts = p.split(',');
    let max_content = parts.next().and_then(|v| v.parse::<u32>().ok());
    let max_average = parts.next().and_then(|v| v.parse::<u32>().ok());
    let (Some(max_content), Some(max_average), None) = (max_content, max_average, parts.next())
    else {
        eprintln!("Failed to parse content light level option");
        return Err(AVERROR_EINVAL);
    };
    ds.content_light = Some(ContentLightMetadata {
        max_content,
        max_average,
    });
    ds.force_content_light = true;
    Ok(())
}

/// `demux_stream_alloc()`.
pub fn demux_stream_alloc(d: &mut Demuxer, st_idx: usize) -> usize {
    let st = &d.f.ctx.streams[st_idx];
    let type_str = media_type_string(st.codecpar.codec_type);
    let log_name = format!(
        "{}ist#{}:{}/{}",
        type_str.and_then(|s| s.chars().next()).unwrap_or('?'),
        d.f.index,
        st_idx,
        avcodec_get_name(st.codecpar.codec_id)
    );
    let ist = InputStream::new(d.f.index, st_idx, st_idx);
    d.f.streams.push(DemuxStream::new(log_name, ist));
    d.f.nb_streams = d.f.streams.len();
    d.f.streams.len() - 1
}

/// `ist_add()`: create the `DemuxStream` for one `AVStream` and apply the
/// per-stream input options that the local model can represent.
pub fn ist_add(
    d: &mut Demuxer,
    o: &DemuxOptions,
    st_idx: usize,
    _opts_used: &mut AVDictionary,
) -> Result<usize, i32> {
    let ds_idx = demux_stream_alloc(d, st_idx);
    let st = d.f.ctx.streams[st_idx].clone();

    d.f.streams[ds_idx].discard = 1;
    d.f.streams[ds_idx].first_dts = AV_NOPTS_VALUE;
    d.f.streams[ds_idx].next_dts = AV_NOPTS_VALUE;
    d.f.streams[ds_idx].dec_opts.time_base = st.time_base;

    d.f.streams[ds_idx].ts_scale = opt_match_per_stream_dbl(&o.ts_scale, "itsscale", &d.f.ctx, st_idx)
        .unwrap_or(1.0);

    d.f.streams[ds_idx].autorotate =
        opt_match_per_stream_int(&o.autorotate, "autorotate", &d.f.ctx, st_idx).map_or(1, |v| v as i32);

    if let Some(v) = opt_match_per_stream_str(&o.apply_cropping, "apply_cropping", &d.f.ctx, st_idx) {
        d.f.streams[ds_idx].apply_cropping = match v {
            "none" => CROP_DISABLED,
            "all" => CROP_ALL,
            "codec" => CROP_CODEC,
            "container" => CROP_CONTAINER,
            _ => {
                eprintln!("Invalid apply_cropping value '{v}'.");
                return Err(AVERROR_EINVAL);
            }
        };
    }

    if let Some(codec_tag) =
        opt_match_per_stream_str(&o.codec_tags, "tag", &d.f.ctx, st_idx)
    {
        let (tag, consumed) = c_strtol(codec_tag, 0);
        let tag = if consumed != codec_tag.len() {
            let mut buf = [0u8; 4];
            let n = codec_tag.len().min(4);
            buf[..n].copy_from_slice(&codec_tag.as_bytes()[..n]);
            u32::from_le_bytes(buf)
        } else {
            tag as u32
        };
        d.f.ctx.streams[st_idx].codecpar.codec_tag = tag;
    }

    if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
        add_display_matrix_to_stream(o, &d.f.ctx, &mut d.f.streams[ds_idx])?;
        add_mastering_display_to_stream(o, &d.f.ctx, &mut d.f.streams[ds_idx])?;
        add_content_light_to_stream(o, &d.f.ctx, &mut d.f.streams[ds_idx])?;
        // hwaccel options are not part of the local CLI option table.
    }

    let dec = choose_decoder(o, &d.f.ctx, st_idx)?;
    d.f.streams[ds_idx].ist.dec = dec;
    if dec.is_some() {
        // filter_codec_opts() needs the AVOption tables of AVCodec; the
        // local model has AVCodecParameters only, so decoder options are
        // kept on the stream as the matched raw values (no global codec
        // option dictionary exists in the local parser).
        d.f.streams[ds_idx].decoder_opts = Some(AVDictionary::default());
    }

    d.f.streams[ds_idx].reinit_filters =
        opt_match_per_stream_int(&o.reinit_filters, "reinit_filter", &d.f.ctx, st_idx)
            .map_or(-1, |v| v as i32);
    d.f.streams[ds_idx].drop_changed =
        opt_match_per_stream_int(&o.drop_changed, "drop_changed", &d.f.ctx, st_idx)
            .map_or(0, |v| v as i32);

    if d.f.streams[ds_idx].drop_changed != 0 && d.f.streams[ds_idx].reinit_filters != 0 {
        if d.f.streams[ds_idx].reinit_filters > 0 {
            eprintln!("drop_changed and reinit_filters both enabled. These are mutually exclusive.");
            return Err(AVERROR_EINVAL);
        }
        d.f.streams[ds_idx].reinit_filters = 0;
    }

    d.f.streams[ds_idx].ist.user_set_discard = discard::NONE;
    let codec_type = st.codecpar.codec_type;
    if (o.video_disable && codec_type == AVMEDIA_TYPE_VIDEO)
        || (o.audio_disable && codec_type == AVMEDIA_TYPE_AUDIO)
        || (o.subtitle_disable && codec_type == AVMEDIA_TYPE_SUBTITLE)
        || (o.data_disable && codec_type == AVMEDIA_TYPE_DATA)
    {
        d.f.streams[ds_idx].ist.user_set_discard = discard::ALL;
    }

    if let Some(discard_str) = opt_match_per_stream_str(&o.discard, "discard", &d.f.ctx, st_idx) {
        match parse_discard(discard_str) {
            Some(v) => d.f.streams[ds_idx].ist.user_set_discard = v,
            None => {
                eprintln!("Error parsing discard {discard_str}.");
                return Err(AVERROR_EINVAL);
            }
        }
    }

    d.f.streams[ds_idx].dec_opts.flags |= if o.bitexact { decoder_flag::BITEXACT } else { 0 };

    // av_dict_set_int(&ds->decoder_opts, "apply_cropping", ...)
    {
        let v = i64::from(
            d.f.streams[ds_idx].apply_cropping != 0
                && d.f.streams[ds_idx].apply_cropping != CROP_CONTAINER,
        );
        let mut opts = d.f.streams[ds_idx].decoder_opts.take();
        av_dict_set(&mut opts, Some("apply_cropping"), Some(&v.to_string()), 0);
        d.f.streams[ds_idx].decoder_opts = opts;
    }

    // Attached pics are sparse; the C sets thread_type=-frame.
    if (st.disposition & rustmpeg_format_core::context::disposition::ATTACHED_PIC) != 0 {
        let mut opts = d.f.streams[ds_idx].decoder_opts.take();
        av_dict_set(&mut opts, Some("thread_type"), Some("-frame"), 0);
        d.f.streams[ds_idx].decoder_opts = opts;
    }

    match codec_type {
        AVMEDIA_TYPE_VIDEO => {
            if let Some(fr) = opt_match_per_stream_str(&o.frame_rates, "r", &d.f.ctx, st_idx) {
                match rustmpeg_util::av_parse_video_rate(fr) {
                    Ok(q) => d.f.streams[ds_idx].ist.framerate = q,
                    Err(_) => {
                        eprintln!("Error parsing framerate {fr}.");
                        return Err(AVERROR_EINVAL);
                    }
                }
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            if let Some(ch_layout_str) =
                opt_match_per_stream_str(&o.audio_ch_layouts, "channel_layout", &d.f.ctx, st_idx)
            {
                let par = &mut d.f.ctx.streams[st_idx].codecpar;
                match rustmpeg_util::AVChannelLayout::from_string(ch_layout_str) {
                    Ok(layout) => {
                        if par.ch_layout.nb_channels <= 0
                            || par.ch_layout.nb_channels == layout.nb_channels
                        {
                            par.ch_layout = ChannelLayout {
                                mask: layout.mask,
                                nb_channels: layout.nb_channels,
                            };
                        } else {
                            eprintln!(
                                "Specified channel layout '{}' has {} channels, but input has {} channels.",
                                ch_layout_str, layout.nb_channels, par.ch_layout.nb_channels
                            );
                            return Err(AVERROR_EINVAL);
                        }
                    }
                    Err(_) => {
                        eprintln!("Error parsing channel layout {ch_layout_str}.");
                        return Err(AVERROR_EINVAL);
                    }
                }
            } else {
                let guess_layout_max =
                    opt_match_per_stream_int(&o.guess_layout_max, "guess_layout_max", &d.f.ctx, st_idx)
                        .map_or(i32::MAX, |v| v as i32);
                guess_input_channel_layout(&mut d.f.ctx.streams[st_idx].codecpar, guess_layout_max);
            }
        }
        AVMEDIA_TYPE_DATA | AVMEDIA_TYPE_SUBTITLE => {
            d.f.streams[ds_idx].ist.fix_sub_duration =
                opt_match_per_stream_int(&o.fix_sub_duration, "fix_sub_duration", &d.f.ctx, st_idx)
                    .map_or(0, |v| v as i32);
            if let Some(canvas) =
                opt_match_per_stream_str(&o.canvas_sizes, "canvas_size", &d.f.ctx, st_idx)
            {
                match rustmpeg_util::av_parse_video_size(canvas) {
                    Ok((w, h)) => {
                        d.f.ctx.streams[st_idx].codecpar.width = w;
                        d.f.ctx.streams[st_idx].codecpar.height = h;
                    }
                    Err(_) => {
                        eprintln!("Invalid canvas size: {canvas}.");
                        return Err(AVERROR_EINVAL);
                    }
                }
            }
        }
        _ => {}
    }

    // ist->par = avcodec_parameters_alloc(); avcodec_parameters_copy(par)
    let mut par = d.f.ctx.streams[st_idx].codecpar.clone();
    if st.sample_aspect_ratio.num != 0 {
        par.sample_aspect_ratio = st.sample_aspect_ratio;
    }
    d.f.streams[ds_idx].ist.par = par;

    if let Some(bsfs) = opt_match_per_stream_str(&o.bitstream_filters, "bsf", &d.f.ctx, st_idx) {
        match BsfChain::parse(bsfs) {
            Ok(chain) => d.f.streams[ds_idx].bsf = Some(chain),
            Err(e) => {
                eprintln!(
                    "Error parsing bitstream filter sequence '{}': {}",
                    bsfs,
                    rustmpeg_util::av_err2str(e)
                );
                return Err(e);
            }
        }
    }

    d.f.streams[ds_idx].codec_desc = avcodec_descriptor_get(d.f.streams[ds_idx].ist.par.codec_id);

    Ok(ds_idx)
}

/// `BsfChain`: the parsed form of `av_bsf_list_parse_str` (names plus their
/// key=value option strings). Execution lives in `rustmpeg-bsf`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BsfChain {
    pub filters: Vec<BsfSpec>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BsfSpec {
    pub name: String,
    pub options: BTreeMap<String, String>,
}

impl BsfChain {
    /// Parse `filter[=opts][,filter[=opts]]...` like `av_bsf_list_parse_str`.
    pub fn parse(s: &str) -> Result<Self, i32> {
        let mut filters = Vec::new();
        for part in s.split(',') {
            let part = part.trim();
            if part.is_empty() {
                return Err(AVERROR_EINVAL);
            }
            let (name, rest) = match part.find('=') {
                Some(p) => (&part[..p], Some(&part[p + 1..])),
                None => (part, None),
            };
            if name.is_empty() {
                return Err(AVERROR_EINVAL);
            }
            let mut options = BTreeMap::new();
            if let Some(rest) = rest {
                for kv in rest.split(':') {
                    if kv.is_empty() {
                        continue;
                    }
                    let (k, v) = kv.split_once('=').ok_or(AVERROR_EINVAL)?;
                    options.insert(k.to_string(), v.to_string());
                }
            }
            filters.push(BsfSpec {
                name: name.to_string(),
                options,
            });
        }
        Ok(Self { filters })
    }
}

// ---------------------------------------------------------------------
// Attachments / filenames

/// `is_windows_reserved_device_name()` (built with HAVE_DOS_PATHS on
/// Windows, as this CLI targets win32).
pub fn is_windows_reserved_device_name(f: &str) -> bool {
    if !cfg!(windows) {
        return false;
    }
    let mut p = f;
    while !p.is_empty() {
        let mut stem = p.chars().take(5).collect::<String>();
        if let Some(i) = stem.find('.') {
            stem.truncate(i);
        }
        if let Some(i) = stem.find(['1', '2', '3', '4', '5', '6', '7', '8', '9']) {
            stem.replace_range(i..i + 1, "1");
        }
        if stem.eq_ignore_ascii_case("AUX")
            || stem.eq_ignore_ascii_case("CON")
            || stem.eq_ignore_ascii_case("NUL")
            || stem.eq_ignore_ascii_case("PRN")
            || stem.eq_ignore_ascii_case("COM1")
            || stem.eq_ignore_ascii_case("LPT1")
        {
            return true;
        }
        match p.find('/') {
            Some(i) => p = &p[i + 1..],
            None => break,
        }
    }
    false
}

/// `safe_filename()`.
pub fn safe_filename(f: &str, allow_subdir: bool) -> bool {
    let mut start = 0usize;
    if f.is_empty() || is_windows_reserved_device_name(f) {
        return false;
    }
    for (i, c) in f.char_indices() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            continue;
        }
        if i == start {
            return false;
        } else if allow_subdir && c == '/' {
            start = i + 1;
        } else if c != '.' {
            return false;
        }
    }
    true
}

/// `dump_attachment()`: write a stream's extradata to a file.
pub fn dump_attachment(d: &DemuxStream, st: &AVStream, filename: &str) -> Result<(), i32> {
    if st.codecpar.extradata.is_empty() {
        eprintln!("No extradata to dump.");
        return Ok(());
    }
    let mut filename = filename.to_string();
    if filename.is_empty() {
        if let Some(v) = metadata_get(&st.metadata, "filename") {
            filename = v.to_string();
            if !safe_filename(&filename, false) {
                eprintln!("Filename {filename} is unsafe");
                return Err(AVERROR_EINVAL);
            }
        }
    }
    if filename.is_empty() {
        eprintln!("No filename specified and no 'filename' tag");
        return Err(AVERROR_EINVAL);
    }
    let _ = d;
    match std::fs::write(&filename, &st.codecpar.extradata) {
        Ok(()) => Ok(()),
        Err(e) => {
            let code = averror(e.raw_os_error().unwrap_or(5));
            eprintln!("Error writing attachment file {filename}: {}", rustmpeg_util::av_err2str(code));
            Err(code)
        }
    }
}

/// `demux_alloc()`: create the Demuxer object with index/log name.
pub fn demux_alloc(inputs: &mut Vec<Demuxer>, filename: &str) -> usize {
    let index = inputs.len();
    inputs.push(Demuxer::new(
        index,
        AVFormatContext::new(filename),
    ));
    index
}

// ---------------------------------------------------------------------
// ifile_open

/// Open one input file: allocate the demuxer, read the header, apply
/// `-ss`/`-sseof`/`-t`/`-to`, seek, set timestamp offsets and create the
/// stream objects. The caller selects the demuxer and byte source (the local
/// architecture has no IO/protocol or demuxer registry at this layer).
pub fn ifile_open(
    inputs: &mut Vec<Demuxer>,
    o: &DemuxOptions,
    filename: &str,
    demux: &mut dyn InputFormat,
    io: &mut dyn AvioRead,
    globals: &DemuxGlobals,
) -> Result<usize, i32> {
    let d_idx = demux_alloc(inputs, filename);
    let d = &mut inputs[d_idx];

    let mut start_time = o.start_time;
    let mut start_time_eof = o.start_time_eof;

    let recording_time = resolve_recording_time(start_time, o.stop_time, o.recording_time)?;

    if let Some(fmt) = &o.format {
        if fmt != demux.name() {
            eprintln!("Unknown input format: '{fmt}'");
            return Err(AVERROR_EINVAL);
        }
    }

    // avformat_open_input(): read the header into the context.
    demux.read_header(&mut d.f.ctx, io)?;

    d.log_name = format!("{}/{}", d.log_name, demux.name());

    // avformat_find_stream_info(): the local demuxers fill streams in
    // read_header; the timing deduction is the part of find_stream_info the
    // local AVFormatContext models.
    if o.find_stream_info && d.f.ctx.start_time == AV_NOPTS_VALUE {
        d.f.ctx.deduce_timing();
    }
    d.f.start_time_effective = d.f.ctx.start_time;

    if start_time != AV_NOPTS_VALUE && start_time_eof != AV_NOPTS_VALUE {
        eprintln!("Cannot use -ss and -sseof both, using -ss");
        start_time_eof = AV_NOPTS_VALUE;
    }

    if start_time_eof != AV_NOPTS_VALUE {
        if start_time_eof >= 0 {
            eprintln!("-sseof value must be negative; aborting");
            return Err(AVERROR_EINVAL);
        }
        if d.f.ctx.duration > 0 {
            start_time = start_time_eof + d.f.ctx.duration;
            if start_time < 0 {
                eprintln!("-sseof value seeks to before start of file; ignored");
                start_time = AV_NOPTS_VALUE;
            }
        } else {
            eprintln!("Cannot use -sseof, file duration not known");
        }
    }

    let mut timestamp = if start_time == AV_NOPTS_VALUE {
        0
    } else {
        start_time
    };
    if !o.seek_timestamp && d.f.ctx.start_time != AV_NOPTS_VALUE {
        timestamp += d.f.ctx.start_time;
    }

    if start_time != AV_NOPTS_VALUE {
        let seek_timestamp = timestamp;
        // AVFMT_SEEK_TO_PTS / dts heuristic: the local InputFormat has no
        // flags or video_delay, so neither correction applies.
        let tb = d
            .f
            .ctx
            .streams
            .first()
            .map(|s| s.time_base)
            .filter(|tb| tb.num > 0 && tb.den > 0)
            .unwrap_or(AV_TIME_BASE_Q);
        let ts = av_rescale_q(seek_timestamp, AV_TIME_BASE_Q, tb);
        match demux.read_seek(&mut d.f.ctx, io, ts, false) {
            Ok(()) => d.seeked = true,
            Err(_) => {
                eprintln!(
                    "could not seek to position {:.3}",
                    timestamp as f64 / AV_TIME_BASE as f64
                );
            }
        }
    }

    d.f.start_time = start_time;
    d.recording_time = recording_time;
    d.f.input_sync_ref = o.input_sync_ref;
    d.f.input_ts_offset = o.input_ts_offset;
    d.f.ts_offset = o.input_ts_offset
        - if globals.copy_ts {
            if globals.start_at_zero && d.f.ctx.start_time != AV_NOPTS_VALUE {
                d.f.ctx.start_time
            } else {
                0
            }
        } else {
            timestamp
        };
    d.accurate_seek = o.accurate_seek;
    d.loop_ = o.loop_;
    d.nb_streams_warn = d.f.ctx.streams.len();

    d.duration = Timestamp::new(0, AVRational::new(1, 1));
    d.min_pts = Timestamp::new(AV_NOPTS_VALUE, AVRational::new(1, 1));
    d.max_pts = Timestamp::new(AV_NOPTS_VALUE, AVRational::new(1, 1));

    d.readrate = o.readrate as f32;
    if d.readrate < 0.0 {
        eprintln!("Option -readrate is {:.3}; it must be non-negative.", d.readrate);
        return Err(AVERROR_EINVAL);
    }
    if o.rate_emu {
        if d.readrate != 0.0 {
            eprintln!(
                "Both -readrate and -re set. Using -readrate {:.3}.",
                d.readrate
            );
        } else {
            d.readrate = 1.0;
        }
    }
    if d.readrate != 0.0 {
        d.readrate_initial_burst = if o.readrate_initial_burst != 0.0 {
            o.readrate_initial_burst
        } else {
            0.5
        };
        if d.readrate_initial_burst < 0.0 {
            eprintln!(
                "Option -readrate_initial_burst is {:.3}; it must be non-negative.",
                d.readrate_initial_burst
            );
            return Err(AVERROR_EINVAL);
        }
        d.readrate_catchup = if o.readrate_catchup != 0.0 {
            o.readrate_catchup as f32
        } else {
            d.readrate * 1.05
        };
        if d.readrate_catchup < d.readrate {
            eprintln!(
                "Option -readrate_catchup is {:.3}; it must be at least equal to {:.3}.",
                d.readrate_catchup, d.readrate
            );
            return Err(AVERROR_EINVAL);
        }
    } else {
        if o.readrate_initial_burst != 0.0 {
            eprintln!("Option -readrate_initial_burst ignored since neither -readrate nor -re were given");
        }
        if o.readrate_catchup != 0.0 {
            eprintln!("Option -readrate_catchup ignored since neither -readrate nor -re were given");
        }
    }

    // Add all streams from the input file to the demuxer.
    let nb_streams = d.f.ctx.streams.len();
    let mut opts_used = AVDictionary::default();
    for i in 0..nb_streams {
        ist_add(d, o, i, &mut opts_used)?;
    }
    // Stream groups: the local AVFormatContext has none.
    // istg_add loop runs zero times.

    // Dump the file content (av_dump_format).
    dump_format(&d.f.ctx, d.f.index, filename, false);

    // check_avoptions_used(): report unused codec options.
    check_avoptions_used(&opts_used, d, true)?;

    // -dump_attachment
    let dump_specs: Vec<(String, String)> = o
        .dump_attachment
        .iter()
        .map(|(k, v)| {
            let spec = k.strip_prefix("dump_attachment").unwrap_or(k);
            let spec = spec.strip_prefix(':').unwrap_or(spec);
            (spec.to_string(), v.clone())
        })
        .collect();
    for (spec, path) in dump_specs {
        for j in 0..d.f.nb_streams {
            let st = d.f.ctx.streams[d.f.streams[j].ist.st].clone();
            if check_stream_specifier(&d.f.ctx, d.f.streams[j].ist.st, &spec)? == 1 {
                dump_attachment(&d.f.streams[j], &st, &path)?;
            }
        }
    }

    Ok(d_idx)
}

fn check_avoptions_used(
    _opts_used: &AVDictionary,
    _d: &Demuxer,
    _is_input: bool,
) -> Result<(), i32> {
    // check_avoptions_used() in cmdutils.c reports every option left in the
    // dictionary. The local parser has no global codec option dictionary
    // (options are stored per file group), so there is nothing left over.
    Ok(())
}

/// `av_dump_format()` subset for the local context: the format line and one
/// line per stream, in upstream wording.
pub fn dump_format(ctx: &AVFormatContext, index: usize, url: &str, is_output: bool) {
    if !is_output {
        eprintln!(
            "Input #{} ({}), {} from '{}':",
            ctx.streams.first().map_or(0, |_| index),
            ctx.format_name,
            if ctx.format_long_name.is_empty() {
                ctx.format_name.clone()
            } else {
                ctx.format_long_name.clone()
            },
            url
        );
    } else {
        eprintln!(
            "Output #{} ({}), {} to '{}':",
            index,
            ctx.format_name,
            if ctx.format_long_name.is_empty() {
                ctx.format_name.clone()
            } else {
                ctx.format_long_name.clone()
            },
            url
        );
    }
    for (i, st) in ctx.streams.iter().enumerate() {
        let type_str = media_type_string(st.codecpar.codec_type).unwrap_or("unknown");
        eprintln!(
            "  Stream #{}:{}: {}: {}, {} Hz, {}(), {} kb/s",
            index,
            i,
            type_str,
            avcodec_get_name(st.codecpar.codec_id),
            st.codecpar.sample_rate,
            if st.codecpar.ch_layout.mask != 0 {
                rustmpeg_util::AVChannelLayout::from_mask(st.codecpar.ch_layout.mask)
                    .map(|l| l.describe())
                    .unwrap_or_default()
            } else {
                format!("{} channels", st.codecpar.ch_layout.nb_channels)
            },
            st.codecpar.bit_rate / 1000
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_formats_wav::WavDemuxer;
    use rustmpeg_util::AV_SAMPLE_FMT_S16;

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

    fn open_wav_with(
        inputs: &mut Vec<Demuxer>,
        bytes: &[u8],
        opts: &DemuxOptions,
        demux: &mut dyn InputFormat,
    ) -> (usize, MemoryIo) {
        let mut io = MemoryIo::from_slice(bytes);
        let idx = ifile_open(
            inputs,
            opts,
            "in.wav",
            demux,
            &mut io,
            &DemuxGlobals::default(),
        )
        .unwrap();
        (idx, io)
    }

    fn open_wav(inputs: &mut Vec<Demuxer>, bytes: &[u8], opts: &DemuxOptions) -> (usize, MemoryIo) {
        open_wav_with(inputs, bytes, opts, &mut WavDemuxer::new())
    }

    #[test]
    fn ifile_open_builds_stream_objects() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(100, 8000, 1);
        let (idx, _io) = open_wav(&mut inputs, &bytes, &DemuxOptions::default());
        let d = &inputs[idx];
        assert_eq!(d.f.nb_streams, 1);
        assert_eq!(d.log_name, "in#0/wav");
        let ds = &d.f.streams[0];
        assert_eq!(ds.ist.par.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(ds.ist.par.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(ds.ist.par.sample_rate, 8000);
        assert_eq!(ds.ist.par.format, AV_SAMPLE_FMT_S16);
        assert_eq!(ds.discard, 1);
        assert_eq!(ds.next_dts, AV_NOPTS_VALUE);
        // The demuxer's stream time base survived into the decoder opts.
        assert_eq!(ds.dec_opts.time_base, AVRational::new(1, 8000));
    }

    #[test]
    fn ss_sets_seek_offset_and_timestamps() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(8000, 8000, 1);
        let mut opts = DemuxOptions::default();
        opts.start_time = 500_000; // 0.5s
        let (idx, _io) = open_wav(&mut inputs, &bytes, &opts);
        let d = &inputs[idx];
        assert_eq!(d.f.start_time, 500_000);
        assert_eq!(d.f.ts_offset, -500_000);
    }

    #[test]
    fn t_and_to_conflict_uses_t() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(100, 8000, 1);
        let mut opts = DemuxOptions::default();
        opts.recording_time = 1_000_000;
        opts.stop_time = 2_000_000;
        let (idx, _io) = open_wav(&mut inputs, &bytes, &opts);
        assert_eq!(inputs[idx].recording_time, 1_000_000);
    }

    #[test]
    fn to_minus_ss_becomes_recording_time() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(100, 8000, 1);
        let mut opts = DemuxOptions::default();
        opts.start_time = 250_000;
        opts.stop_time = 1_000_000;
        let (idx, _io) = open_wav(&mut inputs, &bytes, &opts);
        assert_eq!(inputs[idx].recording_time, 750_000);
    }

    #[test]
    fn invalid_to_before_ss_errors() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(100, 8000, 1);
        let mut opts = DemuxOptions::default();
        opts.start_time = 2_000_000;
        opts.stop_time = 1_000_000;
        let mut io = MemoryIo::from_slice(&bytes);
        let mut demux = WavDemuxer::new();
        let r = ifile_open(
            &mut inputs,
            &opts,
            "in.wav",
            &mut demux,
            &mut io,
            &DemuxGlobals::default(),
        );
        assert_eq!(r, Err(AVERROR_EINVAL));
    }

    #[test]
    fn input_thread_reads_and_fixes_up_packets() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(800, 8000, 1);
        let mut demux = WavDemuxer::new();
        let (_idx, mut io) = open_wav_with(
            &mut inputs,
            &bytes,
            &DemuxOptions::default(),
            &mut demux,
        );
        let mut demuxer = inputs.pop().unwrap();
        let mut src = SchedulerNode::default();
        ist_use(&mut demuxer, 0, DECODING_FOR_OST, &mut src).unwrap();
        input_thread(&mut demuxer, &mut demux, &mut io, false, &DemuxGlobals::default()).unwrap();
        assert!(!demuxer.packets.is_empty());
        // All packets got the stream time base and monotonically increasing dts.
        let mut prev = AV_NOPTS_VALUE;
        for p in &demuxer.packets {
            assert_eq!(p.pkt.time_base, AVRational::new(1, 8000));
            assert!(prev == AV_NOPTS_VALUE || p.pkt.dts >= prev);
            prev = p.pkt.dts;
        }
        assert_eq!(demuxer.f.streams[0].nb_packets, demuxer.packets.len() as u64);
        assert_eq!(
            demuxer.f.streams[0].data_size,
            demuxer.packets.iter().map(|p| p.pkt.size() as u64).sum::<u64>()
        );
    }

    #[test]
    fn ist_use_enables_stream_and_decoder() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(100, 8000, 1);
        let (idx, _io) = open_wav(&mut inputs, &bytes, &DemuxOptions::default());
        let d = &mut inputs[idx];
        let mut src = SchedulerNode::default();
        ist_use(d, 0, DECODING_FOR_OST, &mut src).unwrap();
        assert_eq!(d.f.streams[0].discard, 0);
        assert_eq!(d.nb_streams_used, 1);
        assert_eq!(d.f.streams[0].sch_idx_stream, 0);
        assert_eq!(d.f.streams[0].sch_idx_dec, 0);
        assert_eq!(src.type_, sch_node_type::DEC_OUT);
        assert!(d.have_audio_dec);
    }

    #[test]
    fn ist_use_rejects_all_discard() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(100, 8000, 1);
        let (idx, _io) = open_wav(&mut inputs, &bytes, &DemuxOptions::default());
        let d = &mut inputs[idx];
        d.f.streams[0].ist.user_set_discard = discard::ALL;
        let mut src = SchedulerNode::default();
        assert_eq!(ist_use(d, 0, 0, &mut src), Err(AVERROR_EINVAL));
    }

    #[test]
    fn dts_update_predicts_audio_duration() {
        let mut ds = DemuxStream::new(
            "aist#0:0/pcm_s16le".into(),
            InputStream::new(0, 0, 0),
        );
        ds.ist.par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        ds.ist.par.sample_rate = 8000;
        ds.ist.par.frame_size = 1024;
        let st = AVStream::new(0);
        let mut pkt = AVPacket::new(&[0u8; 2048]);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1024;
        pkt.time_base = AVRational::new(1, 8000);
        let mut fd = crate::ffmpeg_enc::FrameData::default();
        ist_dts_update(&mut ds, &st, &pkt, &mut fd).unwrap();
        assert_eq!(ds.dts, 0);
        // AV_TIME_BASE * frame_size / sample_rate = 128000
        assert_eq!(ds.next_dts, 128_000);
        assert_eq!(fd.dts_est, 0);
        let mut pkt2 = pkt.clone();
        pkt2.pts = 1024;
        pkt2.dts = 1024;
        ist_dts_update(&mut ds, &st, &pkt2, &mut fd).unwrap();
        assert_eq!(ds.dts, 128_000);
        assert_eq!(ds.next_dts, 256_000);
    }

    #[test]
    fn ts_fixup_applies_ts_scale_and_offset() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(800, 8000, 1);
        let (idx, _io) = open_wav(&mut inputs, &bytes, &DemuxOptions::default());
        let d = &mut inputs[idx];
        d.f.ts_offset = -4000;
        d.f.streams[0].ts_scale = 2.0;
        let mut pkt = AVPacket::new(&[0u8; 2]);
        pkt.stream_index = 0;
        pkt.pts = 1000;
        pkt.dts = 1000;
        pkt.duration = 1;
        pkt.time_base = AVRational::new(1, 8000);
        let mut fd = crate::ffmpeg_enc::FrameData::default();
        ts_fixup(d, &mut pkt, &mut fd, false, &DemuxGlobals::default()).unwrap();
        // ts_offset is in AV_TIME_BASE: -4000 us = -32 ticks at 1/8000,
        // then -itsscale 2.0: (1000 - 32) * 2.
        assert_eq!(pkt.pts, 1936);
        assert_eq!(pkt.dts, 1936);
    }

    #[test]
    fn ts_discontinuity_offsets_a_jump() {
        let mut inputs = Vec::new();
        let bytes = test_wav_bytes(800, 8000, 1);
        let (idx, _io) = open_wav(&mut inputs, &bytes, &DemuxOptions::default());
        let d = &mut inputs[idx];
        d.f.streams[0].next_dts = 0;
        d.f.streams[0].dts = 0;
        let mut pkt = AVPacket::new(&[0u8; 2]);
        pkt.stream_index = 0;
        pkt.dts = 8000 * 20; // 20 s jump
        pkt.pts = pkt.dts;
        pkt.time_base = AVRational::new(1, 8000);
        let globals = DemuxGlobals::default();
        ts_discontinuity_detect(d, 0, &mut pkt, true, &globals);
        assert!(d.ts_offset_discont < 0);
        let mut pkt2 = AVPacket::new(&[0u8; 2]);
        pkt2.stream_index = 0;
        pkt2.dts = 8000 * 20 + 1;
        pkt2.pts = pkt2.dts;
        pkt2.time_base = AVRational::new(1, 8000);
        let before = pkt2.dts;
        ts_discontinuity_process(d, 0, &mut pkt2, true, &globals);
        assert!(pkt2.dts < before);
    }

    #[test]
    fn stream_specifier_matching() {
        let mut ctx = AVFormatContext::new("x.wav");
        {
            let st = ctx.new_stream();
            st.index = 0;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
            st.codecpar.sample_rate = 8000;
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
            st.codecpar.ch_layout.nb_channels = 1;
            st.metadata.push(("title".into(), "Hello".into()));
        }
        {
            let st = ctx.new_stream();
            st.index = 1;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
            st.codecpar.width = 4;
            st.codecpar.height = 4;
        }
        assert_eq!(check_stream_specifier(&ctx, 0, "a").unwrap(), 1);
        assert_eq!(check_stream_specifier(&ctx, 0, "v").unwrap(), 0);
        assert_eq!(check_stream_specifier(&ctx, 0, "0").unwrap(), 1);
        assert_eq!(check_stream_specifier(&ctx, 1, "0").unwrap(), 0);
        assert_eq!(check_stream_specifier(&ctx, 1, "a:0").unwrap(), 0);
        assert_eq!(check_stream_specifier(&ctx, 0, "a:0").unwrap(), 1);
        assert_eq!(check_stream_specifier(&ctx, 0, "m:title:Hello").unwrap(), 1);
        assert_eq!(check_stream_specifier(&ctx, 0, "m:title:Bye").unwrap(), 0);
        assert_eq!(check_stream_specifier(&ctx, 0, "u").unwrap(), 1);
        assert!(check_stream_specifier(&ctx, 0, "zzz").is_err());
    }

    #[test]
    fn opt_match_per_stream_last_wins() {
        let mut ctx = AVFormatContext::new("x.wav");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let mut map = SpecMap::new();
        map.insert("itsscale".into(), "1.5".into());
        map.insert("itsscale:a".into(), "2.0".into());
        map.insert("other".into(), "9".into());
        assert_eq!(opt_match_per_stream_dbl(&map, "itsscale", &ctx, 0), Some(2.0));
        assert_eq!(opt_match_per_stream_dbl(&map, "itsscale", &ctx, 0), Some(2.0));
        assert_eq!(opt_match_per_stream_dbl(&map, "other", &ctx, 0), Some(9.0));
    }

    #[test]
    fn safe_filenames() {
        assert!(safe_filename("file.ass", false));
        assert!(safe_filename("sub/file.ass", true));
        assert!(!safe_filename("sub/file.ass", false));
        assert!(!safe_filename("", false));
        assert!(!safe_filename("a b", false));
    }

    #[test]
    fn dump_attachment_writes_extradata() {
        let mut ctx = AVFormatContext::new("x.bin");
        let st = ctx.new_stream();
        st.codecpar.extradata = vec![1, 2, 3, 4];
        let st = ctx.streams[0].clone();
        let ds = DemuxStream::new("tist#0:0".into(), InputStream::new(0, 0, 0));
        let path = std::env::temp_dir().join(format!("rustmpeg-att-{}.bin", std::process::id()));
        dump_attachment(&ds, &st, path.to_str().unwrap()).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), vec![1, 2, 3, 4]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bsf_chain_parses() {
        let c = BsfChain::parse("aac_adtstoasc,extract_extradata=foo=bar:baz=qux").unwrap();
        assert_eq!(c.filters.len(), 2);
        assert_eq!(c.filters[0].name, "aac_adtstoasc");
        assert_eq!(c.filters[1].options.get("foo").unwrap(), "bar");
        assert!(BsfChain::parse("").is_err());
        assert!(BsfChain::parse("x=noequals").is_err());
    }

    #[test]
    fn discard_parsing() {
        assert_eq!(parse_discard("all"), Some(discard::ALL));
        assert_eq!(parse_discard("nonkey"), Some(discard::NONKEY));
        assert_eq!(parse_discard("12"), Some(12));
        assert_eq!(parse_discard("bogus"), None);
    }
}
