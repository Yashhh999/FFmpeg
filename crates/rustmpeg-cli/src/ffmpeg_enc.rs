//! Port of `fftools/ffmpeg_enc.c` from FFmpeg release/9.1.
//!
//! The C file is built around `AVCodecContext`, the fftools scheduler and
//! encoder worker threads. This CLI is a synchronous, single-threaded
//! pipeline over `AVCodecParameters` + `rustmpeg-codec-core`'s
//! `Encoder` trait, so the port keeps the *function structure and state
//! machine* while mapping the infrastructure:
//!
//! | ffmpeg_enc.c                     | here                                  |
//! |----------------------------------|---------------------------------------|
//! | `AVCodecContext *enc_ctx`          | `Encoder::enc_ctx: AVCodecParameters`  |
//! | `avcodec_alloc_context3`           | `AVCodecParameters::new`              |
//! | `avcodec_open2`                   | `rustmpeg_codec_core::traits::Encoder::open` |
//! | `avcodec_send_frame`/`receive_packet` | same-shaped trait methods          |
//! | `Scheduler *sch`, `sch_enc_send`   | `Encoder::packets` sink (`Vec<AVPacket>`) |
//! | `encoder_thread()` worker         | [`Encoder::encoder_loop`] (synchronous) |
//! | `AVDictionary *encoder_opts`       | `BTreeMap<String, String>` (subset)    |
//! | hw device / hw frames setup       | not applicable (no hwaccel in CLI)     |
//! | `do_subtitle_out()`               | not ported (no subtitle encoder here)  |
//! | `EncStats` format-string parser    | lives in ffmpeg_mux_init.c, out of scope; [`enc_stats_write`] takes built components |
//!
//! Ported literally: `EncoderPriv` bookkeeping (`data_size`,
//! `packets_encoded`, `got_first_packet`, `opened`, `attach_par`),
//! `enc_alloc`/`enc_free`/`enc_realloc`, the parameter-derivation half of
//! `enc_reopen` (audio/video/subtitle branches), `enc_open`,
//! `check_recording_time`, `encode_frame`'s send/receive loop,
//! `frame_encode`, `flush_encoder`, `forced_kf_apply`, `enc_stats_write`
//! and `update_video_stats`.

// The ported fftools API surface is intentionally larger than the current
// binary call sites (upstream keeps the same split between always-present
// helpers and conditionally used ones).
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder as AvEncoder};
use rustmpeg_codecs_image::PngEncoder;
use rustmpeg_codecs_video::RawvideoEncoder;
use rustmpeg_formats_raw::ppm::ppm_mux_packet;
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_ENCODER_NOT_FOUND};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVFrame, AVPacket, AVRational, av_compare_ts, av_err2str, pkt_flag,
};

/// `AV_TIME_BASE_Q` (avutil: `(AVRational){1, AV_TIME_BASE}`).
pub const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

/// `FF_QP2LAMBDA` (ffmpeg.h): qscale -> lambda conversion.
pub const FF_QP2LAMBDA: i32 = 118;

/// `AV_PKT_DATA_NEW_EXTRADATA` (avcodec.h AVPacketSideDataType).
pub const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;
/// `AV_PKT_DATA_QUALITY_STATS` (avcodec.h AVPacketSideDataType).
pub const AV_PKT_DATA_QUALITY_STATS: i32 = 8;

/// `av_get_picture_type_char()` (libavutil/picturetype.c).
pub fn av_get_picture_type_char(pict_type: i32) -> char {
    use rustmpeg_util::frame::picture_type::*;
    match pict_type {
        I => 'I',
        P => 'P',
        B => 'B',
        S => 'S',
        SI => 'i',
        SP => 'p',
        BI => 'b',
        _ => '?',
    }
}

/// `enum EncTimeBase` (ffmpeg.h).
pub const ENC_TIME_BASE_DEMUX: i32 = -1;
pub const ENC_TIME_BASE_FILTER: i32 = -2;

/// `enum forced_keyframes_const` (ffmpeg.h) indices into
/// `KeyframeForceCtx::expr_const_values`.
pub const FKF_N: usize = 0;
pub const FKF_N_FORCED: usize = 1;
pub const FKF_PREV_FORCED_N: usize = 2;
pub const FKF_PREV_FORCED_T: usize = 3;
pub const FKF_T: usize = 4;
pub const FKF_NB: usize = 5;

/// Order matches the `enum forced_keyframes_const` declaration, as used by
/// `av_expr_parse` in ffmpeg_enc.c.
pub const FORCED_KEYFRAMES_CONST_NAMES: [&str; FKF_NB] =
    ["n", "n_forced", "prev_forced_n", "prev_forced_t", "t"];

/// `KF_FORCE_SOURCE` / `KF_FORCE_SCD_METADATA` (ffmpeg.h).
pub const KF_FORCE_SOURCE: i32 = 1;
pub const KF_FORCE_SCD_METADATA: i32 = 3;

/// Subset of `FrameData` (ffmpeg.h) that the synchronous CLI can carry.
/// The C version hangs off `frame->opaque_ref`; here it is stored next to
/// the frame by the filter/encoder layers.
#[derive(Debug, Clone)]
pub struct FrameData {
    /// Demuxer-estimated dts in AV_TIME_BASE_Q, used when the real dts is
    /// missing (`fd->dts_est`; set by ffmpeg_demux's `ist_dts_update`).
    pub dts_est: i64,
    /// Decoder-side time base / pts / frame number (`fd->dec`).
    pub dec_tb: AVRational,
    pub dec_pts: i64,
    pub dec_frame_num: i64,
    /// Frame rate chosen by the filtergraph (`fd->frame_rate_filter`).
    pub frame_rate_filter: AVRational,
    /// `fd->bits_per_raw_sample`.
    pub bits_per_raw_sample: i32,
    /// `fd->reinit_opts`: encoder options for a mid-stream reinit.
    pub reinit_opts: Option<String>,
}

impl Default for FrameData {
    fn default() -> Self {
        Self {
            dts_est: AV_NOPTS_VALUE,
            dec_tb: AVRational::new(0, 1),
            dec_pts: AV_NOPTS_VALUE,
            dec_frame_num: -1,
            frame_rate_filter: AVRational::new(0, 1),
            bits_per_raw_sample: 0,
            reinit_opts: None,
        }
    }
}

/// `EncStatsType` (ffmpeg.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncStatsType {
    Literal = 0,
    FileIdx,
    StreamIdx,
    FrameNum,
    FrameNumIn,
    Timebase,
    TimebaseIn,
    Pts,
    PtsTime,
    PtsIn,
    PtsTimeIn,
    Dts,
    DtsTime,
    SampleNum,
    NbSamples,
    PktSize,
    Bitrate,
    AvgBitrate,
    Keyframe,
}

/// `EncStatsComponent` (ffmpeg.h).
#[derive(Debug, Clone)]
pub struct EncStatsComponent {
    pub type_: EncStatsType,
    pub str_: String,
}

/// `EncStats` (ffmpeg.h): the mutex-guarded `AVIOContext` becomes a plain
/// `String` sink, since the CLI is single-threaded. `path` is the file the
/// sink is flushed to (`AVIOContext *io` in C).
#[derive(Debug, Clone, Default)]
pub struct EncStats {
    pub components: Vec<EncStatsComponent>,
    pub io: String,
    pub path: Option<String>,
}

/// `KeyframeForceCtx` (ffmpeg.h). `AVExpr` is not `Clone` in this port, so
/// neither is the context (C has no copy either; it is heap-allocated).
#[derive(Debug)]
pub struct KeyframeForceCtx {
    pub type_: i32,
    pub ref_pts: i64,
    /// Timestamps of forced keyframes, in `AV_TIME_BASE_Q`.
    pub pts: Vec<i64>,
    pub index: usize,
    pub pexpr: Option<rustmpeg_util::eval::AVExpr>,
    pub expr_const_values: [f64; FKF_NB],
    pub dropped_keyframe: bool,
}

impl Default for KeyframeForceCtx {
    fn default() -> Self {
        Self {
            type_: 0,
            ref_pts: AV_NOPTS_VALUE,
            pts: Vec::new(),
            index: 0,
            pexpr: None,
            expr_const_values: [0.0; FKF_NB],
            dropped_keyframe: false,
        }
    }
}

/// `Encoder` + `EncoderPriv` (ffmpeg_enc.c) folded into one struct, as the
/// Rust CLI has no AVClass/log-parent/thread machinery to keep separate.
pub struct Encoder {
    /// `AVCodecContext` stand-in: parameters the encoder is configured with.
    pub enc_ctx: Option<AVCodecParameters>,
    /// Initial encoder options (`Encoder::encoder_opts`).
    pub encoder_opts: BTreeMap<String, String>,
    /// `Encoder::codec_tag/flags/flags2/global_quality`.
    pub codec_tag: u32,
    pub flags: i32,
    pub flags2: i32,
    pub global_quality: i32,
    /// Number of frames/samples sent to the encoder.
    pub frames_encoded: u64,
    pub samples_encoded: u64,

    // ---- EncoderPriv ----
    pub log_name: String,
    /// Combined size of all packets received from the encoder.
    pub data_size: u64,
    /// Number of packets received from the encoder.
    pub packets_encoded: u64,
    pub got_first_packet: bool,
    pub opened: bool,
    pub attach_par: bool,
    /// `sch_enc_send` sink: packets the encoder produced, in order.
    pub packets: Vec<AVPacket>,
    /// Encoder time base (`enc_ctx->time_base` in C).
    pub time_base: AVRational,
    /// Underlying codec implementation (`AVCodec *` + `AVCodecContext`).
    pub codec: Option<Box<dyn AvEncoder + Send>>,
    /// `AVCodecParameters` attached to the first packet for loopback
    /// consumers (`fd->par_enc`).
    pub par_enc: Option<AVCodecParameters>,
    /// Video stats file (`-vstats_file`); C keeps a global `FILE *`.
    pub vstats_file: Option<std::path::PathBuf>,
    pub vstats_version: i32,
    /// Whether the vstats file was opened (C opens it once with "w").
    pub vstats_initialized: bool,
    /// `-stats_enc_pre` / `-stats_enc_post` sinks.
    pub enc_stats_pre: Option<EncStats>,
    pub enc_stats_post: Option<EncStats>,
}

impl Encoder {
    /// `enc_alloc()`.
    pub fn alloc(codec_id: i32, log_name: &str) -> Result<Self, i32> {
        Ok(Self {
            enc_ctx: Some(AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec_id)),
            encoder_opts: BTreeMap::new(),
            codec_tag: 0,
            flags: 0,
            flags2: 0,
            global_quality: 0,
            frames_encoded: 0,
            samples_encoded: 0,
            log_name: if log_name.is_empty() {
                format!("enc:{}", codec_name(codec_id))
            } else {
                log_name.to_string()
            },
            data_size: 0,
            packets_encoded: 0,
            got_first_packet: false,
            opened: false,
            attach_par: false,
            packets: Vec::new(),
            time_base: AVRational::new(0, 1),
            codec: None,
            par_enc: None,
            vstats_file: None,
            vstats_version: 1,
            vstats_initialized: false,
            enc_stats_pre: None,
            enc_stats_post: None,
        })
    }

    /// `enc_free()`.
    pub fn free(self) {}

    /// `enc_realloc()`: drop the codec context, keep the stats buffer.
    pub fn enc_realloc(&mut self) {
        self.codec = None;
        self.opened = false;
        self.got_first_packet = false;
    }

    /// `apply_enc_options()`: the CLI's option dictionary is applied to the
    /// codec parameters where this crate models the option, otherwise the
    /// option is kept in `encoder_opts` for the codec factory.
    pub fn apply_enc_options(&mut self, opts: &BTreeMap<String, String>) -> Result<(), i32> {
        if let Some(par) = self.enc_ctx.as_mut() {
            if let Some(v) = opts.get("b").or_else(|| opts.get("b:v")) {
                par.bit_rate = v.parse().unwrap_or(par.bit_rate);
            }
            if let Some(v) = opts.get("ar").or_else(|| opts.get("sample_rate")) {
                par.sample_rate = v.parse().unwrap_or(par.sample_rate);
            }
            if let Some(v) = opts.get("ac").or_else(|| opts.get("channels")) {
                let ch: i32 = v.parse().unwrap_or(par.ch_layout.nb_channels);
                par.ch_layout.nb_channels = ch;
            }
            if let Some(v) = opts.get("pix_fmt") {
                if let Some(f) = rustmpeg_util::av_pix_fmt_from_name(v) {
                    par.format = f;
                }
            }
            if let Some(v) = opts.get("sample_fmt") {
                par.format = rustmpeg_util::av_get_sample_fmt(v);
            }
        }
        // The original dictionary stays in `encoder_opts`, like
        // `Encoder::encoder_opts` upstream; `opts` is the working copy.

        Ok(())
    }

    /// `enc_reopen()`: configure the codec context from the first frame and
    /// open the encoder. The hwaccel / side-data / thread-count parts of the
    /// C function have no counterpart here (documented at module level).
    pub fn enc_reopen(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        let mut opts = self.encoder_opts.clone();
        self.apply_enc_options(&opts)?;

        let codec_id = self.enc_ctx.as_ref().map_or(0, |c| c.codec_id);
        let mut enc_ctx = self
            .enc_ctx
            .take()
            .unwrap_or_else(|| AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec_id));

        if let Some(frame) = frame {
            // enc_ctx->time_base = frame->time_base (audio/video)
            if enc_ctx.codec_type == AVMEDIA_TYPE_AUDIO || enc_ctx.codec_type == AVMEDIA_TYPE_VIDEO
            {
                self.time_base = frame.time_base;
            }

            match enc_ctx.codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    // av_assert0(frame->format != AV_SAMPLE_FMT_NONE && ...)
                    if frame.format < 0 || frame.sample_rate <= 0 || frame.channels <= 0 {
                        self.enc_ctx = Some(enc_ctx);
                        return Err(AVERROR_BUG);
                    }
                    enc_ctx.format = frame.format;
                    enc_ctx.sample_rate = frame.sample_rate;
                    if enc_ctx.frame_size == 0 {
                        enc_ctx.frame_size = frame.nb_samples;
                    }
                    enc_ctx.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
                        mask: frame.channel_layout,
                        nb_channels: frame.channels,
                    };
                    // FFMIN(fd->bits_per_raw_sample, bytes << 3); FrameData is
                    // not carried by the local decoder, so use the codec depth.
                    enc_ctx.bits_per_raw_sample =
                        rustmpeg_util::av_get_bytes_per_sample(enc_ctx.format) << 3;
                }
                AVMEDIA_TYPE_VIDEO => {
                    if frame.format < 0 || frame.width <= 0 || frame.height <= 0 {
                        self.enc_ctx = Some(enc_ctx);
                        return Err(AVERROR_BUG);
                    }
                    enc_ctx.width = frame.width;
                    enc_ctx.height = frame.height;
                    enc_ctx.sample_aspect_ratio = frame.sample_aspect_ratio;
                    enc_ctx.format = frame.format;
                    enc_ctx.color_range = frame.color_range;
                    enc_ctx.color_primaries = frame.color_primaries;
                    enc_ctx.color_trc = frame.color_trc;
                    enc_ctx.color_space = frame.colorspace;
                    enc_ctx.chroma_location = frame.chroma_location;
                    // field_order: progressive unless the frame is interlaced.
                    enc_ctx.field_order = rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE;
                }
                AVMEDIA_TYPE_SUBTITLE => {
                    self.time_base = AV_TIME_BASE_Q;
                    if enc_ctx.width == 0 {
                        enc_ctx.width = frame.width;
                        enc_ctx.height = frame.height;
                    }
                }
                _ => {
                    self.enc_ctx = Some(enc_ctx);
                    return Err(AVERROR_BUG);
                }
            }
        }

        if self.codec_tag != 0 {
            enc_ctx.codec_tag = self.codec_tag;
        }

        let mut codec = encoder_for_codec(enc_ctx.codec_id)?;
        codec.open(&enc_ctx)?;
        self.enc_ctx = Some(enc_ctx);
        self.codec = Some(codec);
        self.opened = true;
        Ok(())
    }

    /// `enc_open()`: open the encoder on the first frame; returns the
    /// encoder frame size (`of_stream_init` is the caller's job).
    pub fn enc_open(&mut self, frame: Option<&AVFrame>) -> Result<i32, i32> {
        if self.opened {
            return Ok(0);
        }
        self.enc_reopen(frame)?;
        Ok(self.enc_ctx.as_ref().map_or(0, |c| c.frame_size))
    }

    /// `check_recording_time()`: false once `ts` is past `-t`.
    pub fn check_recording_time(
        &self,
        ts: i64,
        tb: AVRational,
        recording_time: Option<i64>,
    ) -> bool {
        match recording_time {
            Some(rt) if rt != i64::MAX => av_compare_ts(ts, tb, rt, AV_TIME_BASE_Q) < 0,
            _ => true,
        }
    }

    /// `encode_frame()`: send one frame (or NULL to flush), then drain all
    /// packets the encoder produces into the `sch_enc_send` sink.
    pub fn encode_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if let Some(frame) = frame {
            if let Some(stats) = self.enc_stats_pre.as_mut() {
                enc_stats_write(
                    stats,
                    Some(frame),
                    None,
                    None,
                    self.frames_encoded,
                    self.samples_encoded,
                    self.data_size,
                );
            }
            self.frames_encoded += 1;
            self.samples_encoded += frame.nb_samples.max(0) as u64;
        }

        // Take the codec out so packet bookkeeping on `self` can run while the
        // codec borrow is alive (the C version has no such constraint).
        let mut codec = self.codec.take().ok_or(AVERROR_BUG)?;
        let ret = codec.send_frame(frame);
        if ret.is_err() && !(ret == Err(AVERROR_EOF) && frame.is_none()) {
            self.codec = Some(codec);
            return Err(ret.unwrap_err());
        }

        let mut encoded: Vec<AVPacket> = Vec::new();
        let mut outcome = Ok(());
        loop {
            match codec.receive_packet() {
                Ok(pkt) => encoded.push(pkt),
                Err(e) if e == AVERROR_EAGAIN => {
                    // should never happen during flushing
                    debug_assert!(frame.is_some());
                    break;
                }
                Err(e) if e == AVERROR_EOF => {
                    outcome = Err(AVERROR_EOF);
                    break;
                }
                Err(e) => {
                    outcome = Err(e);
                    break;
                }
            }
        }
        self.codec = Some(codec);

        for mut pkt in encoded {
            pkt.time_base = self.time_base;

            // attach extradata to the first packet after a reinit
            if !self.got_first_packet && self.packets_encoded > 0 {
                if let Some(par) = &self.enc_ctx {
                    if !par.extradata.is_empty() {
                        pkt.side_data
                            .push((AV_PKT_DATA_NEW_EXTRADATA, par.extradata.clone()));
                        self.got_first_packet = true;
                    }
                }
            }
            // attach stream parameters to the first packet if requested
            if self.packets_encoded == 0 {
                if self.attach_par {
                    self.par_enc = self.enc_ctx.clone();
                }
                self.got_first_packet = true;
            }

            pkt.flags |= pkt_flag::TRUSTED;

            if self
                .enc_ctx
                .as_ref()
                .is_some_and(|c| c.codec_type == AVMEDIA_TYPE_VIDEO)
            {
                self.update_video_stats(&pkt)?;
            }

            if let Some(stats) = self.enc_stats_post.as_mut() {
                let pkt2 = pkt.clone();
                enc_stats_write(
                    stats,
                    None,
                    Some(&pkt2),
                    None,
                    self.packets_encoded,
                    self.samples_encoded,
                    self.data_size,
                );
            }

            self.data_size += pkt.size() as u64;
            self.packets_encoded += 1;
            self.packets.push(pkt);
        }
        outcome
    }

    /// `frame_encode()`: recording-time check, keyframe forcing and the
    /// audio parameter-change guard before `encode_frame`.
    pub fn frame_encode(
        &mut self,
        frame: Option<&mut AVFrame>,
        kf: &mut KeyframeForceCtx,
        recording_time: Option<i64>,
    ) -> Result<(), i32> {
        match frame {
            Some(f) => {
                if !self.check_recording_time(f.pts, f.time_base, recording_time) {
                    return Err(AVERROR_EOF);
                }
                if self
                    .enc_ctx
                    .as_ref()
                    .is_some_and(|c| c.codec_type == AVMEDIA_TYPE_VIDEO)
                {
                    f.quality = self.global_quality;
                    f.pict_type = self.forced_kf_apply(kf, f);
                }
                let local = f.clone();
                self.encode_frame(Some(&local))
            }
            None => self.encode_frame(None),
        }
    }

    /// `forced_kf_apply()`: returns `AV_PICTURE_TYPE_I` when a keyframe is
    /// forced, else `AV_PICTURE_TYPE_NONE`.
    pub fn forced_kf_apply(&mut self, kf: &mut KeyframeForceCtx, frame: &AVFrame) -> i32 {
        use rustmpeg_util::frame::picture_type;

        if kf.ref_pts == AV_NOPTS_VALUE {
            kf.ref_pts = frame.pts;
        }

        let pts_time = (frame.pts - kf.ref_pts) as f64 * av_q2d(frame.time_base);

        if kf.index < kf.pts.len()
            && av_compare_ts(frame.pts, frame.time_base, kf.pts[kf.index], AV_TIME_BASE_Q) >= 0
        {
            kf.index += 1;
            return picture_type::I;
        } else if let Some(expr) = kf.pexpr.as_mut() {
            kf.expr_const_values[FKF_T] = pts_time;
            let res = expr.eval(&kf.expr_const_values);
            kf.expr_const_values[FKF_N] += 1.0;
            if res != 0.0 {
                kf.expr_const_values[FKF_PREV_FORCED_N] = kf.expr_const_values[FKF_N] - 1.0;
                kf.expr_const_values[FKF_PREV_FORCED_T] = kf.expr_const_values[FKF_T];
                kf.expr_const_values[FKF_N_FORCED] += 1.0;
                return picture_type::I;
            }
        } else if kf.type_ == KF_FORCE_SOURCE && (frame.flags & rustmpeg_util::frame_flag::KEY) != 0
        {
            return picture_type::I;
        } else if kf.type_ == KF_FORCE_SCD_METADATA {
            let has_scd = frame
                .metadata
                .as_ref()
                .is_some_and(|m| m.get("lavfi.scd.time", None, 0).is_some());
            if has_scd {
                return picture_type::I;
            }
        }

        picture_type::NONE
    }

    /// `flush_encoder()`.
    pub fn flush_encoder(&mut self) -> Result<(), i32> {
        let ret = self.encode_frame(None);
        if let Err(e) = ret {
            if e != AVERROR_EOF {
                eprintln!("Error flushing encoder: {}", av_err2str(e));
            }
        }
        // EOF is normal termination for a flush
        match ret {
            Ok(()) | Err(AVERROR_EOF) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// `encoder_thread()` mapped to a synchronous loop: consume frames,
    /// (re)open on the first one, encode, and flush at the end.
    pub fn encoder_loop<'a>(
        &mut self,
        frames: impl Iterator<Item = &'a AVFrame>,
        kf: &mut KeyframeForceCtx,
        recording_time: Option<i64>,
    ) -> Result<(), i32> {
        let mut ret = Ok(());
        for frame in frames {
            if !self.opened {
                self.enc_open(Some(frame))?;
            }
            let mut f = frame.clone();
            ret = self.frame_encode(Some(&mut f), kf, recording_time);
            if let Err(e) = ret {
                if e == AVERROR_EOF {
                    return Ok(());
                }
                return Err(e);
            }
        }
        if ret.is_ok() {
            ret = self.flush_encoder();
        }
        ret
    }

    /// `update_video_stats()`: vstats line for the packet. The quality /
    /// PSNR side data is not modelled by `AVPacket` here, so those fields
    /// use the upstream defaults (`quality = -1`, `psnr = -1`).
    pub fn update_video_stats(&mut self, pkt: &AVPacket) -> Result<(), i32> {
        let Some(path) = self.vstats_file.clone() else {
            return Ok(());
        };
        let enc = self.enc_ctx.as_ref().ok_or(AVERROR_BUG)?;
        let frame_number = self.packets_encoded as i64;
        let quality: i32 = -1;
        let pict_type = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_QUALITY_STATS)
            .map_or(rustmpeg_util::frame::picture_type::NONE, |(_, d)| {
                d.first().copied().unwrap_or(0) as i32
            });
        let psnr_val: f64 = -1.0;

        let mut line = String::new();
        if self.vstats_version <= 1 {
            let _ = write!(
                line,
                "frame= {:5} q= {:2.1} ",
                frame_number,
                f64::from(quality) / f64::from(FF_QP2LAMBDA)
            );
        } else {
            let _ = write!(
                line,
                "out= {:2} st= {:2} frame= {:5} q= {:2.1} ",
                0,
                0,
                frame_number,
                f64::from(quality) / f64::from(FF_QP2LAMBDA)
            );
        }
        if psnr_val >= 0.0 {
            let _ = write!(line, "PSNR= {psnr_val:6.2} ");
        }
        let _ = write!(line, "f_size= {:6} ", pkt.size());
        // compute pts value
        let mut ti1 = pkt.dts as f64 * av_q2d(pkt.time_base);
        if ti1 < 0.01 {
            ti1 = 0.01;
        }
        let bitrate = (pkt.size() as f64 * 8.0) / av_q2d(self.time_base) / 1000.0;
        let avg_bitrate = (self.data_size as f64 * 8.0) / ti1 / 1000.0;
        let _ = write!(
            line,
            "s_size= {:8.0}KiB time= {:0.3} br= {:7.1}kbits/s avg_br= {:7.1}kbits/s ",
            self.data_size as f64 / 1024.0,
            ti1,
            bitrate,
            avg_bitrate
        );
        let _ = writeln!(line, "type= {}", picture_type_char(pict_type));

        if enc.codec_type != AVMEDIA_TYPE_VIDEO {
            return Ok(());
        }
        use std::io::Write as _;
        let mut open = std::fs::OpenOptions::new();
        open.create(true).write(true);
        if self.vstats_initialized {
            open.append(true);
        } else {
            open.truncate(true);
        }
        let mut f = open
            .open(path)
            .map_err(|e| rustmpeg_util::error::averror(e.raw_os_error().unwrap_or(5)))?;
        self.vstats_initialized = true;
        f.write_all(line.as_bytes())
            .map_err(|e| rustmpeg_util::error::averror(e.raw_os_error().unwrap_or(5)))?;
        Ok(())
    }

    /// `enc_loopback()`: mark the encoder so its parameters ride along with
    /// the first packet.
    pub fn enc_loopback(&mut self) {
        self.attach_par = true;
    }
}

/// `enc_stats_write()`: append one stats line to `es.io` for either a frame
/// or a packet. The C function reads `fd` from `frame->opaque_ref`; here the
/// caller passes the [`FrameData`] explicitly (None when not carried).
pub fn enc_stats_write(
    es: &mut EncStats,
    frame: Option<&AVFrame>,
    pkt: Option<&AVPacket>,
    fd: Option<&FrameData>,
    frame_num: u64,
    samples_encoded: u64,
    data_size: u64,
) {
    let tb = frame.map_or_else(
        || pkt.map_or(AVRational::new(0, 1), |p| p.time_base),
        |f| f.time_base,
    );
    let pts = frame.map_or_else(|| pkt.map_or(AV_NOPTS_VALUE, |p| p.pts), |f| f.pts);

    let mut tbi = AVRational::new(0, 1);
    let mut ptsi = i64::MAX;
    if let Some(fd) = fd {
        tbi = fd.dec_tb;
        ptsi = fd.dec_pts;
    }

    let mut line = String::new();

    for c in &es.components {
        match c.type_ {
            EncStatsType::Literal => {
                line.push_str(&c.str_);
                continue;
            }
            EncStatsType::FileIdx => {
                let _ = write!(line, "{}", 0);
                continue;
            }
            EncStatsType::StreamIdx => {
                let _ = write!(line, "{}", 0);
                continue;
            }
            EncStatsType::Timebase => {
                let _ = write!(line, "{}/{}", tb.num, tb.den);
                continue;
            }
            EncStatsType::TimebaseIn => {
                let _ = write!(line, "{}/{}", tbi.num, tbi.den);
                continue;
            }
            EncStatsType::Pts => {
                let _ = write!(line, "{pts}");
                continue;
            }
            EncStatsType::PtsIn => {
                let _ = write!(line, "{ptsi}");
                continue;
            }
            EncStatsType::PtsTime => {
                let _ = write!(line, "{}", pts as f64 * av_q2d(tb));
                continue;
            }
            EncStatsType::PtsTimeIn => {
                let _ = write!(
                    line,
                    "{}",
                    if ptsi == i64::MAX {
                        f64::INFINITY
                    } else {
                        ptsi as f64 * av_q2d(tbi)
                    }
                );
                continue;
            }
            EncStatsType::FrameNum => {
                let _ = write!(line, "{frame_num}");
                continue;
            }
            EncStatsType::FrameNumIn => {
                let _ = write!(line, "{}", fd.map_or(-1, |d| d.dec_frame_num));
                continue;
            }
            _ => {}
        }

        if let Some(frame) = frame {
            match c.type_ {
                EncStatsType::SampleNum => {
                    let _ = write!(line, "{samples_encoded}");
                    continue;
                }
                EncStatsType::NbSamples => {
                    let _ = write!(line, "{}", frame.nb_samples);
                    continue;
                }
                _ => {}
            }
        } else if let Some(pkt) = pkt {
            match c.type_ {
                EncStatsType::Dts => {
                    let _ = write!(line, "{}", pkt.dts);
                    continue;
                }
                EncStatsType::DtsTime => {
                    let _ = write!(line, "{}", pkt.dts as f64 * av_q2d(tb));
                    continue;
                }
                EncStatsType::PktSize => {
                    let _ = write!(line, "{}", pkt.size());
                    continue;
                }
                EncStatsType::Keyframe => {
                    line.push(if pkt.flags & pkt_flag::KEY != 0 { 'K' } else { 'N' });
                    continue;
                }
                EncStatsType::Bitrate => {
                    let duration = (pkt.duration.max(1) as f64) * av_q2d(tb);
                    let _ = write!(line, "{}", 8.0 * pkt.size() as f64 / duration);
                    continue;
                }
                EncStatsType::AvgBitrate => {
                    let duration = pkt.dts as f64 * av_q2d(tb);
                    let _ = write!(
                        line,
                        "{}",
                        if duration > 0.0 {
                            8.0 * data_size as f64 / duration
                        } else {
                            -1.0
                        }
                    );
                    continue;
                }
                _ => {}
            }
        }
    }
    line.push('\n');
    es.io.push_str(&line);
}

fn picture_type_char(t: i32) -> char {
    av_get_picture_type_char(t)
}

fn av_q2d(q: AVRational) -> f64 {
    q.q2d()
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_RAWVIDEO => "rawvideo",
        AV_CODEC_ID_PNG => "png",
        AV_CODEC_ID_PPM => "ppm",
        _ => "unknown",
    }
}

/// `avcodec_find_encoder()` for the codecs this CLI links.
pub fn encoder_for_codec(codec_id: i32) -> Result<Box<dyn AvEncoder + Send>, i32> {
    match codec_id {
        AV_CODEC_ID_RAWVIDEO => Ok(Box::new(RawvideoEncoder::new())),
        AV_CODEC_ID_PNG => Ok(Box::new(PngEncoder::new())),
        AV_CODEC_ID_PPM => Ok(Box::new(PpmEncoder::new())),
        _ => Err(AVERROR_ENCODER_NOT_FOUND),
    }
}

/// `AVCodec` for ppm: the CLI's PPM writer is the raw muxer helper, wrapped
/// in the `Encoder` trait so `ffmpeg_enc.c`'s send/receive flow drives it.
pub struct PpmEncoder {
    par: Option<AVCodecParameters>,
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
}

impl PpmEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            queue: std::collections::VecDeque::new(),
            flushed: false,
        }
    }
}

impl Default for PpmEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AvEncoder for PpmEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                let data = ppm_mux_packet(f);
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.duration;
                pkt.time_base = f.time_base;
                pkt.flags = pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PPM
    }

    fn name(&self) -> &'static str {
        "ppm"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;

    fn yuv_frame() -> AVFrame {
        let mut f = AVFrame::new();
        f.width = 16;
        f.height = 8;
        f.format = AV_PIX_FMT_YUV420P;
        f.time_base = AVRational::new(1, 10);
        f.pts = 0;
        let y = vec![128u8; 16 * 8];
        let c = vec![128u8; 8 * 4];
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&y));
        f.buf[1] = Some(rustmpeg_util::AVBuffer::from_bytes(&c));
        f.buf[2] = Some(rustmpeg_util::AVBuffer::from_bytes(&c));
        f.linesize[0] = 16;
        f.linesize[1] = 8;
        f.linesize[2] = 8;
        f
    }

    #[test]
    fn enc_open_derives_video_params() {
        let mut e = Encoder::alloc(AV_CODEC_ID_RAWVIDEO, "enc:rawvideo").unwrap();
        let f = yuv_frame();
        assert_eq!(e.enc_open(Some(&f)).unwrap(), 0);
        let par = e.enc_ctx.as_ref().unwrap();
        assert_eq!(
            (par.width, par.height, par.format),
            (16, 8, AV_PIX_FMT_YUV420P)
        );
        assert_eq!(e.time_base, AVRational::new(1, 10));
        assert!(e.opened);
        // second open is a no-op
        assert_eq!(e.enc_open(Some(&f)).unwrap(), 0);
    }

    #[test]
    fn rawvideo_encode_and_flush() {
        let mut e = Encoder::alloc(AV_CODEC_ID_RAWVIDEO, "enc:rawvideo").unwrap();
        let mut kf = KeyframeForceCtx::default();
        let frames = vec![yuv_frame(), yuv_frame()];
        e.encoder_loop(frames.iter(), &mut kf, None).unwrap();
        assert_eq!(e.packets.len(), 2);
        assert_eq!(e.packets[0].size(), 16 * 8 + 8 * 4 * 2);
        assert_eq!(e.packets_encoded, 2);
        assert_eq!(e.frames_encoded, 2);
    }

    #[test]
    fn recording_time_stops_at_limit() {
        let mut e = Encoder::alloc(AV_CODEC_ID_RAWVIDEO, "enc:rawvideo").unwrap();
        assert!(e.check_recording_time(0, AVRational::new(1, 10), None));
        // 0.5s limit: frame at pts 5 (0.5s) is at the boundary -> rejected
        assert!(!e.check_recording_time(5, AVRational::new(1, 10), Some(500_000)));
        assert!(e.check_recording_time(4, AVRational::new(1, 10), Some(500_000)));
    }

    #[test]
    fn forced_kf_expression() {
        let mut e = Encoder::alloc(AV_CODEC_ID_RAWVIDEO, "enc:rawvideo").unwrap();
        let mut kf = KeyframeForceCtx::default();
        kf.pexpr = Some(
            rustmpeg_util::eval::AVExpr::parse("gt(n,1)", &FORCED_KEYFRAMES_CONST_NAMES).unwrap(),
        );
        let mut f = yuv_frame();
        f.pts = 0;
        assert_eq!(
            e.forced_kf_apply(&mut kf, &f),
            rustmpeg_util::frame::picture_type::NONE
        );
        f.pts = 1;
        assert_eq!(
            e.forced_kf_apply(&mut kf, &f),
            rustmpeg_util::frame::picture_type::NONE
        );
        f.pts = 2;
        assert_eq!(
            e.forced_kf_apply(&mut kf, &f),
            rustmpeg_util::frame::picture_type::I
        );
    }

    #[test]
    fn enc_stats_literal_and_pts() {
        let mut es = EncStats::default();
        es.components.push(EncStatsComponent {
            type_: EncStatsType::Literal,
            str_: "pts=".into(),
        });
        es.components.push(EncStatsComponent {
            type_: EncStatsType::Pts,
            str_: String::new(),
        });
        let f = yuv_frame();
        enc_stats_write(&mut es, Some(&f), None, None, 0, 0, 0);
        assert_eq!(es.io, "pts=0\n");
    }

    #[test]
    fn ppm_encoder_wraps_mux_helper() {
        let mut e = Encoder::alloc(AV_CODEC_ID_PPM, "enc:ppm").unwrap();
        let mut f = yuv_frame();
        f.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24;
        f.width = 2;
        f.height = 1;
        f.linesize[0] = 6;
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&[1, 2, 3, 4, 5, 6]));
        let mut kf = KeyframeForceCtx::default();
        e.encoder_loop(std::iter::once(&f), &mut kf, None).unwrap();
        assert_eq!(e.packets.len(), 1);
        assert_eq!(&e.packets[0].data()[..11], b"P6\n2 1\n255\n");
    }
}
