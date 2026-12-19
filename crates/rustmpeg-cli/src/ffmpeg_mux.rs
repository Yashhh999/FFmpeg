//! Port of `fftools/ffmpeg_mux.c` from FFmpeg release/9.1.
//!
//! The C file owns the muxer thread: it receives packets from the
//! scheduler, applies output bitstream filters, feeds the muxing sync queue
//! and writes the result through `av_interleaved_write_frame()`, then writes
//! the trailer and the final statistics. The Rust CLI is synchronous and
//! muxes into an in-memory AVIO, so the thread becomes a queue drain and the
//! scheduler calls become plain queue operations:
//!
//! | ffmpeg_mux.c                          | here                                        |
//! |---------------------------------------|---------------------------------------------|
//! | `AVFormatContext *fc`                 | [`Muxer::fc`] (`rustmpeg-format-core`)      |
//! | `AVIOContext *pb`                     | [`Muxer::pb`] (`MemoryIo`)                  |
//! | `AVOutputFormat *oformat`             | [`Muxer::mux`] (`Box<dyn OutputFormat>`)    |
//! | `av_interleaved_write_frame()`        | `OutputFormat::write_packet()`              |
//! | `avformat_write_header()`             | `OutputFormat::write_header()`              |
//! | `av_write_trailer()`                  | `OutputFormat::write_trailer()`             |
//! | `muxer_thread()`, `sch_mux_receive()`  | [`muxer_thread`] draining [`MuxQueue`]      |
//! | `AVBSFContext *bsf_ctx`               | `MuxStream::bsf_ctx` (parsed, not executed) |
//! | `sync_queue` `sq_send`/`sq_receive`   | [`sq_send`]/[`sq_receive`] over `SyncQueue` |
//! | `sch_mux_sub_heartbeat()`             | `Muxer::sub_heartbeats` push                |
//! | `av_dump_format()`                    | `ffmpeg_demux::dump_format()`               |
//! | `avio_closep()`                       | RAII drop of `MemoryIo`                     |
//! | `mux_from_of()`                       | identity: [`Muxer`] embeds `OutputFile`      |
//!
//! Ported literally: `filesize`, `mux_fixup_ts`, `write_packet`,
//! `sync_queue_process`, `mux_packet_filter`, the `muxer_thread` loop,
//! `of_streamcopy`, `mux_check_init`, `check_written`, `mux_final_stats`,
//! `of_write_trailer`, `of_filesize`, `print_sdp`'s control flow.
//!
//! ## Documented limits
//!
//! * `of_stream_init()` and `bsf_init()` already live in
//!   `ffmpeg_mux_init` (the BSF runtime is not linked into this CLI), so
//!   they are not duplicated here. A configured `bsf_ctx` chain is carried
//!   but not executed: packets pass through unchanged.
//! * `mux_log_debug_ts()` latency probes need `FrameData::wallclock`, which
//!   the local `FrameData` does not carry; `latency(N/A)` is logged.
//! * `ost_free()`/`of_free()`/`fc_close()` are memory management; Rust's
//!   ownership replaces them. [`of_free`] keeps the observable reset.
//! * `print_sdp()` needs an RTP muxer and `av_sdp_create()`, neither of
//!   which this CLI links; the no-RTP error path is ported.
//! * `AVFMT_TS_NONSTRICT` is false for every muxer in the local model.

// The ported fftools API surface is intentionally larger than the current
// binary call sites (upstream keeps the same split between always-present
// helpers and conditionally used ones).
#![allow(dead_code)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, av_clip64, av_err2str, av_rescale_delta,
    av_rescale_q, averror, pkt_flag,
};

use crate::ffmpeg_demux::{AV_TIME_BASE_Q, DemuxGlobals, err_merge};
use crate::ffmpeg_enc::{EncStats, FrameData, enc_stats_write};
use crate::ffmpeg_mux_init::{INT64_MAX, MuxStream, Muxer, OutputFile, OutputStream, SyncQueue};

pub const AVERROR_EAGAIN: i32 = averror(11);
pub const AVERROR_EINVAL: i32 = averror(22);
pub const AVERROR_ENOMEM: i32 = averror(12);

/// `ABORT_ON_FLAG_*` (ffmpeg.h).
pub const ABORT_ON_FLAG_EMPTY_OUTPUT: u32 = 1 << 0;
pub const ABORT_ON_FLAG_EMPTY_OUTPUT_STREAM: u32 = 1 << 1;

/// `AV_CODEC_FLAG_PASS1` / `AV_CODEC_FLAG_PASS2` (avcodec.h) used by
/// `check_written()`.
const AV_CODEC_FLAG_PASS1: i32 = 1 << 9;
const AV_CODEC_FLAG_PASS2: i32 = 1 << 10;

/// `MuxThreadContext` (ffmpeg_mux.c): scratch packets owned by the thread.
#[derive(Debug, Default)]
pub struct MuxThreadContext {
    pub pkt: Option<AVPacket>,
    pub fix_sub_duration_pkt: Option<AVPacket>,
}

impl MuxThreadContext {
    /// `mux_thread_init()`.
    pub fn init(&mut self) -> i32 {
        *self = Self {
            pkt: Some(AVPacket::default()),
            fix_sub_duration_pkt: Some(AVPacket::default()),
        };
        0
    }

    /// `mux_thread_uninit()`.
    pub fn uninit(&mut self) {
        *self = Self::default();
    }
}

/// One packet travelling from the scheduler stand-in to the mux thread.
#[derive(Debug, Clone)]
pub struct MuxPacket {
    /// Scheduler stream index (`sch_mux_receive()` writes it into
    /// `pkt->stream_index`).
    pub sch_stream_idx: usize,
    pub pkt: AVPacket,
    /// `pkt->opaque_ref` FrameData, carried explicitly by the local model.
    pub fd: FrameData,
}

/// Messages understood by the mux thread.
#[derive(Debug)]
pub enum MuxMsg {
    Packet(MuxPacket),
    /// `sch_mux_receive_finish()`: the stream will produce no more packets.
    Finish(usize),
}

/// Scheduler-to-muxer channel stand-in.
#[derive(Debug, Default)]
pub struct MuxQueue {
    msgs: VecDeque<MuxMsg>,
    pub eof: bool,
    pub finished_streams: Vec<bool>,
}

impl MuxQueue {
    #[must_use]
    pub fn new(nb_streams: usize) -> Self {
        Self {
            msgs: VecDeque::new(),
            eof: false,
            finished_streams: vec![false; nb_streams],
        }
    }

    /// `sch_mux_send()` for one packet.
    pub fn push_packet(&mut self, sch_stream_idx: usize, mut pkt: AVPacket, fd: FrameData) {
        pkt.stream_index = sch_stream_idx as i32;
        self.msgs.push_back(MuxMsg::Packet(MuxPacket {
            sch_stream_idx,
            pkt,
            fd,
        }));
    }

    /// `sch_mux_receive_finish()` queued in order.
    pub fn finish_stream(&mut self, sch_stream_idx: usize) {
        self.msgs.push_back(MuxMsg::Finish(sch_stream_idx));
    }

    /// All upstream work is done; the mux thread may drain and exit.
    pub fn set_eof(&mut self) {
        self.eof = true;
    }

    #[must_use]
    pub fn is_done(&self) -> bool {
        self.eof && self.msgs.is_empty()
    }

    /// `sch_mux_receive()`: next packet for a still-active stream, or None
    /// when everything was consumed.
    pub fn receive(&mut self) -> Option<MuxPacket> {
        loop {
            match self.msgs.pop_front()? {
                MuxMsg::Packet(p) => {
                    if self
                        .finished_streams
                        .get(p.sch_stream_idx)
                        .copied()
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    return Some(p);
                }
                MuxMsg::Finish(i) => {
                    if let Some(f) = self.finished_streams.get_mut(i) {
                        *f = true;
                    }
                }
            }
        }
    }

    /// `sch_mux_receive_finish()` from the mux thread.
    pub fn receive_finish(&mut self, sch_stream_idx: usize) {
        if let Some(f) = self.finished_streams.get_mut(sch_stream_idx) {
            *f = true;
        }
    }
}

/// `filesize()`: prefer `avio_size()`, fall back to `avio_tell()` for
/// non-seekable output.
pub fn filesize(pb: Option<&mut MemoryIo>) -> i64 {
    let Some(pb) = pb else {
        return -1;
    };
    let ret = AvioRead::avio_size(pb);
    if ret <= 0 {
        AvioRead::avio_tell(pb)
    } else {
        ret
    }
}

/// `av_ts2str()` (libavutil/timestamp.h).
#[must_use]
pub fn av_ts2str(ts: i64) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        ts.to_string()
    }
}

/// `%g` formatting (used by `av_ts2timestr()` and the report's speed
/// field). Rust has no `%g`; this follows C's rule: round to `precision`
/// significant digits, use `%e` when the exponent is < -4 or >= precision,
/// strip trailing zeros.
#[must_use]
pub fn format_g(val: f64, precision: usize) -> String {
    let precision = precision.max(1);
    if val.is_nan() {
        return "nan".to_string();
    }
    if val.is_infinite() {
        return if val > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    if val == 0.0 {
        return "0".to_string();
    }
    let mut exp10 = val.abs().log10().floor() as i32;
    // Rounding may bump the exponent (9.99 -> 10 with precision 2).
    let scaled = val.abs() / 10f64.powi(exp10);
    if (scaled * 10f64.powi(precision as i32 - 1)).round() >= 10f64.powi(precision as i32) {
        exp10 += 1;
    }
    let strip = |mut s: String| {
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    };
    if exp10 < -4 || exp10 >= precision as i32 {
        let mant = strip(format!("{:.*}", precision - 1, val / 10f64.powi(exp10)));
        format!(
            "{}e{}{:02}",
            mant,
            if exp10 < 0 { '-' } else { '+' },
            exp10.abs()
        )
    } else {
        let dec = (precision as i32 - 1 - exp10).max(0) as usize;
        strip(format!("{:.*}", dec, val))
    }
}

/// `av_ts2timestr()`: timestamp as seconds in the given time base.
#[must_use]
pub fn av_ts2timestr(ts: i64, tb: AVRational) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        format_g(tb.q2d() * ts as f64, 6)
    }
}

/// `mux_log_debug_ts()` with `-debug_ts`: latency probes are not carried by
/// the local [`FrameData`], so the latency field is always `N/A`.
fn mux_log_debug_ts(ost: &OutputStream, pkt: &AVPacket, st_tb: AVRational) {
    eprintln!(
        "muxer <- pts:{} pts_time:{} dts:{} dts_time:{} duration:{} duration_time:{} size:{} latency(N/A)",
        av_ts2str(pkt.pts),
        av_ts2timestr(pkt.pts, st_tb),
        av_ts2str(pkt.dts),
        av_ts2timestr(pkt.dts, st_tb),
        av_ts2str(pkt.duration),
        av_ts2timestr(pkt.duration, st_tb),
        pkt.size()
    );
    let _ = ost;
}

/// `av_packet_rescale_ts()` (libavcodec/packet.c).
pub fn av_packet_rescale_ts(pkt: &mut AVPacket, tb_src: AVRational, tb_dst: AVRational) {
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts = av_rescale_q(pkt.pts, tb_src, tb_dst);
    }
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = av_rescale_q(pkt.dts, tb_src, tb_dst);
    }
    if pkt.duration != 0 {
        pkt.duration = av_rescale_q(pkt.duration, tb_src, tb_dst);
    }
    pkt.time_base = tb_dst;
}

/// `av_get_audio_frame_duration2()` subset for the codecs this CLI links:
/// exact-bits codecs (PCM) compute samples from the payload size, otherwise
/// `frame_size` / `block_align` are used. Codec-specific special cases
/// (AMR, GSM, MPEG audio, Opus, Vorbis, ...) live in libavcodec and are not
/// reproduced here.
pub fn av_get_audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    if par.codec_type != AVMEDIA_TYPE_AUDIO {
        return 0;
    }
    let bits = rustmpeg_codec_core::avcodec::av_get_bits_per_sample(par.codec_id);
    if bits > 0 && par.ch_layout.nb_channels > 0 {
        return frame_bytes / (par.ch_layout.nb_channels * bits / 8);
    }
    if par.frame_size > 0 {
        return par.frame_size;
    }
    if par.block_align > 0 {
        return frame_bytes / par.block_align;
    }
    0
}

/// `mux_fixup_ts()`: rescale timestamps to the output stream time base and
/// enforce monotonic DTS.
pub fn mux_fixup_ts(
    mux: &mut Muxer,
    ost_idx: usize,
    pkt: &mut AVPacket,
    globals: &DemuxGlobals,
) -> i32 {
    let st_idx = mux.of.streams[ost_idx].ost.st;
    let type_ = mux.of.streams[ost_idx].ost.type_;
    let has_enc = mux.of.streams[ost_idx].ost.enc.is_some();
    let notimestamps = mux.format_flags.notimestamps;
    let ts_nonstrict = mux.format_flags.ts_nonstrict;

    let st_tb = mux.fc.streams[st_idx].time_base;

    // rescale timestamps to the stream timebase
    if type_ == AVMEDIA_TYPE_AUDIO && !has_enc {
        // use av_rescale_delta() for streamcopying audio, to preserve
        // accuracy with coarse input timebases
        let par = &mux.fc.streams[st_idx].codecpar;
        let mut duration = av_get_audio_frame_duration2(par, pkt.size() as i32);
        if duration == 0 {
            duration = par.frame_size;
        }
        let fs_tb = AVRational::new(1, par.sample_rate);
        let ms = &mut mux.of.streams[ost_idx];
        pkt.dts = av_rescale_delta(
            pkt.time_base,
            pkt.dts,
            fs_tb,
            duration,
            &mut ms.ts_rescale_delta_last,
            st_tb,
        );
        pkt.pts = pkt.dts;
        pkt.duration = av_rescale_q(pkt.duration, pkt.time_base, st_tb);
    } else {
        av_packet_rescale_ts(pkt, pkt.time_base, st_tb);
    }
    pkt.time_base = st_tb;

    let ms = &mut mux.of.streams[ost_idx];
    if !notimestamps {
        if pkt.dts != AV_NOPTS_VALUE && pkt.pts != AV_NOPTS_VALUE && pkt.dts > pkt.pts {
            eprintln!(
                "Invalid DTS: {} PTS: {}, replacing by guess",
                pkt.dts, pkt.pts
            );
            pkt.pts = av_clip64(ms.last_mux_dts, pkt.pts - 1, pkt.dts - 1) + 1;
            pkt.dts = pkt.pts;
        }
        if (type_ == AVMEDIA_TYPE_AUDIO
            || type_ == AVMEDIA_TYPE_VIDEO
            || type_ == AVMEDIA_TYPE_SUBTITLE)
            && pkt.dts != AV_NOPTS_VALUE
            && ms.last_mux_dts != AV_NOPTS_VALUE
        {
            let max = ms.last_mux_dts + i64::from(!ts_nonstrict);
            if pkt.dts < max {
                if globals.exit_on_error {
                    eprintln!(
                        "Non-monotonic DTS; previous: {}, current: {}; ",
                        ms.last_mux_dts, pkt.dts
                    );
                    return AVERROR_EINVAL;
                }
                eprintln!(
                    "Non-monotonic DTS; previous: {}, current: {}; changing to {}. This may result in incorrect timestamps in the output file.",
                    ms.last_mux_dts, pkt.dts, max
                );
                if pkt.pts >= pkt.dts {
                    pkt.pts = pkt.pts.max(max);
                }
                pkt.dts = max;
            }
        }
    }
    ms.last_mux_dts = pkt.dts;

    if globals.debug_ts {
        mux_log_debug_ts(&ms.ost, pkt, st_tb);
    }

    0
}

/// `av_packet_unref()`: the local AVPacket is an owned value, so this
/// resets it like the C function (including the NOPTS timestamps that
/// `Default` does not set).
pub fn av_packet_unref(pkt: &mut AVPacket) {
    *pkt = AVPacket::default();
    pkt.pts = AV_NOPTS_VALUE;
    pkt.dts = AV_NOPTS_VALUE;
}

/// `write_packet()`: fix timestamps, account the stream, and submit the
/// packet to the muxer.
pub fn write_packet(
    mux: &mut Muxer,
    ost_idx: usize,
    pkt: &mut AVPacket,
    globals: &DemuxGlobals,
) -> i32 {
    let fs = filesize(mux.pb.as_mut());
    mux.last_filesize = fs;
    if fs >= mux.limit_filesize {
        av_packet_unref(pkt);
        return AVERROR_EOF;
    }

    let ret = mux_fixup_ts(mux, ost_idx, pkt, globals);
    if ret < 0 {
        av_packet_unref(pkt);
        return ret;
    }

    mux.of.streams[ost_idx].data_size_mux += pkt.size() as u64;
    let frame_num = mux.of.streams[ost_idx].ost.packets_written;
    mux.of.streams[ost_idx].ost.packets_written += 1;

    pkt.stream_index = mux.of.streams[ost_idx].ost.index as i32;

    if !mux.of.streams[ost_idx].stats.io.is_empty() {
        let mut stats = std::mem::take(&mut mux.of.streams[ost_idx].stats);
        enc_stats_write(&mut stats, None, Some(pkt), None, frame_num, 0, 0);
        mux.of.streams[ost_idx].stats = stats;
    }

    let Muxer {
        fc, mux: muxer, pb, ..
    } = mux;
    let (Some(muxer), Some(pb)) = (muxer.as_mut(), pb.as_mut()) else {
        av_packet_unref(pkt);
        return AVERROR_EINVAL;
    };
    match muxer.write_packet(fc, pb, pkt) {
        Ok(()) => 0,
        Err(ret) => {
            eprintln!(
                "Error submitting a packet to the muxer: {}",
                av_err2str(ret)
            );
            av_packet_unref(pkt);
            ret
        }
    }
}

/// `sq_send()` stand-in: the scheduler's sync queue is a single pending
/// packet per stream in the synchronous model; timestamp-based buffering
/// (`buf_size_us`, `shortest`, frame limits) is scheduler logic that the
/// local pipeline performs before the queue is filled.
pub fn sq_send(sq: &mut SyncQueue, stream_idx: i32, pkt: &AVPacket) -> i32 {
    let i = stream_idx as usize;
    if sq.finished.get(i).copied().unwrap_or(false) {
        return AVERROR_EOF;
    }
    if i >= sq.head_pkt.len() {
        return AVERROR_EINVAL;
    }
    if sq.head_pkt[i].is_some() {
        return AVERROR_EAGAIN;
    }
    sq.head_ts[i] = if pkt.pts != AV_NOPTS_VALUE {
        av_rescale_q(pkt.pts, pkt.time_base, AV_TIME_BASE_Q)
    } else {
        AV_NOPTS_VALUE
    };
    sq.head_pkt[i] = Some(pkt.clone());
    0
}

/// `sq_receive()` stand-in: returns the stream index with the lowest head
/// timestamp (or EAGAIN when nothing is pending). `stream_idx >= 0`
/// restricts the choice to one stream like the C function.
pub fn sq_receive(sq: &mut SyncQueue, stream_idx: i32, out: &mut AVPacket) -> i32 {
    let mut best: Option<usize> = None;
    let mut best_ts = i64::MAX;
    for i in 0..sq.head_pkt.len() {
        if stream_idx >= 0 && i != stream_idx as usize {
            continue;
        }
        if sq.head_pkt[i].is_none() {
            continue;
        }
        let ts = if sq.head_ts[i] == AV_NOPTS_VALUE {
            i64::MIN
        } else {
            sq.head_ts[i]
        };
        if best.is_none() || ts < best_ts {
            best = Some(i);
            best_ts = ts;
        }
    }
    match best {
        Some(i) => {
            *out = sq.head_pkt[i].take().unwrap_or_default();
            sq.head_ts[i] = AV_NOPTS_VALUE;
            i as i32
        }
        None => AVERROR_EAGAIN,
    }
}

/// Map a sync-queue stream index back to the output stream that owns it.
fn ost_idx_from_sq_idx(mux: &Muxer, sq_idx: usize) -> Option<usize> {
    mux.of
        .streams
        .iter()
        .position(|ms| ms.sq_idx_mux == sq_idx as i32)
        .or(Some(sq_idx))
        .filter(|i| *i < mux.of.streams.len())
}

/// `sync_queue_process()`: route one packet through the muxing sync queue
/// when the stream uses one, otherwise write it directly.
pub fn sync_queue_process(
    mux: &mut Muxer,
    ost_idx: usize,
    pkt: Option<&mut AVPacket>,
    stream_eof: &mut i32,
) -> i32 {
    if mux.of.streams[ost_idx].sq_idx_mux >= 0 {
        let sq_idx = mux.of.streams[ost_idx].sq_idx_mux;
        if let Some(p) = pkt {
            let ret = match mux.sq_mux.as_mut() {
                Some(sq) => sq_send(sq, sq_idx, p),
                None => AVERROR_EINVAL,
            };
            if ret < 0 {
                if ret == AVERROR_EOF {
                    *stream_eof = 1;
                }
                return ret;
            }
        }
        loop {
            let mut out = mux.sq_pkt.take().unwrap_or_default();
            let ret = match mux.sq_mux.as_mut() {
                Some(sq) => sq_receive(sq, -1, &mut out),
                None => AVERROR_EINVAL,
            };
            if ret < 0 {
                mux.sq_pkt = Some(out);
                // n.b.: EOF from the sync queue terminates muxing; the
                // synchronous queue only produces EAGAIN.
                return if ret == AVERROR_EAGAIN { 0 } else { ret };
            }
            let Some(idx) = ost_idx_from_sq_idx(mux, ret as usize) else {
                mux.sq_pkt = Some(out);
                return AVERROR_EINVAL;
            };
            let ret = write_packet(mux, idx, &mut out, &DemuxGlobals::default());
            mux.sq_pkt = Some(out);
            if ret < 0 {
                return ret;
            }
        }
    } else if let Some(p) = pkt {
        write_packet(mux, ost_idx, p, &DemuxGlobals::default())
    } else {
        0
    }
}

fn mux_fail(ret: i32, err_msg: &str) -> i32 {
    if ret != AVERROR_EOF {
        eprintln!("Error {}: {}", err_msg, av_err2str(ret));
    }
    ret
}

/// `mux_packet_filter()`: streamcopy fixup, heartbeat emission, output
/// bitstream filters (not executed) and the sync queue.
pub fn mux_packet_filter(
    mux: &mut Muxer,
    mt: &mut MuxThreadContext,
    ost_idx: usize,
    mut pkt: Option<&mut AVPacket>,
    fd: Option<&FrameData>,
    stream_eof: &mut i32,
    globals: &DemuxGlobals,
) -> i32 {
    let mut err_msg = "submitting a packet to the muxer";
    let mut ret;

    if pkt.is_some() && mux.of.streams[ost_idx].ost.enc.is_none() {
        let OutputFile {
            recording_time,
            start_time,
            streams,
            ..
        } = &mut mux.of;
        let ms = &mut streams[ost_idx];
        ret = of_streamcopy(
            *recording_time,
            *start_time,
            ms,
            pkt.as_deref_mut().unwrap(),
            fd,
        );
        if ret == AVERROR_EAGAIN {
            return 0;
        } else if ret == AVERROR_EOF {
            av_packet_unref(pkt.as_deref_mut().unwrap());
            pkt = None;
            *stream_eof = 1;
        } else if ret < 0 {
            return mux_fail(ret, err_msg);
        }
    }

    // emit heartbeat for -fix_sub_duration;
    // we are only interested in heartbeats on random access points.
    if let Some(p) = pkt.as_ref() {
        if p.flags & pkt_flag::KEY != 0 {
            let hb = mt
                .fix_sub_duration_pkt
                .get_or_insert_with(AVPacket::default);
            hb.pts = p.pts;
            hb.time_base = p.time_base;
            let hb = hb.clone();
            mux.sub_heartbeats.push(hb);
        }
    }

    if mux.of.streams[ost_idx].bsf_ctx.is_some() {
        // av_bsf_send_packet()/av_bsf_receive_packet(): rustmpeg-bsf is not
        // linked into this CLI, so the packet is forwarded unchanged and the
        // flush packet (None) marks the stream EOF.
        let flushing = pkt.is_none();
        ret = sync_queue_process(mux, ost_idx, pkt, stream_eof);
        if ret < 0 {
            err_msg = "submitting a packet to the muxer";
            return mux_fail(ret, err_msg);
        }
        if flushing {
            *stream_eof = 1;
        }
    } else {
        ret = sync_queue_process(mux, ost_idx, pkt, stream_eof);
        if ret < 0 {
            err_msg = "submitting a packet to the muxer";
            return mux_fail(ret, err_msg);
        }
    }

    if *stream_eof != 0 { AVERROR_EOF } else { 0 }
}

/// `thread_set_name()`: the local mux thread is a synchronous function, so
/// there is no OS thread name to set.
fn thread_set_name(_mux: &Muxer) {}

/// `muxer_thread()`: drain the scheduler queue through the mux filter until
/// EOF. `transcode_ts` receives the timestamp of the last packet written in
/// `AV_TIME_BASE_Q`, like the scheduler's progress timestamp.
pub fn muxer_thread(
    muxers: &mut [Muxer],
    queue: &mut MuxQueue,
    transcode_ts: &mut i64,
    globals: &DemuxGlobals,
) -> i32 {
    let Some(mux) = muxers.first_mut() else {
        return AVERROR_EINVAL;
    };
    let mut mt = MuxThreadContext::default();
    let mut ret = mt.init();
    if ret < 0 {
        return ret;
    }

    thread_set_name(mux);

    loop {
        let mut stream_eof = 0;
        let Some(mut pkt) = queue.receive() else {
            if queue.is_done() {
                // av_log(mux, AV_LOG_VERBOSE, "All streams finished\n");
                ret = 0;
            } else {
                // Synchronous scheduler: no packet available yet.
                ret = 0;
            }
            break;
        };

        let stream_idx = pkt.pkt.stream_index;
        let Some(ost_idx) = mux.sch_stream_idx.get(stream_idx.max(0) as usize).copied() else {
            ret = AVERROR_EINVAL;
            break;
        };
        pkt.pkt.stream_index = mux.of.streams[ost_idx].ost.index as i32;
        pkt.pkt.flags &= !pkt_flag::TRUSTED;

        if pkt.pkt.pts != AV_NOPTS_VALUE {
            *transcode_ts = av_rescale_q(pkt.pkt.pts, pkt.pkt.time_base, AV_TIME_BASE_Q);
        }

        ret = mux_packet_filter(
            mux,
            &mut mt,
            ost_idx,
            if ret < 0 { None } else { Some(&mut pkt.pkt) },
            Some(&pkt.fd),
            &mut stream_eof,
            globals,
        );
        av_packet_unref(&mut pkt.pkt);
        if ret == AVERROR_EOF {
            if stream_eof != 0 {
                queue.receive_finish(stream_idx.max(0) as usize);
            } else {
                // av_log(mux, AV_LOG_VERBOSE, "Muxer returned EOF\n");
                ret = 0;
                break;
            }
        } else if ret < 0 {
            eprintln!("Error muxing a packet");
            break;
        }
    }

    mt.uninit();
    ret
}

/// `of_streamcopy()`: drop packets before the copy window, apply the output
/// start-time offset and initialize DTS for audio.
pub fn of_streamcopy(
    recording_time: i64,
    start_time_opt: i64,
    ms: &mut MuxStream,
    pkt: &mut AVPacket,
    fd: Option<&FrameData>,
) -> i32 {
    let dts = fd.map_or(AV_NOPTS_VALUE, |fd| fd.dts_est);
    let start_time = if start_time_opt == AV_NOPTS_VALUE {
        0
    } else {
        start_time_opt
    };

    if recording_time != INT64_MAX && dts >= recording_time.wrapping_add(start_time) {
        return AVERROR_EOF;
    }

    if !ms.streamcopy_started && pkt.flags & pkt_flag::KEY == 0 && !ms.copy_initial_nonkeyframes {
        return AVERROR_EAGAIN;
    }

    if !ms.streamcopy_started {
        if ms.copy_prior_start == 0
            && (if pkt.pts == AV_NOPTS_VALUE {
                dts < ms.ts_copy_start
            } else {
                pkt.pts < av_rescale_q(ms.ts_copy_start, AV_TIME_BASE_Q, pkt.time_base)
            })
        {
            return AVERROR_EAGAIN;
        }

        if start_time_opt != AV_NOPTS_VALUE && dts < start_time_opt {
            return AVERROR_EAGAIN;
        }
    }

    let ts_offset = av_rescale_q(start_time, AV_TIME_BASE_Q, pkt.time_base);

    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts -= ts_offset;
    }

    if pkt.dts == AV_NOPTS_VALUE {
        pkt.dts = av_rescale_q(dts, AV_TIME_BASE_Q, pkt.time_base);
    } else if ms.ost.type_ == AVMEDIA_TYPE_AUDIO {
        pkt.pts = pkt.dts - ts_offset;
    }

    pkt.dts -= ts_offset;

    ms.streamcopy_started = true;

    0
}

/// `print_sdp()`: no RTP muxer is linked, so the "No output streams in the
/// SDP." path is the only reachable one; `av_sdp_create()` is not ported.
pub fn print_sdp(muxers: &[Muxer], filename: Option<&str>) -> i32 {
    let mut j = 0usize;
    for mux in muxers {
        if mux.format_name == "rtp" {
            j += 1;
        }
    }
    if j == 0 {
        eprintln!("No output streams in the SDP.");
        return AVERROR_EINVAL;
    }
    let _ = filename;
    eprintln!("SDP output requires the RTP muxer, which is not linked into this CLI.");
    AVERROR_EINVAL
}

/// `mux_check_init()`: write the output header and dump the format.
pub fn mux_check_init(mux: &mut Muxer) -> i32 {
    let Muxer {
        fc,
        mux: muxer,
        pb,
        of,
        header_written,
        ..
    } = mux;
    let (Some(muxer), Some(pb)) = (muxer.as_mut(), pb.as_mut()) else {
        return AVERROR_EINVAL;
    };
    match muxer.write_header(fc, pb) {
        Ok(()) => {
            // assert_avoptions(of->opts) is a no-op: unused options are
            // reported by ffmpeg_mux_init::check_avoptions_used().
            *header_written = true;
            crate::ffmpeg_demux::dump_format(fc, of.index, &of.url, true);
            0
        }
        Err(ret) => {
            eprintln!(
                "Could not write header (incorrect codec parameters ?): {}",
                av_err2str(ret)
            );
            ret
        }
    }
}

/// `check_written()`: warn about empty output / streams and honour
/// `-abort_on`.
pub fn check_written(mux: &Muxer, abort_on_flags: u32) -> i32 {
    let mut total_packets_written: u64 = 0;
    let mut pass1_used = true;
    let mut ret = 0;

    for ms in &mux.of.streams {
        let packets_written = ms.ost.packets_written;

        total_packets_written += packets_written;

        if let Some(enc) = &ms.ost.enc {
            if (enc.flags & (AV_CODEC_FLAG_PASS1 | AV_CODEC_FLAG_PASS2)) != AV_CODEC_FLAG_PASS1 {
                pass1_used = false;
            }
        }

        if packets_written == 0 && abort_on_flags & ABORT_ON_FLAG_EMPTY_OUTPUT_STREAM != 0 {
            eprintln!("Empty output stream");
            ret = err_merge(ret, AVERROR_EINVAL);
        }
    }

    if total_packets_written == 0 {
        if abort_on_flags & ABORT_ON_FLAG_EMPTY_OUTPUT != 0 {
            ret = err_merge(ret, AVERROR_EINVAL);
        }
        eprintln!(
            "Output file is empty, nothing was encoded{}",
            if pass1_used {
                ""
            } else {
                "(check -ss / -t / -frames parameters if used)"
            }
        );
    }

    ret
}

/// `mux_final_stats()`: per-stream packet/byte accounting and the muxing
/// overhead summary. Verbose per-stream lines are only emitted when
/// `verbose` is set (the CLI has no AV_LOG level model).
pub fn mux_final_stats(mux: &Muxer, verbose: bool) {
    let mut total_packets: u64 = 0;
    let mut total_size: u64 = 0;
    let mut video_size: u64 = 0;
    let mut audio_size: u64 = 0;
    let mut subtitle_size: u64 = 0;
    let mut other_size: u64 = 0;
    let mut extra_size: u64 = 0;

    let file_size = of_filesize(mux);

    if verbose {
        eprintln!("Output file #{} ({}):", mux.of.index, mux.of.url);
    }

    for (j, ms) in mux.of.streams.iter().enumerate() {
        let ost = &ms.ost;
        let par = &mux.fc.streams[ost.st].codecpar;
        let type_ = par.codec_type;
        let s = ms.data_size_mux;

        match type_ {
            AVMEDIA_TYPE_VIDEO => video_size += s,
            AVMEDIA_TYPE_AUDIO => audio_size += s,
            AVMEDIA_TYPE_SUBTITLE => subtitle_size += s,
            _ => other_size += s,
        }

        extra_size += par.extradata.len() as u64;
        total_size += s;
        total_packets += ost.packets_written;

        if verbose {
            eprint!(
                "  Output stream #{}:{} ({}): ",
                mux.of.index,
                j,
                crate::ffmpeg_demux::media_type_string(type_).unwrap_or("unknown")
            );
            if let Some(enc) = &ost.enc {
                eprint!("{} frames encoded", enc.frames_encoded);
                if type_ == AVMEDIA_TYPE_AUDIO {
                    eprint!(" ({} samples)", enc.samples_encoded);
                }
                eprint!("; ");
            }
            eprintln!("{} packets muxed ({} bytes); ", ost.packets_written, s);
        }
    }

    if verbose {
        eprintln!(
            "  Total: {} packets ({} bytes) muxed",
            total_packets, total_size
        );
    }

    let overhead = if total_size != 0 && file_size > 0 && file_size as u64 >= total_size {
        format!(
            "{:.6}%",
            100.0 * (file_size - total_size as i64) as f64 / total_size as f64
        )
    } else {
        "unknown".to_string()
    };

    eprintln!(
        "video:{:1.0}KiB audio:{:1.0}KiB subtitle:{:1.0}KiB other streams:{:1.0}KiB global headers:{:1.0}KiB muxing overhead: {}",
        video_size as f64 / 1024.0,
        audio_size as f64 / 1024.0,
        subtitle_size as f64 / 1024.0,
        other_size as f64 / 1024.0,
        extra_size as f64 / 1024.0,
        overhead
    );
}

/// `of_write_trailer()`: write the trailer, refresh the file size, print
/// the final statistics and check that something was written.
pub fn of_write_trailer(mux: &mut Muxer, abort_on_flags: u32, verbose: bool) -> i32 {
    if !mux.header_written {
        eprintln!(
            "Nothing was written into output file, because at least one of its streams received no packets."
        );
        return AVERROR_EINVAL;
    }

    let mut mux_result = 0;

    let ret = {
        let Muxer {
            fc, mux: muxer, pb, ..
        } = mux;
        match (muxer.as_mut(), pb.as_mut()) {
            (Some(muxer), Some(pb)) => muxer.write_trailer(fc, pb).err().unwrap_or(0),
            _ => AVERROR_EINVAL,
        }
    };
    if ret < 0 {
        eprintln!("Error writing trailer: {}", av_err2str(ret));
        mux_result = err_merge(mux_result, ret);
    }

    mux.last_filesize = filesize(mux.pb.as_mut());

    // avio_closep(&fc->pb): MemoryIo closes by being dropped; the caller
    // keeps it to dump the bytes.

    mux_final_stats(mux, verbose);

    // check whether anything was actually written
    let ret = check_written(mux, abort_on_flags);
    err_merge(mux_result, ret)
}

/// `of_filesize()`: last known size of the output file.
#[must_use]
pub fn of_filesize(mux: &Muxer) -> i64 {
    mux.last_filesize
}

/// `enc_stats_uninit()`: release one stats sink.
pub fn enc_stats_uninit(es: &mut EncStats) {
    es.components.clear();
    es.io.clear();
    es.path = None;
}

/// `of_free()`: observable reset of one output file object (Rust's
/// ownership does the rest).
pub fn of_free(mux: &mut Muxer) {
    mux.sq_mux = None;
    mux.of.streams.clear();
    mux.of.nb_streams = 0;
    mux.sch_stream_idx.clear();
    mux.nb_sch_stream_idx = 0;
    mux.opts = None;
    mux.enc_opts_used = None;
    mux.sq_pkt = None;
    mux.pb = None;
    mux.mux = None;
    mux.header_written = false;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg_mux_init::{MuxStream, Muxer, OutputStream, mux_format_flags};
    use rustmpeg_formats_wav::WavMuxer;

    fn audio_stream(sample_rate: i32, tb: AVRational) -> MuxStream {
        let ost = OutputStream::new(0, 0, AVMEDIA_TYPE_AUDIO);
        let mut ms = MuxStream::new(ost, "out#0:wav:0".to_string());
        ms.ost.st = 0;
        ms.par_in.codec_type = AVMEDIA_TYPE_AUDIO;
        ms.par_in.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S16LE;
        ms.par_in.sample_rate = sample_rate;
        ms.par_in.ch_layout.nb_channels = 1;
        ms.par_in.block_align = 2;
        ms
    }

    fn muxer_with(ms: MuxStream) -> Muxer {
        let mut mux = Muxer::new(0);
        mux.fc.url = "out.wav".to_string();
        mux.fc.format_name = "wav".to_string();
        mux.of.url = "out.wav".to_string();
        mux.format_name = "wav".to_string();
        mux.format_flags = mux_format_flags("wav");
        mux.fc.new_stream().codecpar = ms.par_in.clone();
        mux.fc.streams[0].time_base = AVRational::new(1, 8000);
        mux.sch_stream_idx = vec![0];
        mux.nb_sch_stream_idx = 1;
        mux.of.streams.push(ms);
        mux.of.nb_streams = 1;
        mux
    }

    #[test]
    fn packet_rescale_ts_skips_nopts() {
        let mut pkt = AVPacket::new(&[0u8; 8]);
        pkt.time_base = AVRational::new(1, 1000);
        pkt.pts = 1000;
        pkt.dts = AV_NOPTS_VALUE;
        pkt.duration = 10;
        av_packet_rescale_ts(&mut pkt, AVRational::new(1, 1000), AVRational::new(1, 8000));
        assert_eq!(pkt.pts, 8000);
        assert_eq!(pkt.dts, AV_NOPTS_VALUE);
        assert_eq!(pkt.duration, 80);
        assert_eq!(pkt.time_base, AVRational::new(1, 8000));
    }

    #[test]
    fn audio_streamcopy_keeps_timestamps_in_same_tb() {
        let ms = audio_stream(8000, AVRational::new(1, 8000));
        let mut mux = muxer_with(ms);
        let mut pkt = AVPacket::new(&[0u8; 160]);
        pkt.time_base = AVRational::new(1, 8000);
        pkt.pts = 80;
        pkt.dts = 80;
        pkt.duration = 80;
        let globals = DemuxGlobals::default();
        assert_eq!(mux_fixup_ts(&mut mux, 0, &mut pkt, &globals), 0);
        assert_eq!(pkt.pts, 80);
        assert_eq!(pkt.dts, 80);
        assert_eq!(pkt.duration, 80);
        assert_eq!(mux.of.streams[0].last_mux_dts, 80);
        assert_eq!(mux.of.streams[0].ts_rescale_delta_last, 160);
    }

    #[test]
    fn dts_ahead_of_pts_is_replaced_by_guess() {
        // The invalid-DTS check only runs when the audio streamcopy branch did
        // not already force pts = dts, so use a video stream (identity rescale).
        let ost = OutputStream::new(0, 0, AVMEDIA_TYPE_VIDEO);
        let mut ms = MuxStream::new(ost, "out#0".to_string());
        ms.ost.st = 0;
        ms.par_in.codec_type = AVMEDIA_TYPE_VIDEO;
        let mut mux = muxer_with(ms);
        let mut pkt = AVPacket::new(&[0u8; 160]);
        pkt.time_base = AVRational::new(1, 8000);
        pkt.pts = 10;
        pkt.dts = 20;
        pkt.duration = 80;
        let globals = DemuxGlobals::default();
        assert_eq!(mux_fixup_ts(&mut mux, 0, &mut pkt, &globals), 0);
        // av_clip64(NOPTS, 9, 19) + 1 == 10
        assert_eq!(pkt.pts, 10);
        assert_eq!(pkt.dts, 10);
    }

    #[test]
    fn non_monotonic_dts_is_clamped() {
        let ms = audio_stream(8000, AVRational::new(1, 8000));
        let mut mux = muxer_with(ms);
        mux.of.streams[0].last_mux_dts = 100;
        let mut pkt = AVPacket::new(&[0u8; 160]);
        pkt.time_base = AVRational::new(1, 8000);
        pkt.pts = 90;
        pkt.dts = 90;
        pkt.duration = 80;
        let globals = DemuxGlobals::default();
        assert_eq!(mux_fixup_ts(&mut mux, 0, &mut pkt, &globals), 0);
        assert_eq!(pkt.dts, 101);
        assert_eq!(pkt.pts, 101);
    }

    #[test]
    fn non_monotonic_dts_is_an_error_with_xerror() {
        let ms = audio_stream(8000, AVRational::new(1, 8000));
        let mut mux = muxer_with(ms);
        mux.of.streams[0].last_mux_dts = 100;
        let mut pkt = AVPacket::new(&[0u8; 160]);
        pkt.time_base = AVRational::new(1, 8000);
        pkt.pts = 90;
        pkt.dts = 90;
        let mut globals = DemuxGlobals::default();
        globals.exit_on_error = true;
        assert_eq!(
            mux_fixup_ts(&mut mux, 0, &mut pkt, &globals),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn streamcopy_drops_until_keyframe_and_start() {
        let ms = audio_stream(8000, AVRational::new(1, 8000));
        let mut ms = ms;
        let mut pkt = AVPacket::new(&[0u8; 16]);
        pkt.time_base = AVRational::new(1, 8000);
        pkt.pts = 0;
        pkt.dts = 0;
        // non-key first packet -> EAGAIN
        assert_eq!(
            of_streamcopy(INT64_MAX, AV_NOPTS_VALUE, &mut ms, &mut pkt, None),
            AVERROR_EAGAIN
        );
        pkt.flags = pkt_flag::KEY;
        // keyframe before ts_copy_start -> EAGAIN (copy_prior_start == 0)
        ms.ts_copy_start = 1_000_000; // 1 s in AV_TIME_BASE units
        ms.copy_prior_start = 0;
        pkt.pts = 0;
        assert_eq!(
            of_streamcopy(INT64_MAX, AV_NOPTS_VALUE, &mut ms, &mut pkt, None),
            AVERROR_EAGAIN
        );
        // after the start timestamp -> accepted
        pkt.pts = 8000;
        pkt.dts = 8000;
        assert_eq!(
            of_streamcopy(INT64_MAX, AV_NOPTS_VALUE, &mut ms, &mut pkt, None),
            0
        );
        assert!(ms.streamcopy_started);
    }

    #[test]
    fn streamcopy_recording_time_eof() {
        let mut ms = audio_stream(8000, AVRational::new(1, 8000));
        let mut pkt = AVPacket::new(&[0u8; 16]);
        pkt.time_base = AVRational::new(1, 8000);
        pkt.flags = pkt_flag::KEY;
        let fd = FrameData {
            dts_est: 2_000_000,
            ..FrameData::default()
        };
        // 2s estimated dts >= 1s recording time
        assert_eq!(
            of_streamcopy(1_000_000, AV_NOPTS_VALUE, &mut ms, &mut pkt, Some(&fd)),
            AVERROR_EOF
        );
    }

    #[test]
    fn mux_thread_writes_header_packets_trailer() {
        let ms = audio_stream(8000, AVRational::new(1, 8000));
        let mut mux = muxer_with(ms);
        mux.mux = Some(Box::new(WavMuxer::new()));
        mux.pb = Some(MemoryIo::new_writable());

        assert_eq!(mux_check_init(&mut mux), 0);
        assert!(mux.header_written);

        let mut queue = MuxQueue::new(1);
        for i in 0..2 {
            let mut pkt = AVPacket::new(&[1u8; 160]);
            pkt.time_base = AVRational::new(1, 8000);
            pkt.pts = i * 80;
            pkt.dts = pkt.pts;
            pkt.duration = 80;
            pkt.flags = pkt_flag::KEY;
            queue.push_packet(0, pkt, FrameData::default());
        }
        queue.set_eof();

        let mut ts = 0;
        let ret = muxer_thread(
            std::slice::from_mut(&mut mux),
            &mut queue,
            &mut ts,
            &DemuxGlobals::default(),
        );
        assert_eq!(ret, 0);
        assert_eq!(mux.of.streams[0].ost.packets_written, 2);
        assert_eq!(mux.of.streams[0].data_size_mux, 320);
        // last pts 80 samples in 1/8000 -> 10000 us in AV_TIME_BASE
        assert_eq!(ts, 10_000);

        let ret = of_write_trailer(&mut mux, 0, false);
        assert_eq!(ret, 0);
        let bytes = mux.pb.as_ref().unwrap().as_bytes();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        // data payload present
        assert!(bytes.windows(4).any(|w| w == b"data"));
        assert_eq!(mux.last_filesize, bytes.len() as i64);
    }

    #[test]
    fn trailer_without_header_is_an_error() {
        let ms = audio_stream(8000, AVRational::new(1, 8000));
        let mut mux = muxer_with(ms);
        assert_eq!(of_write_trailer(&mut mux, 0, false), AVERROR_EINVAL);
    }

    #[test]
    fn filesize_prefers_size() {
        let mut io = MemoryIo::new_writable();
        rustmpeg_format_core::avio::AvioWrite::avio_write(&mut io, b"0123456789").unwrap();
        assert_eq!(filesize(Some(&mut io)), 10);
        assert_eq!(filesize(None), -1);
    }

    #[test]
    fn format_g_matches_printf_examples() {
        assert_eq!(format_g(0.5, 3), "0.5");
        assert_eq!(format_g(1.0, 3), "1");
        assert_eq!(format_g(8.192, 6), "8.192");
        assert_eq!(format_g(0.0001234, 3), "0.000123");
        assert_eq!(format_g(1234567.0, 3), "1.23e+06");
        assert_eq!(format_g(9.99, 2), "10");
    }

    #[test]
    fn ts_strings_match_upstream_shape() {
        assert_eq!(av_ts2str(AV_NOPTS_VALUE), "NOPTS");
        assert_eq!(av_ts2str(42), "42");
        assert_eq!(
            av_ts2timestr(AV_NOPTS_VALUE, AVRational::new(1, 1000)),
            "NOPTS"
        );
        assert_eq!(av_ts2timestr(1500, AVRational::new(1, 1000)), "1.5");
    }

    #[test]
    fn sync_queue_orders_by_head_timestamp() {
        let mut sq = SyncQueue::new(0);
        let a = sq.add_stream(false);
        let b = sq.add_stream(false);
        let mut p1 = AVPacket::new(&[0u8; 1]);
        p1.pts = 200;
        p1.time_base = AVRational::new(1, 1000);
        let mut p2 = AVPacket::new(&[0u8; 1]);
        p2.pts = 100;
        p2.time_base = AVRational::new(1, 1000);
        assert_eq!(sq_send(&mut sq, a as i32, &p1), 0);
        assert_eq!(sq_send(&mut sq, b as i32, &p2), 0);
        // second send on the same stream is EAGAIN (one slot in the sync model)
        assert_eq!(sq_send(&mut sq, a as i32, &p1), AVERROR_EAGAIN);
        let mut out = AVPacket::default();
        assert_eq!(sq_receive(&mut sq, -1, &mut out), b as i32);
        assert_eq!(out.pts, 100);
        assert_eq!(sq_receive(&mut sq, -1, &mut out), a as i32);
        assert_eq!(out.pts, 200);
        assert_eq!(sq_receive(&mut sq, -1, &mut out), AVERROR_EAGAIN);
    }
}
