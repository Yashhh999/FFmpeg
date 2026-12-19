//! `libavformat/mux.c` -- interleaving and timestamp helpers (FFmpeg
//! release/9.1).
//!
//! Ported literally:
//! - [`FFFrac`], [`frac_init`], [`frac_add`]
//! - [`init_pts`]
//! - [`compute_muxer_pkt_fields`], [`guess_pkt_duration`]
//! - [`handle_avoid_negative_ts`]
//! - [`check_packet`], [`prepare_input_packet`]
//! - [`ff_interleave_add_packet`], [`interleave_compare_dts`],
//!   [`ff_interleave_packet_per_dts`], [`ff_interleave_packet_passthrough`]
//! - [`ff_get_muxer_ts_offset`], [`ff_interleaved_peek`]
//!
//! # Documented skips
//!
//! * `avformat_alloc_output_context2`, `init_muxer`, `deinit_muxer`,
//!   `avformat_init_output`, `avformat_write_header`, `write_packet`,
//!   `av_write_frame`, `av_interleaved_write_frame`, `av_write_trailer`
//!   and the bitstream-filter/uncoded-frame paths call the muxer vtable and
//!   AVOption machinery; only their pure timestamp/interleaving helpers are
//!   ported here.
//! * `validate_codec_tag` needs the per-muxer `AVCodecTag` tables.
//! * `flush_if_needed` writes through AVIO.
//! * The `AV_PKT_FLAG_UNCODED_FRAME` branches of `compute_muxer_pkt_fields`
//!   and `prepare_input_packet` are not modelled (`rustmpeg-util`'s
//!   `AVPacket` has no uncoded-frame payload).
//! * `av_packet_make_refcounted` is a no-op for the owned
//!   `rustmpeg_util::AVPacket`; C's `av_packet_unref` on error is modelled by
//!   replacing the packet with an empty one.

use std::collections::VecDeque;

use crate::context::{AV_TIME_BASE, AV_TIME_BASE_Q};
use crate::demux::{MAX_REORDER_DELAY, av_get_audio_frame_duration2};
use crate::format::media_type;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::frame::pkt_flag;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVRational, AvRounding, av_compare_ts, av_rescale, av_rescale_q,
    av_rescale_q_rnd,
};

/// `CHUNK_START` marker set on the first packet of a chunk.
pub const CHUNK_START: i32 = 0x1000;

/// `AVFMT_AVOID_NEG_TS_AUTO`.
pub const AVFMT_AVOID_NEG_TS_AUTO: i32 = -1;
/// `AVFMT_AVOID_NEG_TS_DISABLED`.
pub const AVFMT_AVOID_NEG_TS_DISABLED: i32 = 0;
/// `AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE`.
pub const AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE: i32 = 1;
/// `AVFMT_AVOID_NEG_TS_MAKE_ZERO`.
pub const AVFMT_AVOID_NEG_TS_MAKE_ZERO: i32 = 2;

/// `avoid_negative_ts_status` values (internal.h).
pub mod avoid_negative_ts_status {
    pub const DISABLED: i32 = -1;
    pub const UNKNOWN: i32 = 0;
    pub const KNOWN: i32 = 1;
}

/// `AVOID_NEGATIVE_TS_ENABLED(status)`.
#[must_use]
pub const fn avoid_negative_ts_enabled(status: i32) -> bool {
    status >= 0
}

/// `AVFMT_TS_NONSTRICT`.
pub const AVFMT_TS_NONSTRICT: i32 = 0x2_0000;
/// `AVFMT_TS_NEGATIVE`.
pub const AVFMT_TS_NEGATIVE: i32 = 0x4_0000;
/// `AVFMT_NOTIMESTAMPS`.
pub const AVFMT_NOTIMESTAMPS: i32 = 0x0080;

/// `FFFrac`: `val + num/den` with `0 <= num < den`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FFFrac {
    pub val: i64,
    pub num: i64,
    pub den: i64,
}

/// `frac_init()`: `f = val + (num / den) + 0.5`.
pub fn frac_init(f: &mut FFFrac, mut val: i64, mut num: i64, den: i64) {
    num = num.wrapping_add(den >> 1);
    if num >= den {
        val = val.wrapping_add(num / den);
        num %= den;
    }
    f.val = val;
    f.num = num;
    f.den = den;
}

/// `frac_add()`: `f = f + (incr / f->den)`.
pub fn frac_add(f: &mut FFFrac, incr: i64) {
    let mut num = f.num.wrapping_add(incr);
    let den = f.den;
    if num < 0 {
        f.val = f.val.wrapping_add(num / den);
        num %= den;
        if num < 0 {
            num += den;
            f.val -= 1;
        }
    } else if num >= den {
        f.val = f.val.wrapping_add(num / den);
        num %= den;
    }
    f.num = num;
}

/// One queued packet (`PacketListEntry`).
#[derive(Debug, Clone)]
pub struct MuxPacketEntry {
    pub seq: u64,
    pub pkt: rustmpeg_util::AVPacket,
}

/// `AVStream` + `FFStream` fields used by the ported mux functions.
#[derive(Debug, Clone)]
pub struct MuxStreamState {
    pub codecpar: AVCodecParameters,
    pub time_base: AVRational,
    pub avg_frame_rate: AVRational,
    pub disposition: i32,
    pub cur_dts: i64,
    pub priv_pts: FFFrac,
    pub pts_buffer: [i64; MAX_REORDER_DELAY + 1],
    pub last_in_packet_buffer: Option<u64>,
    pub interleaver_chunk_size: i64,
    pub interleaver_chunk_duration: i64,
    pub mux_ts_offset: i64,
    pub lowest_ts_allowed: i64,
    pub reorder: i32,
    pub is_intra_only: i32,
}

impl MuxStreamState {
    #[must_use]
    pub fn new(time_base: AVRational) -> Self {
        Self {
            codecpar: AVCodecParameters::default(),
            time_base,
            avg_frame_rate: AVRational::new(0, 0),
            disposition: 0,
            cur_dts: AV_NOPTS_VALUE,
            priv_pts: FFFrac::default(),
            pts_buffer: [AV_NOPTS_VALUE; MAX_REORDER_DELAY + 1],
            last_in_packet_buffer: None,
            interleaver_chunk_size: 0,
            interleaver_chunk_duration: 0,
            mux_ts_offset: 0,
            lowest_ts_allowed: 0,
            reorder: 0,
            is_intra_only: 0,
        }
    }
}

/// `AVFormatContext` state used by the ported mux functions.
#[derive(Debug)]
pub struct MuxContext {
    pub streams: Vec<MuxStreamState>,
    pub packet_buffer: VecDeque<MuxPacketEntry>,
    /// Number of streams relevant for interleaving.
    pub nb_interleaved_streams: usize,
    pub max_chunk_size: i32,
    pub max_chunk_duration: i32,
    pub audio_preload: i32,
    pub max_interleave_delta: i64,
    pub output_ts_offset: i64,
    pub avoid_negative_ts: i32,
    pub avoid_negative_ts_status: i32,
    pub avoid_negative_ts_use_pts: bool,
    pub missing_ts_warning: bool,
    /// `s->oformat->flags`.
    pub oformat_flags: i32,
    next_seq: u64,
}

impl Default for MuxContext {
    fn default() -> Self {
        Self {
            streams: Vec::new(),
            packet_buffer: VecDeque::new(),
            nb_interleaved_streams: 0,
            max_chunk_size: 0,
            max_chunk_duration: 0,
            audio_preload: 0,
            max_interleave_delta: 10_000_000,
            output_ts_offset: 0,
            avoid_negative_ts: AVFMT_AVOID_NEG_TS_AUTO,
            avoid_negative_ts_status: avoid_negative_ts_status::DISABLED,
            avoid_negative_ts_use_pts: false,
            missing_ts_warning: false,
            oformat_flags: 0,
            next_seq: 0,
        }
    }
}

impl MuxContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_stream(&mut self, time_base: AVRational) -> &mut MuxStreamState {
        self.streams.push(MuxStreamState::new(time_base));
        self.streams.last_mut().unwrap()
    }

    fn index_of(&self, seq: u64) -> Option<usize> {
        self.packet_buffer.iter().position(|e| e.seq == seq)
    }
}

/// `init_pts()`: initialize the fractional PTS generators and the
/// `avoid_negative_ts` state machine.
pub fn init_pts(ctx: &mut MuxContext) -> i32 {
    for st in &mut ctx.streams {
        let mut den = AV_NOPTS_VALUE;
        match st.codecpar.codec_type {
            media_type::AUDIO => {
                den = i64::from(st.time_base.num) * i64::from(st.codecpar.sample_rate);
            }
            media_type::VIDEO => {
                den = i64::from(st.time_base.num) * i64::from(st.time_base.den);
            }
            _ => {}
        }
        if den != AV_NOPTS_VALUE {
            if den <= 0 {
                return rustmpeg_util::error::AVERROR_INVALIDDATA;
            }
            frac_init(&mut st.priv_pts, 0, 0, den);
        }
    }

    ctx.avoid_negative_ts_status = avoid_negative_ts_status::UNKNOWN;
    if ctx.avoid_negative_ts < 0 {
        // av_assert2(avoid_negative_ts == AVFMT_AVOID_NEG_TS_AUTO)
        if ctx.oformat_flags & (AVFMT_TS_NEGATIVE | AVFMT_NOTIMESTAMPS) != 0 {
            ctx.avoid_negative_ts = AVFMT_AVOID_NEG_TS_DISABLED;
            ctx.avoid_negative_ts_status = avoid_negative_ts_status::DISABLED;
        } else {
            ctx.avoid_negative_ts = AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE;
        }
    } else if ctx.avoid_negative_ts == AVFMT_AVOID_NEG_TS_DISABLED {
        ctx.avoid_negative_ts_status = avoid_negative_ts_status::DISABLED;
    }
    0
}

/// `compute_muxer_pkt_fields()`: fill in PTS/DTS and advance the fractional
/// PTS generator. Returns 0 or `AVERROR(EINVAL)`.
pub fn compute_muxer_pkt_fields(
    ctx: &mut MuxContext,
    stream_index: usize,
    pkt: &mut rustmpeg_util::AVPacket,
) -> i32 {
    let oformat_flags = ctx.oformat_flags;
    let st = &mut ctx.streams[stream_index];
    let delay = st.codecpar.video_delay;

    if !ctx.missing_ts_warning
        && oformat_flags & AVFMT_NOTIMESTAMPS == 0
        && (st.disposition & crate::context::disposition::ATTACHED_PIC == 0
            || st.disposition & crate::context::disposition::TIMED_THUMBNAILS != 0)
        && (pkt.pts == AV_NOPTS_VALUE || pkt.dts == AV_NOPTS_VALUE)
    {
        ctx.missing_ts_warning = true;
    }

    if pkt.pts == AV_NOPTS_VALUE && pkt.dts != AV_NOPTS_VALUE && delay == 0 {
        pkt.pts = pkt.dts;
    }

    // XXX/FIXME this is a temporary hack until all encoders output pts
    if (pkt.pts == 0 || pkt.pts == AV_NOPTS_VALUE) && pkt.dts == AV_NOPTS_VALUE && delay == 0 {
        pkt.dts = st.priv_pts.val;
        pkt.pts = st.priv_pts.val;
    }

    // calculate dts from pts
    if pkt.pts != AV_NOPTS_VALUE && pkt.dts == AV_NOPTS_VALUE && delay <= MAX_REORDER_DELAY as i32 {
        st.pts_buffer[0] = pkt.pts;
        let mut i = 1usize;
        while i < (delay.max(0) as usize + 1).min(MAX_REORDER_DELAY + 1)
            && st.pts_buffer[i] == AV_NOPTS_VALUE
        {
            st.pts_buffer[i] = pkt
                .pts
                .wrapping_add((i as i64 - i64::from(delay) - 1).wrapping_mul(pkt.duration));
            i += 1;
        }
        let mut i = 0usize;
        while i < delay.max(0) as usize
            && i < MAX_REORDER_DELAY
            && st.pts_buffer[i] > st.pts_buffer[i + 1]
        {
            st.pts_buffer.swap(i, i + 1);
            i += 1;
        }

        pkt.dts = st.pts_buffer[0];
    }

    if st.cur_dts != 0
        && st.cur_dts != AV_NOPTS_VALUE
        && ((oformat_flags & AVFMT_TS_NONSTRICT == 0
            && st.codecpar.codec_type != media_type::SUBTITLE
            && st.codecpar.codec_type != media_type::DATA
            && st.cur_dts >= pkt.dts)
            || st.cur_dts > pkt.dts)
    {
        return rustmpeg_util::error::averror(22); // EINVAL
    }
    if pkt.dts != AV_NOPTS_VALUE && pkt.pts != AV_NOPTS_VALUE && pkt.pts < pkt.dts {
        return rustmpeg_util::error::averror(22);
    }

    st.cur_dts = pkt.dts;
    st.priv_pts.val = pkt.dts;

    // update pts
    match st.codecpar.codec_type {
        media_type::AUDIO => {
            let frame_size = av_get_audio_frame_duration2(&st.codecpar, pkt.size() as i32);
            if frame_size >= 0
                && (pkt.size() != 0
                    || st.priv_pts.num != st.priv_pts.den >> 1
                    || st.priv_pts.val != 0)
            {
                frac_add(
                    &mut st.priv_pts,
                    i64::from(st.time_base.den) * i64::from(frame_size),
                );
            }
        }
        media_type::VIDEO => {
            frac_add(
                &mut st.priv_pts,
                i64::from(st.time_base.den) * i64::from(st.time_base.num),
            );
        }
        _ => {}
    }
    0
}

/// `guess_pkt_duration()`: derive a packet duration from the stream's
/// frame rate / audio frame size when the demuxer did not provide one.
pub fn guess_pkt_duration(
    ctx: &mut MuxContext,
    stream_index: usize,
    pkt: &mut rustmpeg_util::AVPacket,
) {
    let st = &mut ctx.streams[stream_index];
    if pkt.duration < 0 && st.codecpar.codec_type != media_type::SUBTITLE {
        pkt.duration = 0;
    }
    if pkt.duration != 0 {
        return;
    }
    match st.codecpar.codec_type {
        media_type::VIDEO => {
            if st.avg_frame_rate.num > 0 && st.avg_frame_rate.den > 0 {
                pkt.duration = av_rescale_q(1, st.avg_frame_rate.inv_q(), st.time_base);
            } else if i64::from(st.time_base.num) * 1000 > i64::from(st.time_base.den) {
                pkt.duration = 1;
            }
        }
        media_type::AUDIO => {
            let frame_size = av_get_audio_frame_duration2(&st.codecpar, pkt.size() as i32);
            if frame_size != 0 && st.codecpar.sample_rate != 0 {
                pkt.duration = av_rescale_q(
                    i64::from(frame_size),
                    AVRational::new(1, st.codecpar.sample_rate),
                    st.time_base,
                );
            }
        }
        _ => {}
    }
}

/// `handle_avoid_negative_ts()`: shift PTS/DTS so they start at 0 (or are
/// non-negative), peeking at the interleaving queue for the lowest pending
/// timestamp.
pub fn handle_avoid_negative_ts(
    ctx: &mut MuxContext,
    stream_index: usize,
    pkt: &mut rustmpeg_util::AVPacket,
) {
    if !avoid_negative_ts_enabled(ctx.avoid_negative_ts_status) {
        return;
    }

    if ctx.avoid_negative_ts_status == avoid_negative_ts_status::UNKNOWN {
        let use_pts = ctx.avoid_negative_ts_use_pts;
        let mut ts = if use_pts { pkt.pts } else { pkt.dts };
        let mut tb = ctx.streams[stream_index].time_base;

        if ts == AV_NOPTS_VALUE {
            return;
        }

        ts = ts.wrapping_sub(ctx.streams[stream_index].lowest_ts_allowed);

        // Peek into the muxing queue to improve our estimate of the lowest
        // timestamp if av_interleaved_write_frame() is used.
        for i in 0..ctx.packet_buffer.len() {
            let pktl = &ctx.packet_buffer[i];
            let si = pktl.pkt.stream_index as usize;
            let cmp_tb = ctx.streams[si].time_base;
            let mut cmp_ts = if use_pts { pktl.pkt.pts } else { pktl.pkt.dts };
            if cmp_ts == AV_NOPTS_VALUE {
                continue;
            }
            cmp_ts = cmp_ts.wrapping_sub(ctx.streams[si].lowest_ts_allowed);
            if ctx.output_ts_offset != 0 {
                cmp_ts =
                    cmp_ts.wrapping_add(av_rescale_q(ctx.output_ts_offset, AV_TIME_BASE_Q, cmp_tb));
            }
            if av_compare_ts(cmp_ts, cmp_tb, ts, tb) < 0 {
                ts = cmp_ts;
                tb = cmp_tb;
            }
        }

        if ts < 0 || (ts > 0 && ctx.avoid_negative_ts == AVFMT_AVOID_NEG_TS_MAKE_ZERO) {
            for st2 in &mut ctx.streams {
                st2.mux_ts_offset =
                    av_rescale_q_rnd(ts.wrapping_neg(), tb, st2.time_base, AvRounding::Up);
            }
        }
        ctx.avoid_negative_ts_status = avoid_negative_ts_status::KNOWN;
    }

    let offset = ctx.streams[stream_index].mux_ts_offset;
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = pkt.dts.wrapping_add(offset);
    }
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts = pkt.pts.wrapping_add(offset);
    }
    // The C warnings only log; they have no observable state effect.
}

/// `check_packet()`: stream index in range and not an attachment stream.
pub fn check_packet(ctx: &MuxContext, pkt: &rustmpeg_util::AVPacket) -> i32 {
    if pkt.stream_index < 0 || pkt.stream_index as usize >= ctx.streams.len() {
        return rustmpeg_util::error::averror(22); // EINVAL
    }
    if ctx.streams[pkt.stream_index as usize].codecpar.codec_type == media_type::ATTACHMENT {
        return rustmpeg_util::error::averror(22);
    }
    0
}

/// `prepare_input_packet()`: sanitize timestamps and set the key flag for
/// intra-only streams.
pub fn prepare_input_packet(
    ctx: &mut MuxContext,
    stream_index: usize,
    pkt: &mut rustmpeg_util::AVPacket,
) -> i32 {
    let oformat_flags = ctx.oformat_flags;
    let st = &mut ctx.streams[stream_index];

    if oformat_flags & AVFMT_NOTIMESTAMPS == 0 {
        // when there is no reordering (so dts is equal to pts), but only one
        // of them is set, set the other as well
        if st.reorder == 0 {
            if pkt.pts == AV_NOPTS_VALUE && pkt.dts != AV_NOPTS_VALUE {
                pkt.pts = pkt.dts;
            }
            if pkt.dts == AV_NOPTS_VALUE && pkt.pts != AV_NOPTS_VALUE {
                pkt.dts = pkt.pts;
            }
        }

        // check that the timestamps are set
        if pkt.pts == AV_NOPTS_VALUE || pkt.dts == AV_NOPTS_VALUE {
            return rustmpeg_util::error::averror(22);
        }

        // check that the dts are increasing (or at least non-decreasing, if
        // the format allows it)
        if st.cur_dts != AV_NOPTS_VALUE
            && ((oformat_flags & AVFMT_TS_NONSTRICT == 0 && st.cur_dts >= pkt.dts)
                || st.cur_dts > pkt.dts)
        {
            return rustmpeg_util::error::averror(22);
        }

        if pkt.pts < pkt.dts {
            return rustmpeg_util::error::averror(22);
        }
    }
    // update flags
    if st.is_intra_only != 0 {
        pkt.flags |= pkt_flag::KEY;
    }
    // C: if (!pkt->data && !pkt->side_data_elems) av_packet_make_refcounted(pkt)
    // -- the owned AVPacket here is always refcounted.
    0
}

// ---------------------------------------------------------------------------
// Interleaving
// ---------------------------------------------------------------------------

/// `interleave_compare_dts()`: order by DTS across time bases, with the
/// `audio_preload` tie-breaker and stream index as final tie-break.
#[must_use]
pub fn interleave_compare_dts(
    streams: &[MuxStreamState],
    audio_preload: i32,
    next: &rustmpeg_util::AVPacket,
    pkt: &rustmpeg_util::AVPacket,
) -> bool {
    let st = &streams[pkt.stream_index as usize];
    let st2 = &streams[next.stream_index as usize];
    let mut comp = av_compare_ts(next.dts, st2.time_base, pkt.dts, st.time_base);

    if audio_preload != 0 {
        let mut preload = i32::from(st.codecpar.codec_type == media_type::AUDIO);
        let mut preload2 = i32::from(st2.codecpar.codec_type == media_type::AUDIO);
        if preload != preload2 {
            preload *= audio_preload;
            preload2 *= audio_preload;
            let mut ts = av_rescale_q(pkt.dts, st.time_base, AV_TIME_BASE_Q)
                .wrapping_sub(i64::from(preload));
            let mut ts2 = av_rescale_q(next.dts, st2.time_base, AV_TIME_BASE_Q)
                .wrapping_sub(i64::from(preload2));
            if ts == ts2 {
                let lhs = (pkt.dts as u64)
                    .wrapping_mul(st.time_base.num as u64)
                    .wrapping_mul(AV_TIME_BASE as u64)
                    .wrapping_sub((preload as u64).wrapping_mul(st.time_base.den as u64))
                    .wrapping_mul(st2.time_base.den as u64);
                let rhs = (next.dts as u64)
                    .wrapping_mul(st2.time_base.num as u64)
                    .wrapping_mul(AV_TIME_BASE as u64)
                    .wrapping_sub((preload2 as u64).wrapping_mul(st2.time_base.den as u64))
                    .wrapping_mul(st.time_base.den as u64);
                ts = lhs.wrapping_sub(rhs) as i64;
                ts2 = 0;
            }
            comp = i32::from(ts2 > ts) - i32::from(ts2 < ts);
        }
    }

    if comp == 0 {
        pkt.stream_index < next.stream_index
    } else {
        comp > 0
    }
}

fn empty_packet() -> rustmpeg_util::AVPacket {
    rustmpeg_util::AVPacket::new(&[])
}

/// `ff_interleave_add_packet()`: insert `pkt` into the DTS-ordered muxing
/// queue (moving its payload out of `pkt`), with the chunk-boundary
/// bookkeeping of `max_chunk_size`/`max_chunk_duration`.
pub fn ff_interleave_add_packet(
    ctx: &mut MuxContext,
    pkt: &mut rustmpeg_util::AVPacket,
) -> Result<(), i32> {
    let stream_index = pkt.stream_index;
    if stream_index < 0 || stream_index as usize >= ctx.streams.len() {
        // C would index out of bounds; check_packet() rejects this earlier.
        *pkt = empty_packet();
        return Err(rustmpeg_util::error::averror(22));
    }
    let stream_index = stream_index as usize;
    let chunked = ctx.max_chunk_size != 0 || ctx.max_chunk_duration != 0;
    let seq = ctx.next_seq;
    ctx.next_seq += 1;

    // av_packet_move_ref(&this_pktl->pkt, pkt): move the payload.
    let mut this_pkt = std::mem::replace(pkt, empty_packet());

    {
        let st = &mut ctx.streams[stream_index];
        if chunked {
            let max = av_rescale_q_rnd(
                i64::from(ctx.max_chunk_duration),
                AV_TIME_BASE_Q,
                st.time_base,
                AvRounding::Up,
            ) as u64;
            st.interleaver_chunk_size = st
                .interleaver_chunk_size
                .wrapping_add(this_pkt.size() as i64);
            st.interleaver_chunk_duration = st
                .interleaver_chunk_duration
                .wrapping_add(this_pkt.duration);
            if (ctx.max_chunk_size != 0
                && st.interleaver_chunk_size > i64::from(ctx.max_chunk_size))
                || (max != 0 && (st.interleaver_chunk_duration as u64) > max)
            {
                st.interleaver_chunk_size = 0;
                this_pkt.flags |= CHUNK_START;
                if max != 0 && (st.interleaver_chunk_duration as u64) > max {
                    let syncoffset = if st.codecpar.codec_type == media_type::VIDEO {
                        (max / 2) as i64
                    } else {
                        0
                    };
                    let m = max as i64;
                    let r = av_rescale(this_pkt.dts.wrapping_add(syncoffset), 1, m);
                    let syncto =
                        ((r as u64).wrapping_mul(max).wrapping_sub(syncoffset as u64)) as i64;
                    let add = ((this_pkt.dts.wrapping_sub(syncto)) / 8) as u64;
                    st.interleaver_chunk_duration = st
                        .interleaver_chunk_duration
                        .wrapping_add(add.wrapping_sub(max) as i64);
                } else {
                    st.interleaver_chunk_duration = 0;
                }
            }
        }
    }

    // Insertion point starts after this stream's last queued packet (or at
    // the head).
    let mut pos = match ctx.streams[stream_index].last_in_packet_buffer {
        Some(last_seq) => ctx.index_of(last_seq).map_or(0, |i| i + 1),
        None => 0,
    };

    if pos < ctx.packet_buffer.len() {
        if chunked && this_pkt.flags & CHUNK_START == 0 {
            // goto next_non_null: insert right here
        } else {
            let tail = ctx.packet_buffer.back().unwrap().pkt.clone();
            if interleave_compare_dts(&ctx.streams, ctx.audio_preload, &tail, &this_pkt) {
                while pos < ctx.packet_buffer.len() {
                    let next_start = chunked && ctx.packet_buffer[pos].pkt.flags & CHUNK_START == 0;
                    if next_start
                        || !interleave_compare_dts(
                            &ctx.streams,
                            ctx.audio_preload,
                            &ctx.packet_buffer[pos].pkt,
                            &this_pkt,
                        )
                    {
                        pos += 1;
                    } else {
                        break;
                    }
                }
            } else {
                pos = ctx.packet_buffer.len();
            }
        }
    }

    ctx.packet_buffer
        .insert(pos, MuxPacketEntry { seq, pkt: this_pkt });
    ctx.streams[stream_index].last_in_packet_buffer = Some(seq);
    Ok(())
}

/// `ff_interleave_packet_per_dts()`: add `pkt` (when `has_packet`) and
/// output the next packet into `pkt` when the queue is complete or the
/// interleave delta forces a flush. Returns 1 when `pkt` was filled.
pub fn ff_interleave_packet_per_dts(
    ctx: &mut MuxContext,
    pkt: &mut rustmpeg_util::AVPacket,
    flush_in: i32,
    has_packet: i32,
) -> i32 {
    let mut flush = flush_in;

    if has_packet != 0 {
        if let Err(e) = ff_interleave_add_packet(ctx, pkt) {
            return e;
        }
    }

    let mut stream_count = 0i32;
    let mut noninterleaved_count = 0i32;
    for st in &ctx.streams {
        if st.last_in_packet_buffer.is_some() {
            stream_count += 1;
        } else if st.codecpar.codec_type != media_type::ATTACHMENT
            && st.codecpar.codec_id != AV_CODEC_ID_VP8
            && st.codecpar.codec_id != AV_CODEC_ID_VP9
            && st.codecpar.codec_id != AV_CODEC_ID_SMPTE_2038
        {
            noninterleaved_count += 1;
        }
    }

    if ctx.nb_interleaved_streams as i32 == stream_count {
        flush = 1;
    }

    if ctx.max_interleave_delta > 0
        && !ctx.packet_buffer.is_empty()
        && ctx.packet_buffer[0].pkt.dts != AV_NOPTS_VALUE
        && flush == 0
        && ctx.nb_interleaved_streams as i32 == stream_count + noninterleaved_count
    {
        let top_pkt = &ctx.packet_buffer[0].pkt;
        let mut delta_dts = i64::MIN;
        let top_dts = av_rescale_q(
            top_pkt.dts,
            ctx.streams[top_pkt.stream_index as usize].time_base,
            AV_TIME_BASE_Q,
        );

        for st in &ctx.streams {
            let Some(last_seq) = st.last_in_packet_buffer else {
                continue;
            };
            if st.codecpar.codec_type == media_type::SUBTITLE {
                continue;
            }
            let last = ctx
                .packet_buffer
                .iter()
                .find(|e| e.seq == last_seq)
                .map(|e| &e.pkt);
            let Some(last) = last else { continue };
            let last_dts = av_rescale_q(last.dts, st.time_base, AV_TIME_BASE_Q);
            delta_dts = delta_dts.max(last_dts.wrapping_sub(top_dts));
        }

        if delta_dts > ctx.max_interleave_delta {
            flush = 1;
        }
    }

    if stream_count != 0 && flush != 0 {
        let head = ctx.packet_buffer.pop_front().unwrap();
        let st = &mut ctx.streams[head.pkt.stream_index as usize];
        if st.last_in_packet_buffer == Some(head.seq) {
            st.last_in_packet_buffer = None;
        }
        *pkt = head.pkt;
        1
    } else {
        0
    }
}

/// `ff_interleave_packet_passthrough()`.
pub fn ff_interleave_packet_passthrough(
    _ctx: &mut MuxContext,
    _pkt: &mut rustmpeg_util::AVPacket,
    _flush: i32,
    has_packet: i32,
) -> i32 {
    has_packet
}

/// `ff_get_muxer_ts_offset()`.
pub fn ff_get_muxer_ts_offset(ctx: &MuxContext, stream_index: i32, offset: &mut i64) -> i32 {
    if stream_index < 0 || stream_index as usize >= ctx.streams.len() {
        return rustmpeg_util::error::averror(22); // EINVAL
    }
    let st = &ctx.streams[stream_index as usize];
    *offset = st.mux_ts_offset;
    if ctx.output_ts_offset != 0 {
        *offset = offset.wrapping_add(av_rescale_q(
            ctx.output_ts_offset,
            AV_TIME_BASE_Q,
            st.time_base,
        ));
    }
    0
}

/// `ff_interleaved_peek()`: first queued packet of `stream`.
#[must_use]
pub fn ff_interleaved_peek(ctx: &MuxContext, stream: i32) -> Option<&rustmpeg_util::AVPacket> {
    ctx.packet_buffer
        .iter()
        .find(|e| e.pkt.stream_index == stream)
        .map(|e| &e.pkt)
}
