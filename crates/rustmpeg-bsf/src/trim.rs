//! `trim` bitstream filter (`libavcodec/bsf/trim.c`, release/9.1).
//!
//! Keeps the packets (or the parts of packets) inside a `[start, end)` range
//! expressed on one axis per bound: presentation or decode timestamps, packet
//! indexes (consumed or exported), milliseconds or durations. Video is trimmed
//! on the timeline (timestamps shifted, duration reduced); audio is trimmed in
//! sample space through `AV_PKT_DATA_SKIP_SAMPLES` side data, leaving
//! timestamps untouched, and a skip reaching past a dropped packet is carried
//! to the next one.
//!
//! # Mapping onto the local filter model
//!
//! * Private options are constructor arguments, with the upstream defaults:
//!   `start` = `INT64_MIN`, `end` = `INT64_MAX`, `start_type`/`end_type` =
//!   [`TrimType::Pts`], `start_rel`/`end_rel` = false, `trim_packets` = true,
//!   `preroll` = false, `preroll_size` = 300.
//! * `AVBSFContext.time_base_in` is not part of the shared
//!   [`BitstreamFilter`] trait: set it with [`TrimBsf::input_time_base`]
//!   before `init`.
//! * [`BitstreamFilter::filter`] is one `av_bsf_receive_packet` step. The C
//!   filter sometimes returns a packet without consuming the buffered input
//!   (the preroll export chain); the port queues incoming packets and runs one
//!   step per call, which yields the same output sequence. Dropped packets
//!   return `AVERROR(EAGAIN)`, exactly like C.
//! * An empty input packet is the EOF signal (the local `av_bsf` convention):
//!   pending work is drained first, then `AVERROR_EOF` is returned, matching
//!   `ff_bsf_get_packet_ref()` after the buffer is empty.
//! * [`BitstreamFilter::flush`] is `trim_flush` (`trim_report` + reset).
//!   `trim_close`'s report is logging only, and its memory frees are Rust
//!   drops; `av_log` output is not modelled anywhere in this crate.
//!
//! # Traps (from the C implementation)
//!
//! * The start bound is anchored on the first packet *seen*, the end bound on
//!   the first packet that reaches the tail check (the first exported one,
//!   after its head trim).
//! * A `msec_*` bound is converted to the stream time base at init; an
//!   unrepresentable value is `AVERROR(ERANGE)`.
//! * An index end bound combined with `end_rel` counts exported packets
//!   (`end_bound.axis` is switched to `AXIS_OUT_INDEX` in init).
//! * `start_type` accepts only `pts`, `dts`, `pkt_index`, `msec_pt`, `msec_dt`
//!   (the duration types are end-only, like the C option range).

// Casts mirror the C implicit conversions of the original code (int <->
// size_t, signed <-> unsigned); values are in range by construction.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::struct_excessive_bools
)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::av_packet_new_side_data;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_codec_core::utils::av_get_audio_frame_duration2;
use rustmpeg_util::{
    AVPacket, AVRational, av_rescale_q, av_sat_add64,
    error::{AV_NOPTS_VALUE, AVERROR_EOF, averror},
    frame::pkt_flag,
};

/// `AV_PKT_DATA_SKIP_SAMPLES`: the `AVPacketSideDataType` enum value (11 in
/// 9.1 - note that `AV_FRAME_DATA_SKIP_SAMPLES` is the unrelated 9).
pub const AV_PKT_DATA_SKIP_SAMPLES: i32 = crate::side_data::AV_PKT_DATA_SKIP_SAMPLES;

/// `enum TrimType` (`bsf/trim.c`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TrimType {
    Pts = 0,
    Dts = 1,
    PktIndex = 2,
    MsecPt = 3,
    MsecDt = 4,
    DurTs = 5,
    DurTMsec = 6,
}

impl TrimType {
    /// `trim_types[type].axis`.
    fn axis(self) -> TrimAxis {
        match self {
            TrimType::Pts | TrimType::MsecPt | TrimType::DurTs | TrimType::DurTMsec => {
                TrimAxis::Pts
            }
            TrimType::Dts | TrimType::MsecDt => TrimAxis::Dts,
            TrimType::PktIndex => TrimAxis::Index,
        }
    }

    /// `trim_types[type].msec`.
    fn msec(self) -> bool {
        matches!(
            self,
            TrimType::MsecPt | TrimType::MsecDt | TrimType::DurTMsec
        )
    }

    /// `trim_types[type].relative`.
    fn relative(self) -> bool {
        matches!(self, TrimType::DurTs | TrimType::DurTMsec)
    }
}

/// `enum TrimAxis` (`bsf/trim.c`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TrimAxis {
    Pts,
    Dts,
    Index,
    OutIndex,
}

/// `TrimBound`.
#[derive(Clone, Copy, Debug)]
struct TrimBound {
    active: bool,
    axis: TrimAxis,
    relative: bool,
    offset: i64,
    value: i64,
    pending: bool,
}

impl Default for TrimBound {
    fn default() -> Self {
        Self {
            active: false,
            axis: TrimAxis::Pts,
            relative: false,
            offset: 0,
            value: 0,
            pending: false,
        }
    }
}

impl TrimBound {
    /// `bound_reset`.
    fn reset(&mut self) {
        self.value = self.offset;
        self.pending = self.relative;
    }

    /// `bound_resolve`.
    fn resolve(&mut self, reference: i64) -> Result<(), i32> {
        add_checked(&mut self.value, reference)?;
        self.pending = false;
        Ok(())
    }
}

/// `add_checked`: signed addition with the overflow check of the C code.
fn add_checked(acc: &mut i64, delta: i64) -> Result<(), i32> {
    if (delta > 0 && *acc > i64::MAX - delta) || (delta < 0 && *acc < i64::MIN - delta) {
        return Err(averror(34)); // AVERROR(ERANGE)
    }
    *acc += delta;
    Ok(())
}

/// `convert_checked`: `av_rescale_q` where a negative result means the
/// `INT64_MIN` "not representable" sentinel of the C code.
fn convert_checked(value: &mut i64, from: AVRational, to: AVRational) -> Result<(), i32> {
    let converted = av_rescale_q(*value, from, to);
    if converted < 0 {
        return Err(averror(34));
    }
    *value = converted;
    Ok(())
}

/// `packet_samples`: the samples a packet decodes to, zero when unknown.
fn packet_samples(par: &AVCodecParameters, pkt: &AVPacket) -> i64 {
    i64::from(av_get_audio_frame_duration2(par, pkt.size() as i32)).max(0)
}

/// `monotonic_axis`.
fn monotonic_axis(axis: TrimAxis) -> TrimAxis {
    if axis == TrimAxis::Pts {
        TrimAxis::Dts
    } else {
        axis
    }
}

/// `axis_is_time`.
fn axis_is_time(axis: TrimAxis) -> bool {
    matches!(axis, TrimAxis::Pts | TrimAxis::Dts)
}

/// The `trim` bitstream filter.
#[derive(Clone, Debug)]
pub struct TrimBsf {
    // ---- options ----
    start: i64,
    end: i64,
    start_type: TrimType,
    end_type: TrimType,
    start_rel: bool,
    end_rel: bool,
    trim_packets: bool,
    preroll: bool,
    preroll_size: i32,
    /// `AVBSFContext.time_base_in`.
    time_base_in: AVRational,

    // ---- context ----
    par_in: AVCodecParameters,

    start_bound: TrimBound,
    end_bound: TrimBound,

    audio: bool,
    pkt_idx: i64,
    out_idx: i64,
    skip_carry: i64,
    skip_reason: u8,

    preroll_fifo: Option<VecDeque<AVPacket>>,
    pending: Option<AVPacket>,
    preroll_full: bool,

    nb_exported: i64,
    last_pts: i64,
    last_dts: i64,
    last_key: bool,

    /// The buffered input packet (C `FFBSFContext.buffer_pkt`): the caller
    /// repeats the same packet while the filter yields preroll exports.
    buffer_pkt: Option<AVPacket>,
    /// The last call consumed the buffered packet and produced an output; the
    /// next call is the following `av_bsf_receive_packet` (EAGAIN).
    input_consumed: bool,
}

impl Default for TrimBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl TrimBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            start: i64::MIN,
            end: i64::MAX,
            start_type: TrimType::Pts,
            end_type: TrimType::Pts,
            start_rel: false,
            end_rel: false,
            trim_packets: true,
            preroll: false,
            preroll_size: 300,
            time_base_in: AVRational::new(0, 1),
            par_in: AVCodecParameters::default(),
            start_bound: TrimBound::default(),
            end_bound: TrimBound::default(),
            audio: false,
            pkt_idx: 0,
            out_idx: 0,
            skip_carry: 0,
            skip_reason: 0,
            preroll_fifo: None,
            pending: None,
            preroll_full: false,
            nb_exported: 0,
            last_pts: AV_NOPTS_VALUE,
            last_dts: AV_NOPTS_VALUE,
            last_key: false,
            buffer_pkt: None,
            input_consumed: false,
        }
    }

    /// `start` option (default `INT64_MIN`).
    #[must_use]
    pub fn start(mut self, start: i64) -> Self {
        self.start = start;
        self
    }

    /// `start_type` option (default [`TrimType::Pts`]).
    #[must_use]
    pub fn start_type(mut self, start_type: TrimType) -> Self {
        self.start_type = start_type;
        self
    }

    /// `start_rel` option (default false).
    #[must_use]
    pub fn start_rel(mut self, start_rel: bool) -> Self {
        self.start_rel = start_rel;
        self
    }

    /// `end` option (default `INT64_MAX`).
    #[must_use]
    pub fn end(mut self, end: i64) -> Self {
        self.end = end;
        self
    }

    /// `end_type` option (default [`TrimType::Pts`]).
    #[must_use]
    pub fn end_type(mut self, end_type: TrimType) -> Self {
        self.end_type = end_type;
        self
    }

    /// `end_rel` option (default false).
    #[must_use]
    pub fn end_rel(mut self, end_rel: bool) -> Self {
        self.end_rel = end_rel;
        self
    }

    /// `trim_packets` option (default true).
    #[must_use]
    pub fn trim_packets(mut self, trim_packets: bool) -> Self {
        self.trim_packets = trim_packets;
        self
    }

    /// `preroll` option (default false).
    #[must_use]
    pub fn preroll(mut self, preroll: bool) -> Self {
        self.preroll = preroll;
        self
    }

    /// `preroll_size` option (default 300).
    #[must_use]
    pub fn preroll_size(mut self, preroll_size: i32) -> Self {
        self.preroll_size = preroll_size;
        self
    }

    /// `AVBSFContext.time_base_in` (not part of the shared trait).
    #[must_use]
    pub fn input_time_base(mut self, time_base: AVRational) -> Self {
        self.time_base_in = time_base;
        self
    }

    /// Number of packets exported so far (`s->nb_exported`).
    #[must_use]
    pub fn nb_exported(&self) -> i64 {
        self.nb_exported
    }

    /// `packet_axis`.
    fn packet_axis(&self, pkt: &AVPacket, axis: TrimAxis) -> i64 {
        match axis {
            TrimAxis::Pts => pkt.pts,
            TrimAxis::Dts => pkt.dts,
            TrimAxis::OutIndex => self.out_idx,
            TrimAxis::Index => self.pkt_idx,
        }
    }

    /// `time_base_to_samples`.
    fn time_base_to_samples(&self, value: &mut i64) -> Result<(), i32> {
        convert_checked(
            value,
            self.time_base_in,
            AVRational::new(1, self.par_in.sample_rate),
        )
    }

    /// `samples_to_time_base`.
    fn samples_to_time_base(&self, value: &mut i64) -> Result<(), i32> {
        convert_checked(
            value,
            AVRational::new(1, self.par_in.sample_rate),
            self.time_base_in,
        )
    }

    /// `packet_skip_consumed`.
    fn packet_skip_consumed(&self, pkt: &AVPacket) -> i64 {
        let nb_samples = packet_samples(&self.par_in, pkt);
        if nb_samples > 0 {
            return nb_samples;
        }
        let nb_samples = av_rescale_q(
            pkt.duration,
            self.time_base_in,
            AVRational::new(1, self.par_in.sample_rate),
        );
        nb_samples.max(0)
    }

    /// `packet_span`.
    fn packet_span(&self, pkt: &AVPacket, axis: TrimAxis) -> Result<i64, i32> {
        if !axis_is_time(axis) {
            return Ok(0);
        }
        if self.audio {
            let mut span = packet_samples(&self.par_in, pkt);
            self.samples_to_time_base(&mut span)?;
            return Ok(span);
        }
        Ok(pkt.duration.max(0))
    }

    /// `trim_head`: how much of the packet lies before the start bound,
    /// `AVERROR(EAGAIN)` when all of it does.
    fn trim_head(&mut self, pkt: &AVPacket, head: &mut i64) -> Result<(), i32> {
        if !self.start_bound.active {
            return Ok(());
        }

        let v = self.packet_axis(pkt, self.start_bound.axis);
        if v == AV_NOPTS_VALUE {
            return Err(AVERROR_EAGAIN);
        }

        if self.start_bound.pending {
            self.start_bound.resolve(v)?;
        }

        if v >= self.start_bound.value {
            return Ok(());
        }

        let span = self.packet_span(pkt, self.start_bound.axis)?;
        if !self.trim_packets || av_sat_add64(v, span) <= self.start_bound.value {
            return Err(AVERROR_EAGAIN);
        }
        *head = self.start_bound.value - v;

        Ok(())
    }

    /// `trim_tail`: how much of the packet lies past the end bound, measured
    /// from `head`.
    fn trim_tail(&mut self, pkt: &AVPacket, head: i64, tail: &mut i64) -> Result<(), i32> {
        if !self.end_bound.active {
            return Ok(());
        }

        if self.end_bound.pending {
            let mut reference = self.packet_axis(pkt, self.end_bound.axis);
            if reference == AV_NOPTS_VALUE {
                return Err(AVERROR_EAGAIN);
            }
            if axis_is_time(self.end_bound.axis) {
                add_checked(&mut reference, head)?;
            }
            self.end_bound.resolve(reference)?;
        }

        let v = self.packet_axis(pkt, monotonic_axis(self.end_bound.axis));
        if v != AV_NOPTS_VALUE && v >= self.end_bound.value {
            return Err(AVERROR_EOF);
        }

        let v = self.packet_axis(pkt, self.end_bound.axis);
        if v == AV_NOPTS_VALUE {
            return Err(AVERROR_EAGAIN);
        }

        if v >= self.end_bound.value {
            return Err(AVERROR_EAGAIN);
        }

        if self.trim_packets {
            let span = self.packet_span(pkt, self.end_bound.axis)?;
            let past = av_sat_add64(v, span);
            if past > self.end_bound.value {
                *tail = past - self.end_bound.value;
            }
        }

        Ok(())
    }

    /// The `drop:` label of `trim_audio`.
    fn trim_audio_drop(&mut self, pkt: &AVPacket, head: i64, head_reason: u8) -> Result<(), i32> {
        if head > 0 {
            let consumed = self.packet_skip_consumed(pkt);
            if consumed <= 0 {
                return Err(averror(22)); // AVERROR(EINVAL)
            }
            self.skip_carry = (head - consumed).max(0);
            self.skip_reason = if self.skip_carry != 0 { head_reason } else { 0 };
        }
        Err(AVERROR_EAGAIN)
    }

    /// `trim_audio`: trim through skip samples side data.
    fn trim_audio(&mut self, pkt: &mut AVPacket, mut head: i64, keep: bool) -> Result<(), i32> {
        let nb_samples = packet_samples(&self.par_in, pkt);
        let mut tail = 0i64;
        let mut trimming = head != 0;
        let mut head_reason = 0u8;
        let mut tail_reason = 0u8;

        // av_packet_get_side_data(AV_PKT_DATA_SKIP_SAMPLES, &size)
        let side: Option<Vec<u8>> = pkt
            .side_data
            .iter()
            .find(|(ty, _)| *ty == AV_PKT_DATA_SKIP_SAMPLES)
            .map(|(_, data)| data.clone());
        let side_size = side.as_ref().map_or(0, Vec::len);

        self.time_base_to_samples(&mut head)?;

        let mut input_head = self.skip_carry;
        let mut input_reason = self.skip_reason;

        if let Some(side) = &side {
            if side_size >= 8 && rl32_at(side, 0) != 0 {
                input_head = i64::from(rl32_at(side, 0));
                input_reason = if side_size >= 10 { side[8] } else { 0 };
            }
        }

        if input_head >= head {
            head = input_head;
            head_reason = input_reason;
        }

        if !keep || (trimming && nb_samples > 0 && head >= nb_samples) {
            return self.trim_audio_drop(pkt, head, head_reason);
        }

        let mut anchor = head;
        self.samples_to_time_base(&mut anchor)?;

        match self.trim_tail(pkt, anchor, &mut tail) {
            Ok(()) => {}
            Err(e) if e == AVERROR_EAGAIN => {
                return self.trim_audio_drop(pkt, head, head_reason);
            }
            Err(e) => return Err(e),
        }

        trimming |= tail != 0;
        self.time_base_to_samples(&mut tail)?;
        if let Some(side) = &side {
            if side_size >= 8 && i64::from(rl32_at(side, 4)) >= tail {
                tail = i64::from(rl32_at(side, 4));
                tail_reason = if side_size >= 10 { side[9] } else { 0 };
            }
        }

        if trimming && nb_samples > 0 && head >= nb_samples - tail {
            return self.trim_audio_drop(pkt, head, head_reason);
        }

        self.skip_carry = 0;
        self.skip_reason = 0;

        if head == 0 && tail == 0 {
            return Ok(());
        }

        if head > i64::from(u32::MAX) || tail > i64::from(u32::MAX) {
            return Err(averror(34)); // AVERROR(ERANGE)
        }

        let need_new = match pkt
            .side_data
            .iter()
            .find(|(ty, _)| *ty == AV_PKT_DATA_SKIP_SAMPLES)
        {
            Some((_, data)) => data.len() < 10,
            None => true,
        };
        if need_new && av_packet_new_side_data(pkt, AV_PKT_DATA_SKIP_SAMPLES, 10).is_none() {
            return Err(averror(12)); // AVERROR(ENOMEM)
        }
        let data = &mut pkt
            .side_data
            .iter_mut()
            .find(|(ty, _)| *ty == AV_PKT_DATA_SKIP_SAMPLES)
            .expect("skip samples side data")
            .1;
        data[0..4].copy_from_slice(&(head as u32).to_le_bytes());
        data[4..8].copy_from_slice(&(tail as u32).to_le_bytes());
        data[8] = head_reason;
        data[9] = tail_reason;

        Ok(())
    }

    /// `trim_shift`: trim on the timeline.
    fn trim_shift(&mut self, pkt: &mut AVPacket, head: i64) -> Result<(), i32> {
        let mut tail = 0i64;

        self.trim_tail(pkt, head, &mut tail)?;

        if head == 0 && tail == 0 {
            return Ok(());
        }

        if head >= pkt.duration.wrapping_sub(tail) {
            return Err(AVERROR_EAGAIN);
        }

        if pkt.pts != AV_NOPTS_VALUE {
            add_checked(&mut pkt.pts, head)?;
        }
        if pkt.dts != AV_NOPTS_VALUE {
            add_checked(&mut pkt.dts, head)?;
        }
        pkt.duration = pkt.duration.wrapping_sub(head).wrapping_sub(tail);

        Ok(())
    }

    /// `preroll_clear`.
    fn preroll_clear(&mut self) {
        if let Some(fifo) = &mut self.preroll_fifo {
            fifo.clear();
        }
    }

    /// `preroll_export`: pop one held packet, or the pending one.
    fn preroll_export(&mut self) -> AVPacket {
        if let Some(held) = self.preroll_fifo.as_mut().and_then(VecDeque::pop_front) {
            let mut out = held;
            out.flags |= pkt_flag::DISCARD;
            return out;
        }
        self.pending.take().unwrap_or_default()
    }

    /// `preroll_hold`: keep a packet for preroll; always `AVERROR(EAGAIN)`.
    fn preroll_hold(&mut self, pkt: &mut AVPacket) -> Result<(), i32> {
        if self.preroll_full {
            return Err(AVERROR_EAGAIN);
        }
        let fifo = self.preroll_fifo.as_mut().expect("preroll fifo");
        if fifo.len() >= self.preroll_size as usize {
            // av_fifo_write() failed with AVERROR(ENOSPC): the packet is
            // restored and the whole group is dropped.
            self.preroll_clear();
            self.preroll_full = true;
            return Err(AVERROR_EAGAIN);
        }
        let held = std::mem::take(pkt);
        fifo.push_back(held);
        Err(AVERROR_EAGAIN)
    }

    /// `packet_exported` (the logging of the C code is not modelled).
    fn packet_exported(&mut self, pkt: &AVPacket) {
        self.last_pts = pkt.pts;
        self.last_dts = pkt.dts;
        self.last_key = pkt.flags & pkt_flag::KEY != 0;
        self.nb_exported += 1;
    }

    /// One `trim_filter` call after `ff_bsf_get_packet_ref` succeeded.
    fn process(&mut self, mut pkt: AVPacket) -> Result<AVPacket, i32> {
        let mut head = 0i64;

        if self.preroll_fifo.is_some() && pkt.flags & pkt_flag::KEY != 0 {
            self.preroll_clear();
            self.preroll_full = false;
        }

        let mut ret = self.trim_head(&pkt, &mut head);

        if self.audio && (ret.is_ok() || ret == Err(AVERROR_EAGAIN)) {
            let keep = ret.is_ok();
            ret = self.trim_audio(&mut pkt, head, keep);
        } else if ret.is_ok() {
            ret = self.trim_shift(&mut pkt, head);
        } else if ret == Err(AVERROR_EAGAIN) && self.preroll_fifo.is_some() {
            ret = self.preroll_hold(&mut pkt);
        }

        self.pkt_idx += 1;
        ret?;

        self.out_idx += 1;
        if self
            .preroll_fifo
            .as_ref()
            .is_some_and(|fifo| !fifo.is_empty())
        {
            self.pending = Some(pkt);
            let out = self.preroll_export();
            self.packet_exported(&out);
            return Ok(out);
        }

        self.packet_exported(&pkt);

        Ok(pkt)
    }

    /// One step of the C receive loop: export a pending preroll packet, else
    /// consume one buffered input, else `AVERROR(EAGAIN)`.
    ///
    /// After a call that consumed the buffered packet and produced an output,
    /// the next call is a receive with nothing buffered: it returns
    /// `AVERROR(EAGAIN)` once (the caller may then hand in the next packet).
    fn step(&mut self) -> Result<Option<AVPacket>, i32> {
        if self.pending.is_some() {
            let out = self.preroll_export();
            self.packet_exported(&out);
            return Ok(Some(out));
        }
        if self.input_consumed {
            self.input_consumed = false;
            return Err(AVERROR_EAGAIN);
        }
        match self.buffer_pkt.take() {
            Some(pkt) => {
                let out = self.process(pkt)?;
                self.input_consumed = true;
                Ok(Some(out))
            }
            None => Err(AVERROR_EAGAIN),
        }
    }

    /// EOF handling: drain a pending preroll packet, then report
    /// `AVERROR_EOF` (C `ff_bsf_get_packet_ref` at EOF).
    fn drain_eof(&mut self) -> Result<Option<AVPacket>, i32> {
        if self.pending.is_some() {
            let out = self.preroll_export();
            self.packet_exported(&out);
            return Ok(Some(out));
        }
        // ff_bsf_get_packet_ref() checks eof before the buffer, so a packet
        // still buffered at EOF is discarded.
        self.buffer_pkt = None;
        Err(AVERROR_EOF)
    }

    /// `trim_reset`: runtime state derived from the options.
    fn trim_reset(&mut self) {
        self.start_bound.reset();
        self.end_bound.reset();

        self.pkt_idx = 0;
        self.out_idx = 0;
        self.nb_exported = 0;
        self.skip_carry = 0;
        self.skip_reason = 0;

        self.preroll_clear();
        self.pending = None;
        self.preroll_full = false;

        // av_bsf_flush() unrefs the buffered packet.
        self.buffer_pkt = None;
        self.input_consumed = false;
    }

    /// `bound_init`.
    fn bound_init(
        bound: &mut TrimBound,
        active: bool,
        value: i64,
        ty: TrimType,
        rel: bool,
        time_base_in: AVRational,
    ) -> Result<(), i32> {
        bound.active = active;
        if !active {
            return Ok(());
        }

        bound.axis = ty.axis();
        bound.relative = rel || ty.relative();

        if ty.relative() && value < 0 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        let mut value = value;
        if ty.msec() {
            let ts = av_rescale_q(value, AVRational::new(1, 1000), time_base_in);
            if ts == i64::MIN {
                return Err(averror(34)); // AVERROR(ERANGE)
            }
            value = ts;
        }

        bound.offset = value;

        Ok(())
    }

    /// `trim_init`.
    fn trim_init(&mut self) -> Result<(), i32> {
        if self.start == i64::MIN && self.end == i64::MAX {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        // start_type range is 0..TRIM_MSEC_DT, end_type 0..TRIM_DUR_T_MSEC.
        if matches!(self.start_type, TrimType::DurTs | TrimType::DurTMsec) {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        Self::bound_init(
            &mut self.start_bound,
            self.start != i64::MIN,
            self.start,
            self.start_type,
            self.start_rel,
            self.time_base_in,
        )?;
        Self::bound_init(
            &mut self.end_bound,
            self.end != i64::MAX,
            self.end,
            self.end_type,
            self.end_rel,
            self.time_base_in,
        )?;

        if self.end_bound.axis == TrimAxis::Index && self.end_bound.relative {
            self.end_bound.axis = TrimAxis::OutIndex;
        }

        if self.trim_packets && self.par_in.codec_type == AVMEDIA_TYPE_AUDIO {
            if self.par_in.sample_rate <= 0
                || self.time_base_in.num <= 0
                || self.time_base_in.den <= 0
            {
                return Err(averror(22)); // AVERROR(EINVAL)
            }
            self.audio = true;
        }

        if self.preroll && self.start_bound.active && self.par_in.codec_type == AVMEDIA_TYPE_VIDEO {
            self.preroll_fifo = Some(VecDeque::new());
        }

        self.trim_reset();

        Ok(())
    }
}

/// `AV_RL32(buf + off)` with the caller's bound check (zero fill past the
/// end, like the padded C side data buffer).
fn rl32_at(buf: &[u8], off: usize) -> u32 {
    let b = |i: usize| u32::from(buf.get(off + i).copied().unwrap_or(0));
    b(0) | (b(1) << 8) | (b(2) << 16) | (b(3) << 24)
}

impl BitstreamFilter for TrimBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par_in = par.clone();
        self.trim_init()
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if packet.buf.is_none() && packet.side_data.is_empty() {
            // av_bsf_send_packet(NULL): EOF.
            return self.drain_eof();
        }
        if !self.input_consumed && self.buffer_pkt.is_none() {
            self.buffer_pkt = Some(packet.clone());
        }
        self.step()
    }

    /// `trim_flush`: the closing report (logging only) and a full reset.
    fn flush(&mut self) {
        self.trim_reset();
    }

    fn name(&self) -> &'static str {
        "trim"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_PCM_S16LE};
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    fn audio_par() -> AVCodecParameters {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout::from_mask(0x4);
        par.block_align = 2;
        par.bits_per_coded_sample = 16;
        par
    }

    fn video_par() -> AVCodecParameters {
        AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264)
    }

    fn audio_pkt(pts: i64, size: usize) -> AVPacket {
        let mut pkt = AVPacket::new(&vec![0u8; size]);
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.duration = 4096;
        pkt
    }

    fn skip_side(head: u32, tail: u32, head_reason: u8, tail_reason: u8) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&head.to_le_bytes());
        v.extend_from_slice(&tail.to_le_bytes());
        v.push(head_reason);
        v.push(tail_reason);
        v
    }

    fn fresh(bsf: &mut TrimBsf, par: &AVCodecParameters) {
        bsf.init(par).unwrap();
    }

    #[test]
    fn start_or_end_required() {
        let mut bsf = TrimBsf::new().input_time_base(AVRational::new(1, 90000));
        assert_eq!(bsf.init(&video_par()).unwrap_err(), averror(22));
    }

    #[test]
    fn duration_type_is_end_only() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 90000))
            .start(1)
            .start_type(TrimType::DurTs);
        assert_eq!(bsf.init(&video_par()).unwrap_err(), averror(22));
    }

    #[test]
    fn input_skip_reason_wins_over_trim_head() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 48000))
            .start(10);
        fresh(&mut bsf, &audio_par());

        let mut pkt = audio_pkt(0, 8192);
        pkt.side_data
            .push((AV_PKT_DATA_SKIP_SAMPLES, skip_side(100, 0, 3, 0)));
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(
            out.side_data,
            vec![(AV_PKT_DATA_SKIP_SAMPLES, skip_side(100, 0, 3, 0))]
        );
    }

    #[test]
    fn skip_carries_across_a_dropped_packet() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 48000))
            .start(100);
        fresh(&mut bsf, &audio_par());

        let mut first = audio_pkt(0, 8192);
        first
            .side_data
            .push((AV_PKT_DATA_SKIP_SAMPLES, skip_side(5000, 0, 7, 0)));
        assert_eq!(bsf.filter(&first).unwrap_err(), AVERROR_EAGAIN);

        let second = audio_pkt(4096, 8192);
        let out = bsf.filter(&second).unwrap().unwrap();
        assert_eq!(
            out.side_data,
            vec![(AV_PKT_DATA_SKIP_SAMPLES, skip_side(904, 0, 7, 0))]
        );
    }

    #[test]
    fn input_discard_padding_wins_over_trim_tail() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 48000))
            .end(100);
        fresh(&mut bsf, &audio_par());

        let mut pkt = audio_pkt(0, 8192);
        pkt.side_data
            .push((AV_PKT_DATA_SKIP_SAMPLES, skip_side(0, 4000, 0, 4)));
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(
            out.side_data,
            vec![(AV_PKT_DATA_SKIP_SAMPLES, skip_side(0, 4000, 0, 4))]
        );
    }

    #[test]
    fn preroll_exports_held_packets_before_the_first_in_range() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 1000))
            .start(5000)
            .preroll(true);
        fresh(&mut bsf, &video_par());

        for i in 0..5 {
            let mut pkt = audio_pkt(i * 1000, 10);
            pkt.duration = 1000;
            pkt.flags = if i == 0 { pkt_flag::KEY } else { 0 };
            assert_eq!(bsf.filter(&pkt).unwrap_err(), AVERROR_EAGAIN);
        }

        let mut in_range = audio_pkt(5000, 10);
        in_range.duration = 1000;
        let mut exported = Vec::new();
        loop {
            match bsf.filter(&in_range) {
                Ok(Some(out)) => exported.push(out),
                Err(AVERROR_EAGAIN) => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(exported.len(), 6);
        for (i, out) in exported.iter().take(5).enumerate() {
            assert_eq!(out.pts, i as i64 * 1000);
            assert_ne!(out.flags & pkt_flag::DISCARD, 0, "held packet {i}");
        }
        assert_eq!(exported[5].pts, 5000);
        assert_eq!(exported[5].flags & pkt_flag::DISCARD, 0);
    }

    #[test]
    fn preroll_overflow_drops_the_group() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 1000))
            .start(5000)
            .preroll(true)
            .preroll_size(1);
        fresh(&mut bsf, &video_par());

        let mut pkt = audio_pkt(0, 10);
        pkt.duration = 1000;
        assert_eq!(bsf.filter(&pkt).unwrap_err(), AVERROR_EAGAIN);

        // fifo full: this packet (and the held one) are dropped
        let mut pkt = audio_pkt(1000, 10);
        pkt.duration = 1000;
        assert_eq!(bsf.filter(&pkt).unwrap_err(), AVERROR_EAGAIN);

        let mut pkt = audio_pkt(5000, 10);
        pkt.duration = 1000;
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.pts, 5000);
        assert_eq!(out.flags & pkt_flag::DISCARD, 0);
    }

    #[test]
    fn drain_is_eof() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 1000))
            .start(1);
        fresh(&mut bsf, &video_par());
        let empty = rustmpeg_codec_core::packet::av_packet_alloc();
        assert_eq!(bsf.filter(&empty).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn flush_resets_the_bounds() {
        let mut bsf = TrimBsf::new()
            .input_time_base(AVRational::new(1, 1000))
            .start(1500)
            .start_rel(true);
        fresh(&mut bsf, &video_par());

        // The relative start resolves against this packet: 0 + 1500.
        let mut pkt = audio_pkt(0, 10);
        pkt.duration = 1000;
        assert_eq!(bsf.filter(&pkt).unwrap_err(), AVERROR_EAGAIN);
        bsf.flush();

        // After the flush the bound is pending again and resolves against the
        // next packet: 1000 + 1500, so head = 1500.
        let mut pkt = audio_pkt(1000, 10);
        pkt.duration = 3000;
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.pts, 2500);
        assert_eq!(out.duration, 1500);
    }
}
