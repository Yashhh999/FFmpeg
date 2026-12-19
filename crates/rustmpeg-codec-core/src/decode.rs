//! Generic decoding core - literal port of `libavcodec/decode.c`
//! (`FFmpeg` release/9.1).
//!
//! # Coverage
//!
//! * The send/receive state machine: `avcodec_send_packet()`,
//!   `avcodec_receive_frame()`, `ff_decode_receive_frame()`,
//!   `decode_receive_frame_internal()`, `ff_decode_receive_frame_internal()`,
//!   `decode_simple_receive_frame()` and `decode_simple_internal()` with the
//!   `avci->in_pkt` / `avci->buffer_pkt` / `avci->buffer_frame` buffering,
//!   `AVERROR(EAGAIN)` backpressure, `AVERROR_EOF` once draining is done and
//!   the `AV_CODEC_CAP_DELAY` drain semantics.
//! * `ff_decode_get_packet()`, `apply_param_change()`,
//!   `extract_packet_props()`, `guess_correct_pts()`, `discard_samples()`
//!   (skip/padding side data), `fill_frame_props()`, `frame_validate()`,
//!   `apply_cropping()`.
//! * The get-buffer/refcount helpers that the local `AVFrame` model can
//!   express: `ff_get_buffer()`, `avcodec_default_get_buffer2()`,
//!   `ff_reget_buffer()` (plus its `reget_buffer_internal()`),
//!   `ff_decode_frame_props()`, `ff_decode_frame_props_from_pkt()` and the
//!   packet-to-frame side-data mapping (`ff_sd_global_map` from
//!   `avcodec.c` and the local map of `decode.c`).
//! * `ff_decode_preinit()` (state part) and `ff_decode_flush_buffers()`.
//!
//! # Mapping onto the local codec model
//!
//! The C decode callback `codec->cb.decode(avctx, frame, &got_frame, pkt)` is
//! mapped onto [`crate::traits::Decoder::send_packet`] followed by
//! [`crate::traits::Decoder::receive_frame`]. The trait API transfers a whole packet per
//! call, so `consumed` is the packet size when `send_packet` succeeds (C
//! decoders may consume a prefix and get called again with the remainder -
//! that partial-consumption path is ported but unreachable through the
//! traits). An empty C packet (flush) is `send_packet(None)`.
//!
//! # Documented limits
//!
//! * Bitstream filters (`avci->bsf`) are not modeled: `buffer_pkt` is handed
//!   directly to the decoder and an empty packet signals drain EOF, which is
//!   the identity-filter behaviour of `ff_decode_get_packet()`.
//! * `FF_CODEC_CB_TYPE_RECEIVE_FRAME` decoders and frame threading are not
//!   modeled; every local [`Decoder`] uses the simple decode API path.
//! * Hardware acceleration (`get_format`, hwaccel frames, `ff_get_format`,
//!   `ff_decode_get_hw_frames_ctx`), LCEVC, ICC/LCMS2 colour detection,
//!   subtitle decoding and the post-process/private-ref hooks of
//!   `FrameDecodeData` are not modeled. `ff_attach_decode_data()` is a
//!   documented no-op.
// * `avctx->coded_side_data` / `decoded_side_data` do not exist in the local
//     `AVCodecContext`, so `ff_decode_frame_props()` only maps the side data
//     attached to the last packet.
//! * `AVPacket` has no `opaque`/`opaque_ref`, so the `AV_CODEC_FLAG_COPY_OPAQUE`
//!   branch of `ff_decode_frame_props_from_pkt()` cannot copy them; the
//!   `AV_PKT_DATA_EXIF` special case is copied verbatim instead of being
//!   parsed into frame metadata / a display matrix.
//! * `avctx->max_samples` is read from the `max_samples` option; the
//!   `ff_get_buffer()` audio check uses it exactly like C.
//! * `av_assert0()` sites are modeled as `AVERROR_BUG` returns instead of
//!   process aborts (the same convention as `avcodec.rs`).
//! * `av_samples_copy()` / `av_samples_set_silence()` skip out-of-range
//!   planes instead of performing C's unchecked pointer arithmetic.
//! * `STRIDE_ALIGN` is the x86-64 oracle value 64 (AVX-512 build).
//!
//! # Traps
//!
//! * `AVERROR(EAGAIN)` (`-11`) is both a normal backpressure result and, in
//!   `discard_samples()`, the "whole frame was discarded" signal; the C code
//!   converts it to 0 after the discard bookkeeping and so does this port.
//! * `last_pkt_props` is a property-only copy (no payload), like
//!   `av_packet_copy_props()`.
//! * `frame_validate()` accepts an audio frame with an empty UNSPEC layout,
//!   because `av_channel_layout_check()` only rejects negative channel
//!   counts for that order.

// Casts mirror the C implicit conversions of the original code
// (int <-> int64_t <-> size_t <-> unsigned); values are in range by
// construction or the conversion is exactly the C one.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_lines
)]

use rustmpeg_util::frame::{
    av_frame_get_side_data, av_frame_is_writable, av_frame_remove_side_data, frame_crop,
    frame_flag, frame_side_data, pkt_flag,
};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVFrame, AVPacket, AVRational, av_frame_apply_cropping, av_frame_copy,
    av_frame_get_buffer, av_frame_move_ref, av_frame_unref, av_get_bytes_per_sample,
    av_pix_fmt_count_planes, av_pix_fmt_desc_get, av_rescale_q, av_sample_fmt_is_planar,
    av_sat_add64, av_sat_sub64, averror,
};
use rustmpeg_util::{AVERROR_BUG, AVERROR_EOF};

use crate::avcodec::{
    AV_EF_EXPLODE, AV_PKT_DATA_3D_REFERENCE_DISPLAYS, AV_PKT_DATA_A53_CC, AV_PKT_DATA_AFD,
    AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT, AV_PKT_DATA_AUDIO_SERVICE_TYPE,
    AV_PKT_DATA_CONTENT_LIGHT_LEVEL, AV_PKT_DATA_DISPLAYMATRIX,
    AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5, AV_PKT_DATA_DYNAMIC_HDR10_PLUS, AV_PKT_DATA_EXIF,
    AV_PKT_DATA_GAIN_MAP_PARAMS, AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
    AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
    AV_PKT_DATA_ICC_PROFILE, AV_PKT_DATA_LCEVC, AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
    AV_PKT_DATA_PARAM_CHANGE, AV_PKT_DATA_REPLAYGAIN, AV_PKT_DATA_S12M_TIMECODE,
    AV_PKT_DATA_SKIP_SAMPLES, AV_PKT_DATA_SPHERICAL, AV_PKT_DATA_STEREO3D,
    AV_PKT_DATA_STRINGS_METADATA, AVALPHA_MODE_UNSPECIFIED, AVCHROMA_LOC_UNSPECIFIED,
    AVCOL_PRI_UNSPECIFIED, AVCOL_RANGE_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_UNSPECIFIED,
    AVCodecContext, AVCodecInstance, AVCodecInternal, AVCodecKind, av_channel_layout_check,
    av_image_check_sar, av_image_check_size2,
};
use crate::codec_desc::{AV_CODEC_PROP_INTRA_ONLY, avcodec_descriptor_get};
use crate::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use crate::traits::AVERROR_EAGAIN;

// ---------------------------------------------------------------------------
// ABI constants (libavcodec/avcodec.h, codec.h, defs.h) not already in
// avcodec.rs.
// ---------------------------------------------------------------------------

/// `AV_CODEC_CAP_DR1` (codec.h).
pub const AV_CODEC_CAP_DR1: i64 = 1 << 1;
/// `AV_CODEC_CAP_SMALL_LAST_FRAME` (codec.h).
pub const AV_CODEC_CAP_SMALL_LAST_FRAME: i64 = 1 << 6;
/// `AV_CODEC_CAP_PARAM_CHANGE` (codec.h).
pub const AV_CODEC_CAP_PARAM_CHANGE: i64 = 1 << 14;
/// `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE` (codec.h).
pub const AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE: i64 = 1 << 20;

/// `AV_GET_BUFFER_FLAG_REF` (avcodec.h).
pub const AV_GET_BUFFER_FLAG_REF: i32 = 1 << 0;
/// `FF_REGET_BUFFER_FLAG_READONLY` (decode.h).
pub const FF_REGET_BUFFER_FLAG_READONLY: i32 = 1;
/// `STRIDE_ALIGN` (internal.h, x86-64 oracle build: 64).
pub const STRIDE_ALIGN: i32 = 64;
/// `AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE` (defs.h).
pub const AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE: u32 = 4;
/// `AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS` (defs.h).
pub const AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS: u32 = 8;

// ---------------------------------------------------------------------------
// AVPacket helpers (libavcodec/packet.c) as far as the local model needs.
// ---------------------------------------------------------------------------

/// `av_packet_alloc()` + `get_packet_defaults()`.
#[must_use]
pub fn av_packet_alloc() -> AVPacket {
    AVPacket {
        buf: None,
        offset: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        stream_index: 0,
        flags: 0,
        pos: -1,
        time_base: AVRational::new(0, 1),
        side_data: Vec::new(),
    }
}

/// `av_packet_unref()`: free side data and the payload, restore defaults.
pub fn av_packet_unref(pkt: &mut AVPacket) {
    *pkt = av_packet_alloc();
}

/// `AVPACKET_IS_EMPTY()` (packet_internal.h): no data pointer and no side
/// data. In the local model the data pointer is `buf.is_some()`.
#[must_use]
pub fn avpacket_is_empty(pkt: &AVPacket) -> bool {
    pkt.buf.is_none() && pkt.side_data.is_empty()
}

/// C `pkt->data != NULL` (a zero-size packet with an allocated payload still
/// has a data pointer).
#[must_use]
pub fn avpacket_has_data(pkt: &AVPacket) -> bool {
    pkt.buf.is_some()
}

/// `av_packet_ref()`: the local `AVPacket` clone is exactly a refcount bump of
/// the payload plus a copy of the properties and side data.
///
/// # Errors
///
/// Always `Ok` in this port; C can return `AVERROR(ENOMEM)` when it has to
/// allocate for a non-refcounted packet.
pub fn av_packet_ref(dst: &mut AVPacket, src: &AVPacket) -> Result<(), i32> {
    *dst = src.clone();
    Ok(())
}

/// `av_packet_move_ref()`: move everything, reset the source.
pub fn av_packet_move_ref(dst: &mut AVPacket, src: &mut AVPacket) {
    *dst = std::mem::replace(src, av_packet_alloc());
}

// ---------------------------------------------------------------------------
// DecodeContext (decode.c)
// ---------------------------------------------------------------------------

/// C `DecodeContext` fields (the `AVCodecInternal` base lives in
/// [`crate::avcodec::AVCodecInternal`]).
#[derive(Clone, Debug)]
pub struct DecodeContext {
    /// Set to `AV_FRAME_FLAG_KEY` for intra-only formats.
    pub intra_only_flag: i32,
    /// `AV_PICTURE_TYPE_I` for intra-only video, else NONE.
    pub initial_pict_type: i32,
    /// Prevents an infinite loop on errors while draining.
    pub nb_draining_errors: i32,
    /// The caller submitted a NULL packet.
    pub draining_started: bool,
    /// Number of incorrect PTS values so far.
    pub pts_correction_num_faulty_pts: i64,
    /// Number of incorrect DTS values so far.
    pub pts_correction_num_faulty_dts: i64,
    /// PTS of the last frame.
    pub pts_correction_last_pts: i64,
    /// DTS of the last frame.
    pub pts_correction_last_dts: i64,
    /// Which side data types prefer user-supplied data.
    pub side_data_pref_mask: u64,
}

impl DecodeContext {
    /// Zeroed context with the C `INT64_MIN` correction seeds.
    #[must_use]
    pub fn new() -> Self {
        Self {
            intra_only_flag: 0,
            initial_pict_type: 0,
            nb_draining_errors: 0,
            draining_started: false,
            pts_correction_num_faulty_pts: 0,
            pts_correction_num_faulty_dts: 0,
            pts_correction_last_pts: i64::MIN,
            pts_correction_last_dts: i64::MIN,
            side_data_pref_mask: 0,
        }
    }
}

impl Default for DecodeContext {
    fn default() -> Self {
        Self::new()
    }
}

/// State part of `ff_decode_preinit()`: intra-only flags and PTS-correction
/// seeds. Bitstream filters, `sub_charenc`, side-data preferences, the
//  progress-frame pool and lowres clamping are not modeled (see module docs).
pub(crate) fn ff_decode_preinit(ctx: &mut AVCodecContext) {
    let props = avcodec_descriptor_get(ctx.codec_id).map_or(0, |d| d.props);
    let codec_type = ctx.codec_type;
    let dc = &mut ctx.internal().decode;
    dc.initial_pict_type = rustmpeg_util::frame::picture_type::NONE;
    if props & AV_CODEC_PROP_INTRA_ONLY != 0 {
        dc.intra_only_flag = frame_flag::KEY;
        if codec_type == AVMEDIA_TYPE_VIDEO {
            dc.initial_pict_type = rustmpeg_util::frame::picture_type::I;
        }
    }
    dc.pts_correction_num_faulty_pts = 0;
    dc.pts_correction_num_faulty_dts = 0;
    dc.pts_correction_last_pts = i64::MIN;
    dc.pts_correction_last_dts = i64::MIN;
}

/// `ff_decode_flush_buffers()` (decode.c).
pub fn ff_decode_flush_buffers(ctx: &mut AVCodecContext) {
    let internal = ctx.internal();
    av_packet_unref(&mut internal.last_pkt_props);
    av_packet_unref(&mut internal.in_pkt);

    let dc = &mut internal.decode;
    dc.pts_correction_num_faulty_pts = 0;
    dc.pts_correction_num_faulty_dts = 0;
    dc.pts_correction_last_pts = i64::MIN;
    dc.pts_correction_last_dts = i64::MIN;
    dc.nb_draining_errors = 0;
    dc.draining_started = false;
}

// ---------------------------------------------------------------------------
// Packet intake
// ---------------------------------------------------------------------------

/// `apply_param_change()` (decode.c).
fn apply_param_change(ctx: &mut AVCodecContext, pkt: &AVPacket) -> i32 {
    let Some(mut data) = packet_side_data_get(pkt, AV_PKT_DATA_PARAM_CHANGE as i32) else {
        return 0;
    };

    let caps = ctx.codec.map_or(0, |c| c.capabilities);
    if caps & AV_CODEC_CAP_PARAM_CHANGE as i32 == 0 {
        // C logs "This decoder does not support parameter changes".
        return param_change_fail(ctx, averror(22));
    }

    if data.len() < 4 {
        return param_change_fail(ctx, rustmpeg_util::AVERROR_INVALIDDATA);
    }
    let flags = rustmpeg_util::intreadwrite::av_rl32(data);
    data = &data[4..];

    if flags & AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE != 0 {
        if data.len() < 4 {
            return param_change_fail(ctx, rustmpeg_util::AVERROR_INVALIDDATA);
        }
        let val = i64::from(rustmpeg_util::intreadwrite::av_rl32(data));
        if val <= 0 || val > i64::from(i32::MAX) {
            return param_change_fail(ctx, rustmpeg_util::AVERROR_INVALIDDATA);
        }
        ctx.set_sample_rate(val as i32);
        data = &data[4..];
    }
    if flags & AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS != 0 {
        if data.len() < 8 {
            return param_change_fail(ctx, rustmpeg_util::AVERROR_INVALIDDATA);
        }
        let width = rustmpeg_util::intreadwrite::av_rl32(data) as i32;
        let height = rustmpeg_util::intreadwrite::av_rl32(&data[4..]) as i32;
        ctx.set_width_height(width, height);
        let ret = crate::avcodec::ff_set_dimensions(ctx, width, height);
        if ret < 0 {
            return param_change_fail(ctx, ret);
        }
    }
    0
}

/// The `fail2:` label of `apply_param_change()`.
fn param_change_fail(ctx: &AVCodecContext, ret: i32) -> i32 {
    if ret < 0 && ctx.option_int("err_detect") & AV_EF_EXPLODE != 0 {
        return ret;
    }
    0
}

/// `extract_packet_props()`: keep a property-only copy of the packet in
/// `avci->last_pkt_props` (`av_packet_copy_props` does not copy the payload).
fn extract_packet_props(internal: &mut AVCodecInternal, pkt: &AVPacket) {
    av_packet_unref(&mut internal.last_pkt_props);
    let mut props = pkt.clone();
    props.buf = None;
    props.offset = 0;
    internal.last_pkt_props = props;
}

/// `decode_get_packet()` without a bitstream filter: take the queued packet,
/// extract its properties and apply parameter changes.
fn decode_get_packet(ctx: &mut AVCodecContext, pkt: &mut AVPacket) -> Result<(), i32> {
    if avpacket_is_empty(&ctx.internal_ref().buffer_pkt) {
        return Err(AVERROR_EAGAIN);
    }
    av_packet_move_ref(pkt, &mut ctx.internal().buffer_pkt);
    extract_packet_props(ctx.internal(), pkt);
    let ret = apply_param_change(ctx, pkt);
    if ret < 0 {
        av_packet_unref(pkt);
        return Err(ret);
    }
    Ok(())
}

/// `ff_decode_get_packet()` (decode.h): hand the next packet to the decoder
/// or signal `AVERROR_EOF` once the drain packet was forwarded.
///
/// # Errors
///
/// `AVERROR(EAGAIN)` when no packet is queued, `AVERROR_EOF` when the caller
/// already started draining, and the `apply_param_change()` error when the
/// packet is rejected.
pub fn ff_decode_get_packet(ctx: &mut AVCodecContext, pkt: &mut AVPacket) -> Result<(), i32> {
    if ctx.internal_ref().draining {
        return Err(AVERROR_EOF);
    }

    // The C loop feeds `avci->buffer_pkt` into the bitstream filter; the
    // local model has the identity filter, so a queued packet is returned
    // directly and the empty packet forwards EOF.
    loop {
        let ret = decode_get_packet(ctx, pkt);
        if ret == Err(AVERROR_EAGAIN)
            && (!avpacket_is_empty(&ctx.internal_ref().buffer_pkt)
                || ctx.internal_ref().decode.draining_started)
        {
            if !avpacket_is_empty(&ctx.internal_ref().buffer_pkt) {
                continue;
            }
            ctx.internal().draining = true;
            return Err(AVERROR_EOF);
        }
        if ret == Err(AVERROR_EOF) {
            ctx.internal().draining = true;
        }
        return ret;
    }
}

// ---------------------------------------------------------------------------
// Timestamp correction
// ---------------------------------------------------------------------------

/// `guess_correct_pts()` (decode.c).
fn guess_correct_pts(dc: &mut DecodeContext, reordered_pts: i64, dts: i64) -> i64 {
    if dts != AV_NOPTS_VALUE {
        dc.pts_correction_num_faulty_dts += i64::from(dts <= dc.pts_correction_last_dts);
        dc.pts_correction_last_dts = dts;
    } else if reordered_pts != AV_NOPTS_VALUE {
        dc.pts_correction_last_dts = reordered_pts;
    }

    if reordered_pts != AV_NOPTS_VALUE {
        dc.pts_correction_num_faulty_pts += i64::from(reordered_pts <= dc.pts_correction_last_pts);
        dc.pts_correction_last_pts = reordered_pts;
    } else if dts != AV_NOPTS_VALUE {
        dc.pts_correction_last_pts = dts;
    }

    if (dc.pts_correction_num_faulty_pts <= dc.pts_correction_num_faulty_dts
        || dts == AV_NOPTS_VALUE)
        && reordered_pts != AV_NOPTS_VALUE
    {
        reordered_pts
    } else {
        dts
    }
}

// ---------------------------------------------------------------------------
// Skip / discard sample handling
// ---------------------------------------------------------------------------

/// `av_samples_copy()` for two different frames (the overlapping same-frame
/// case below uses `copy_within` instead).
pub(crate) fn av_samples_copy(
    dst: &mut AVFrame,
    src: &AVFrame,
    dst_offset: i32,
    src_offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align = av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    for i in 0..planes.max(0) as usize {
        let d = dst_offset.max(0) as usize * block_align.max(0) as usize;
        let s = src_offset.max(0) as usize * block_align.max(0) as usize;
        let n = nb_samples.max(0) as usize * block_align.max(0) as usize;
        let src_plane = src.plane(i);
        let dst_plane = dst.plane_mut(i);
        if s + n <= src_plane.len() && d + n <= dst_plane.len() {
            dst_plane[d..d + n].copy_from_slice(&src_plane[s..s + n]);
        }
    }
}

/// `av_samples_copy()` within one frame (`memmove` semantics: the C call
/// copies samples to the left over an overlapping range).
fn av_samples_copy_within(
    frame: &mut AVFrame,
    dst_offset: i32,
    src_offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align = av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    for i in 0..planes.max(0) as usize {
        let d = dst_offset.max(0) as usize * block_align.max(0) as usize;
        let s = src_offset.max(0) as usize * block_align.max(0) as usize;
        let n = nb_samples.max(0) as usize * block_align.max(0) as usize;
        let plane = frame.plane_mut(i);
        if s + n <= plane.len() && d + n <= plane.len() {
            plane.copy_within(s..s + n, d);
        }
    }
}

/// `av_samples_set_silence()`.
pub(crate) fn av_samples_set_silence(
    frame: &mut AVFrame,
    offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align = av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    let silence = rustmpeg_util::samplefmt::av_samples_silence_fill(sample_fmt);
    for i in 0..planes.max(0) as usize {
        let start = offset.max(0) as usize * block_align.max(0) as usize;
        let n = nb_samples.max(0) as usize * block_align.max(0) as usize;
        let plane = frame.plane_mut(i);
        if start + n <= plane.len() {
            plane[start..start + n].fill(silence);
        }
    }
}

/// `discard_samples()` (decode.c): apply skip/padding side data to a decoded
/// audio frame.
///
/// Returns 0 when the frame is kept, `AVERROR(EAGAIN)` when it was discarded
/// entirely, or a negative error code.
pub fn discard_samples(
    ctx: &mut AVCodecContext,
    frame: &mut AVFrame,
    discarded_samples: &mut i64,
) -> i32 {
    let mut discard_padding: u32 = 0;
    let nb_samples = frame.nb_samples;
    let mut skip_reason: u8 = 0;
    let mut discard_reason: u8 = 0;

    let sd_data: Option<Vec<u8>> =
        av_frame_get_side_data(frame, frame_side_data::SKIP_SAMPLES).map(|s| s.data().to_vec());
    let mut side_exists = sd_data.is_some();
    if let Some(data) = sd_data.as_deref() {
        if data.len() >= 10 {
            let skip_samples = rustmpeg_util::intreadwrite::av_rl32(data) as i32;
            if skip_samples != 0 {
                ctx.internal().skip_samples = skip_samples;
            }
            ctx.internal().skip_samples = ctx.internal_ref().skip_samples.max(0);
            discard_padding = rustmpeg_util::intreadwrite::av_rl32(&data[4..]);
            skip_reason = data[8];
            discard_reason = data[9];
        }
    }

    if ctx.flags2() & crate::avcodec::AV_CODEC_FLAG2_SKIP_MANUAL != 0 {
        if !side_exists && (ctx.internal_ref().skip_samples != 0 || discard_padding != 0) {
            let _ = rustmpeg_util::av_frame_new_side_data(frame, frame_side_data::SKIP_SAMPLES, 10);
            side_exists = true;
        }
        let skip_samples = ctx.internal_ref().skip_samples;
        if side_exists && (skip_samples != 0 || discard_padding != 0) {
            if let Some(sd) = frame
                .side_data
                .iter_mut()
                .find(|s| s.type_ == frame_side_data::SKIP_SAMPLES)
            {
                if sd.buf.len() >= 10 {
                    let d = sd.buf.make_mut();
                    rustmpeg_util::intreadwrite::av_wl32(&mut d[0..], skip_samples as u32);
                    rustmpeg_util::intreadwrite::av_wl32(&mut d[4..], discard_padding);
                    d[8] = skip_reason;
                    d[9] = discard_reason;
                }
            }
            ctx.internal().skip_samples = 0;
        }
        return 0;
    }
    av_frame_remove_side_data(frame, frame_side_data::SKIP_SAMPLES);

    if frame.flags & frame_flag::DISCARD != 0 {
        ctx.internal().skip_samples = (ctx.internal_ref().skip_samples - frame.nb_samples).max(0);
        *discarded_samples += i64::from(frame.nb_samples);
        return AVERROR_EAGAIN;
    }

    if ctx.internal_ref().skip_samples > 0 {
        if frame.nb_samples <= ctx.internal_ref().skip_samples {
            *discarded_samples += i64::from(frame.nb_samples);
            ctx.internal().skip_samples -= frame.nb_samples;
            return AVERROR_EAGAIN;
        }
        let skip = ctx.internal_ref().skip_samples;
        let channels = ctx.ch_layout().nb_channels;
        let format = frame.format;
        av_samples_copy_within(frame, 0, skip, frame.nb_samples - skip, channels, format);
        if ctx.pkt_timebase().num != 0 && ctx.sample_rate() != 0 {
            let diff_ts = av_rescale_q(
                i64::from(skip),
                AVRational::new(1, ctx.sample_rate()),
                ctx.pkt_timebase(),
            );
            if diff_ts != AV_NOPTS_VALUE {
                if frame.pts != AV_NOPTS_VALUE {
                    frame.pts = av_sat_add64(frame.pts, diff_ts);
                }
                if frame.pkt_dts != AV_NOPTS_VALUE {
                    frame.pkt_dts = av_sat_add64(frame.pkt_dts, diff_ts);
                }
                if frame.duration >= diff_ts {
                    frame.duration = av_sat_sub64(frame.duration, diff_ts);
                }
            } else {
                frame.pts = AV_NOPTS_VALUE;
                frame.pkt_dts = AV_NOPTS_VALUE;
                frame.duration = 0;
            }
        }
        *discarded_samples += i64::from(skip);
        frame.nb_samples -= skip;
        ctx.internal().skip_samples = 0;
    }

    if discard_padding > 0 && i64::from(discard_padding) <= i64::from(nb_samples) {
        // The padding may overlap the samples skipped at the start.
        discard_padding = discard_padding.min(frame.nb_samples.max(0) as u32);
        if discard_padding == frame.nb_samples as u32 {
            *discarded_samples += i64::from(frame.nb_samples);
            return AVERROR_EAGAIN;
        }
        if ctx.pkt_timebase().num != 0 && ctx.sample_rate() != 0 {
            let diff_ts = av_rescale_q(
                i64::from(frame.nb_samples - discard_padding as i32),
                AVRational::new(1, ctx.sample_rate()),
                ctx.pkt_timebase(),
            );
            frame.duration = if diff_ts == AV_NOPTS_VALUE {
                0
            } else {
                diff_ts
            };
        }
        frame.nb_samples -= discard_padding as i32;
    }

    0
}

// ---------------------------------------------------------------------------
// Simple decode API
// ---------------------------------------------------------------------------

/// Map the C decode callback onto the trait pair
/// (`send_packet` + `receive_frame`).
///
/// Returns `(consumed, got_frame)` exactly like the C callback's return value
/// and `got_frame` output. `consumed` is the callback return: the packet size
/// when the trait accepted the packet (the trait API has no partial
/// consumption), 0 for a drain call, or the decoder error.
fn decode_cb(
    ctx: &mut AVCodecContext,
    frame: &mut AVFrame,
    pkt: Option<&AVPacket>,
    pkt_size: i32,
    got_frame: &mut bool,
) -> (i32, bool) {
    let internal = ctx.internal();
    let decoder = match &mut internal.instance {
        AVCodecInstance::Decoder(d) => d,
        AVCodecInstance::Encoder(_) => return (averror(22), false),
    };
    if let Err(e) = decoder.send_packet(pkt) {
        // FF_CODEC_CB_TYPE_DECODE decoders must not return EAGAIN/EOF; the C
        // assert is modeled as AVERROR_BUG.
        if e == AVERROR_EAGAIN || e == AVERROR_EOF {
            return (AVERROR_BUG, false);
        }
        return (e, false);
    }
    let consumed = if pkt.is_some() { pkt_size } else { 0 };
    match decoder.receive_frame() {
        Ok(f) => {
            *frame = f;
            *got_frame = true;
            (consumed, true)
        }
        Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => (consumed, false),
        Err(e) => (e, false),
    }
}

/// `decode_simple_internal()` (decode.c).
fn decode_simple_internal(
    ctx: &mut AVCodecContext,
    frame: &mut AVFrame,
    discarded_samples: &mut i64,
) -> Result<(), i32> {
    if avpacket_is_empty(&ctx.internal_ref().in_pkt) && !ctx.internal_ref().draining {
        av_packet_unref(&mut ctx.internal().in_pkt);
        let mut pkt = std::mem::replace(&mut ctx.internal().in_pkt, av_packet_alloc());
        let ret = ff_decode_get_packet(ctx, &mut pkt);
        ctx.internal().in_pkt = pkt;
        if let Err(e) = ret {
            if e != AVERROR_EOF {
                return Err(e);
            }
        }
    }

    // Some codecs crash when fed drain packets after EOF was signalled.
    if ctx.internal_ref().draining_done {
        return Err(AVERROR_EOF);
    }

    let pkt = ctx.internal_ref().in_pkt.clone();
    let pkt_empty = avpacket_is_empty(&pkt);
    let pkt_has_data = avpacket_has_data(&pkt);
    let caps = ctx.codec.map_or(0, |c| c.capabilities);
    // C checks the data pointer only (a side-data-only packet counts as an
    // empty packet here).
    if !pkt_has_data && caps & crate::avcodec::AV_CODEC_CAP_DELAY as i32 == 0 {
        return Err(AVERROR_EOF);
    }

    let pkt_size = pkt.size() as i32;
    let pkt_dts = pkt.dts;

    let initial_pict_type = ctx.internal_ref().decode.initial_pict_type;
    let intra_only_flag = ctx.internal_ref().decode.intra_only_flag;
    frame.pict_type = initial_pict_type;
    frame.flags |= intra_only_flag;

    let mut got_frame = false;
    let (mut consumed, _) = decode_cb(
        ctx,
        frame,
        if pkt_empty { None } else { Some(&pkt) },
        pkt_size,
        &mut got_frame,
    );
    let mut ret;

    // The trait hands back a fresh frame; re-apply the C pre-set fields the
    // decoder did not override.
    if frame.pict_type == rustmpeg_util::frame::picture_type::NONE {
        frame.pict_type = initial_pict_type;
    }
    frame.flags |= intra_only_flag;
    // (FF_CODEC_CAP_SETS_PKT_DTS is never set in the local model.)
    frame.pkt_dts = pkt_dts;

    match ctx.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            ret = if !got_frame || frame.flags & frame_flag::DISCARD != 0 {
                AVERROR_EAGAIN
            } else {
                0
            };
        }
        AVMEDIA_TYPE_AUDIO => {
            ret = if got_frame {
                discard_samples(ctx, frame, discarded_samples)
            } else {
                AVERROR_EAGAIN
            };
        }
        _ => ret = AVERROR_BUG,
    }
    if ret == AVERROR_EAGAIN {
        av_frame_unref(frame);
    }

    if consumed == AVERROR_EAGAIN || consumed == AVERROR_EOF {
        return Err(AVERROR_BUG);
    }
    if consumed < 0 {
        ret = consumed;
    }
    if consumed >= 0 && ctx.codec_type == AVMEDIA_TYPE_VIDEO {
        consumed = pkt_size;
    }

    if ret == 0 && frame.buf[0].is_none() {
        return Err(AVERROR_BUG);
    }
    if ret == AVERROR_EAGAIN {
        ret = 0;
    }

    // Do not stop draining when got_frame != 0 or ret < 0.
    if ctx.internal_ref().draining && !got_frame {
        if ret < 0 {
            // nb_errors_max = maximum B frames + thread count; the local model
            // has no threads, so it is 20 + 1.
            let old = ctx.internal_ref().decode.nb_draining_errors;
            ctx.internal().decode.nb_draining_errors = old.wrapping_add(1);
            if old >= 21 {
                ctx.internal().draining_done = true;
                ret = AVERROR_BUG;
            }
        } else {
            ctx.internal().draining_done = true;
        }
    }

    if consumed >= pkt_size || ret < 0 {
        av_packet_unref(&mut ctx.internal().in_pkt);
    } else {
        let internal = ctx.internal();
        internal.in_pkt.offset = internal.in_pkt.offset.saturating_add(consumed as usize);
        internal.in_pkt.pts = AV_NOPTS_VALUE;
        internal.in_pkt.dts = AV_NOPTS_VALUE;
        internal.last_pkt_props.pts = AV_NOPTS_VALUE;
        internal.last_pkt_props.dts = AV_NOPTS_VALUE;
    }

    if ret < 0 { Err(ret) } else { Ok(()) }
}

/// `decode_simple_receive_frame()`: loop until a frame with data comes out.
fn decode_simple_receive_frame(ctx: &mut AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    let mut discarded_samples: i64 = 0;
    while frame.buf[0].is_none() {
        if discarded_samples > ctx.option_int("max_samples") {
            return Err(AVERROR_EAGAIN);
        }
        decode_simple_internal(ctx, frame, &mut discarded_samples)?;
    }
    Ok(())
}

/// `ff_decode_receive_frame_internal()` (decode.c).
///
/// # Errors
///
/// Propagates the decoder result: `AVERROR(EAGAIN)` for more input,
/// `AVERROR_EOF` when drained, or the codec error.
pub fn ff_decode_receive_frame_internal(
    ctx: &mut AVCodecContext,
    frame: &mut AVFrame,
) -> Result<(), i32> {
    debug_assert!(frame.buf[0].is_none());
    let ret = decode_simple_receive_frame(ctx, frame);
    if ret == Err(AVERROR_EOF) {
        ctx.internal().draining_done = true;
    }
    ret
}

/// `decode_receive_frame_internal()` (decode.c) with threading, colour
/// detection and the FrameDecodeData post-processing omitted.
fn decode_receive_frame_internal(ctx: &mut AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    let ret = ff_decode_receive_frame_internal(ctx, frame);

    // detect_colorspace(): CONFIG_LCMS2 is not modeled (returns 0).

    if ret.is_ok() {
        if ctx.codec_type == AVMEDIA_TYPE_VIDEO {
            if frame.width == 0 {
                frame.width = ctx.width();
            }
            if frame.height == 0 {
                frame.height = ctx.height();
            }
        }

        if let Err(e) = fill_frame_props(ctx, frame) {
            av_frame_unref(frame);
            return Err(e);
        }

        let dc = &mut ctx.internal().decode;
        frame.best_effort_timestamp = guess_correct_pts(dc, frame.pts, frame.pkt_dts);

        // FrameDecodeData post_process/hwaccel_priv_post_process hooks are
        // not modeled.
    }

    frame.private_ref = None;
    ret
}

/// `avcodec_send_packet()` (decode.c).
///
/// # Errors
///
/// * `AVERROR(EINVAL)` - the context is not open as a decoder, or a packet
///   with a data pointer but zero size was submitted.
/// * `AVERROR_EOF` - draining was already started.
/// * `AVERROR(EAGAIN)` - a packet is still buffered.
/// * Decoder errors from the eager decode.
pub fn avcodec_send_packet(ctx: &mut AVCodecContext, avpkt: Option<&AVPacket>) -> Result<(), i32> {
    if !ctx.is_open_and(AVCodecKind::Decoder) {
        return Err(averror(22));
    }

    if ctx.internal_ref().decode.draining_started {
        return Err(AVERROR_EOF);
    }

    if let Some(pkt) = avpkt {
        // C: `avpkt && !avpkt->size && avpkt->data`
        if pkt.size() == 0 && avpacket_has_data(pkt) {
            return Err(averror(22));
        }
    }

    let has_payload = avpkt.is_some_and(|p| avpacket_has_data(p) || !p.side_data.is_empty());
    if has_payload {
        if !avpacket_is_empty(&ctx.internal_ref().buffer_pkt) {
            return Err(AVERROR_EAGAIN);
        }
        av_packet_ref(&mut ctx.internal().buffer_pkt, avpkt.expect("checked"))?;
    } else {
        ctx.internal().decode.draining_started = true;
    }

    if ctx.internal_ref().buffer_frame.buf[0].is_none()
        && !ctx.internal_ref().decode.draining_started
    {
        let mut frame = std::mem::replace(&mut ctx.internal().buffer_frame, AVFrame::new());
        let ret = decode_receive_frame_internal(ctx, &mut frame);
        ctx.internal().buffer_frame = frame;
        if let Err(e) = ret {
            if e != AVERROR_EAGAIN && e != AVERROR_EOF {
                return Err(e);
            }
        }
    }

    Ok(())
}

/// `avcodec_receive_frame()` (avcodec.c): decoder frames or the encoder's
/// reconstructed frame.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when closed, otherwise the result of
/// [`ff_decode_receive_frame`] or [`crate::encode::ff_encode_receive_frame`].
pub fn avcodec_receive_frame(ctx: &mut AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    av_frame_unref(frame);

    if !ctx.is_open() || ctx.codec.is_none() {
        return Err(averror(22));
    }

    if ctx.is_decoder() {
        ff_decode_receive_frame(ctx, frame)
    } else {
        crate::encode::ff_encode_receive_frame(ctx, frame)
    }
}

/// `apply_cropping()` (decode.c).
///
/// # Errors
///
/// The `av_frame_apply_cropping()` error (e.g. `AVERROR_BUG` for an unknown
/// pixel format, `AVERROR(ERANGE)` for an invalid crop rectangle).
pub fn apply_cropping(ctx: &AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    // Make sure we are noisy about decoders returning invalid cropping data.
    if frame.crop_left >= (i32::MAX as usize).wrapping_sub(frame.crop_right)
        || frame.crop_top >= (i32::MAX as usize).wrapping_sub(frame.crop_bottom)
        || frame.crop_left.wrapping_add(frame.crop_right) >= frame.width as usize
        || frame.crop_top.wrapping_add(frame.crop_bottom) >= frame.height as usize
    {
        frame.crop_left = 0;
        frame.crop_right = 0;
        frame.crop_top = 0;
        frame.crop_bottom = 0;
        return Ok(());
    }

    if ctx.option_int("apply_cropping") == 0 {
        return Ok(());
    }

    let flags = if ctx.flags() & crate::avcodec::AV_CODEC_FLAG_UNALIGNED != 0 {
        frame_crop::UNALIGNED
    } else {
        0
    };
    let ret = av_frame_apply_cropping(frame, flags);
    if ret < 0 { Err(ret) } else { Ok(()) }
}

/// `frame_validate()` (decode.c). C `av_assert0(0)` for non audio/video
/// media types is modeled as `AVERROR_BUG`.
///
/// # Errors
///
/// `AVERROR_BUG` for a frame without a buffer, an unset format, invalid
/// dimensions, an invalid channel layout or sample rate.
pub fn frame_validate(ctx: &AVCodecContext, frame: &AVFrame) -> Result<(), i32> {
    if frame.buf[0].is_none() || frame.format < 0 {
        return Err(AVERROR_BUG);
    }

    match ctx.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            if frame.width <= 0 || frame.height <= 0 {
                return Err(AVERROR_BUG);
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            if !av_channel_layout_check(&frame.ch_layout) || frame.sample_rate <= 0 {
                return Err(AVERROR_BUG);
            }
        }
        _ => return Err(AVERROR_BUG),
    }

    Ok(())
}

/// `ff_decode_receive_frame()` (decode.c).
///
/// # Errors
///
/// `frame_validate()` / `apply_cropping()` errors after a frame was produced.
pub fn ff_decode_receive_frame(ctx: &mut AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    if ctx.internal_ref().buffer_frame.buf[0].is_some() {
        let mut buffered = std::mem::replace(&mut ctx.internal().buffer_frame, AVFrame::new());
        av_frame_move_ref(frame, &mut buffered);
    } else {
        decode_receive_frame_internal(ctx, frame)?;
    }

    if let Err(e) = frame_validate(ctx, frame) {
        av_frame_unref(frame);
        return Err(e);
    }

    if ctx.codec_type == AVMEDIA_TYPE_VIDEO {
        if let Err(e) = apply_cropping(ctx, frame) {
            av_frame_unref(frame);
            return Err(e);
        }
    }

    let n = ctx.frame_num();
    ctx.set_frame_num(n + 1);

    Ok(())
}

// ---------------------------------------------------------------------------
// Frame properties and side data
// ---------------------------------------------------------------------------

/// `ff_sd_global_map[]` (avcodec.c): packet side data -> frame side data.
const FF_SD_GLOBAL_MAP: &[(i32, i32)] = &[
    (AV_PKT_DATA_REPLAYGAIN as i32, frame_side_data::REPLAYGAIN),
    (
        AV_PKT_DATA_DISPLAYMATRIX as i32,
        frame_side_data::DISPLAYMATRIX,
    ),
    (AV_PKT_DATA_SPHERICAL as i32, frame_side_data::SPHERICAL),
    (AV_PKT_DATA_STEREO3D as i32, frame_side_data::STEREO3D),
    (
        AV_PKT_DATA_AUDIO_SERVICE_TYPE as i32,
        frame_side_data::AUDIO_SERVICE_TYPE,
    ),
    (
        AV_PKT_DATA_MASTERING_DISPLAY_METADATA as i32,
        frame_side_data::MASTERING_DISPLAY_METADATA,
    ),
    (
        AV_PKT_DATA_CONTENT_LIGHT_LEVEL as i32,
        frame_side_data::CONTENT_LIGHT_LEVEL,
    ),
    (AV_PKT_DATA_ICC_PROFILE as i32, frame_side_data::ICC_PROFILE),
    (
        AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT as i32,
        frame_side_data::AMBIENT_VIEWING_ENVIRONMENT,
    ),
    (
        AV_PKT_DATA_3D_REFERENCE_DISPLAYS as i32,
        frame_side_data::REFERENCE_DISPLAYS_3D,
    ),
    (AV_PKT_DATA_EXIF as i32, frame_side_data::EXIF),
    (
        AV_PKT_DATA_GAIN_MAP_PARAMS as i32,
        frame_side_data::GAIN_MAP_PARAMS,
    ),
];

/// The local `sd[]` table of `ff_decode_frame_props_from_pkt()` (decode.c).
const FF_SD_MAP: &[(i32, i32)] = &[
    (AV_PKT_DATA_A53_CC as i32, frame_side_data::A53_CC),
    (AV_PKT_DATA_AFD as i32, frame_side_data::AFD),
    (
        AV_PKT_DATA_DYNAMIC_HDR10_PLUS as i32,
        frame_side_data::DYNAMIC_HDR_PLUS,
    ),
    (
        AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5 as i32,
        frame_side_data::DYNAMIC_HDR_SMPTE_2094_APP5,
    ),
    (
        AV_PKT_DATA_S12M_TIMECODE as i32,
        frame_side_data::S12M_TIMECODE,
    ),
    (
        AV_PKT_DATA_SKIP_SAMPLES as i32,
        frame_side_data::SKIP_SAMPLES,
    ),
    (AV_PKT_DATA_LCEVC as i32, frame_side_data::LCEVC),
    (
        AV_PKT_DATA_IAMF_MIX_GAIN_PARAM as i32,
        frame_side_data::IAMF_MIX_GAIN_PARAM,
    ),
    (
        AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM as i32,
        frame_side_data::IAMF_DEMIXING_INFO_PARAM,
    ),
    (
        AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM as i32,
        frame_side_data::IAMF_RECON_GAIN_INFO_PARAM,
    ),
];

/// `av_packet_get_side_data()` for the local packet model (first match).
fn packet_side_data_get<'a>(pkt: &'a AVPacket, type_: i32) -> Option<&'a [u8]> {
    pkt.side_data
        .iter()
        .find(|(t, _)| *t == type_)
        .map(|(_, d)| d.as_slice())
}

/// `side_data_map()` - the `EXIF` parse and `STEREO3D` merge are documented
/// limits (the existing frame side data wins, data is copied verbatim).
fn side_data_map(frame: &mut AVFrame, pkt: &AVPacket, map: &[(i32, i32)]) -> Result<(), i32> {
    for (type_pkt, type_frame) in map {
        let Some(data) = packet_side_data_get(pkt, *type_pkt) else {
            continue;
        };
        if av_frame_get_side_data(frame, *type_frame).is_some() {
            continue;
        }
        let sd = rustmpeg_util::av_frame_new_side_data(frame, *type_frame, data.len())
            .ok_or_else(|| averror(12))?;
        sd.buf.make_mut().copy_from_slice(data);
    }
    Ok(())
}

/// `add_metadata_from_side_data()`: unpack the `AV_PKT_DATA_STRINGS_METADATA`
/// dictionary into `frame->metadata`.
fn add_metadata_from_side_data(pkt: &AVPacket, frame: &mut AVFrame) -> Result<(), i32> {
    let Some(data) = packet_side_data_get(pkt, AV_PKT_DATA_STRINGS_METADATA as i32) else {
        return Ok(());
    };
    if data.is_empty() {
        return Ok(());
    }
    if data.last() != Some(&0) {
        return Err(rustmpeg_util::AVERROR_INVALIDDATA);
    }
    let mut pos = 0usize;
    while pos < data.len() {
        let key_end = data[pos..]
            .iter()
            .position(|&b| b == 0)
            .map(|n| pos + n)
            .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
        let key = String::from_utf8_lossy(&data[pos..key_end]).into_owned();
        let val_start = key_end + 1;
        if val_start >= data.len() || key.is_empty() {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        let val_end = data[val_start..]
            .iter()
            .position(|&b| b == 0)
            .map(|n| val_start + n)
            .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
        let val = String::from_utf8_lossy(&data[val_start..val_end]).into_owned();
        let _ = rustmpeg_util::av_dict_set(&mut frame.metadata, Some(&key), Some(&val), 0);
        pos = val_end + 1;
    }
    Ok(())
}

/// `ff_decode_frame_props_from_pkt()` (decode.c).
///
/// # Errors
///
/// `AVERROR(ENOMEM)` when a side-data entry cannot be allocated,
/// `AVERROR_INVALIDDATA` for a malformed strings-metadata dictionary.
pub fn ff_decode_frame_props_from_pkt(
    ctx: &AVCodecContext,
    frame: &mut AVFrame,
    pkt: &AVPacket,
) -> Result<(), i32> {
    frame.pts = pkt.pts;
    frame.duration = pkt.duration;

    if !pkt.side_data.is_empty() {
        side_data_map(frame, pkt, FF_SD_GLOBAL_MAP)?;
        side_data_map(frame, pkt, FF_SD_MAP)?;
        add_metadata_from_side_data(pkt, frame)?;
    }

    if pkt.flags & pkt_flag::DISCARD != 0 {
        frame.flags |= frame_flag::DISCARD;
    }

    if ctx.flags() & crate::avcodec::AV_CODEC_FLAG_COPY_OPAQUE != 0 {
        // The local AVPacket has no opaque/opaque_ref fields (documented
        // limit); AVFrame::opaque is left untouched.
    }

    Ok(())
}

/// `ff_decode_frame_props()` (decode.c), without the context-level
/// `coded_side_data`/`decoded_side_data` (not modeled).
///
/// # Errors
///
/// Propagates [`ff_decode_frame_props_from_pkt`] and
/// [`fill_frame_props`] errors.
pub fn ff_decode_frame_props(ctx: &AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    // ff_sd_global_map over avctx->coded_side_data: not modeled.
    // decoded_side_data cloning: not modeled.

    let pkt = ctx.internal_ref().last_pkt_props.clone();
    ff_decode_frame_props_from_pkt(ctx, frame, &pkt)?;

    fill_frame_props(ctx, frame)?;

    if ctx.codec_type == AVMEDIA_TYPE_VIDEO
        && frame.width != 0
        && frame.height != 0
        && av_image_check_sar(
            frame.width as u32,
            frame.height as u32,
            frame.sample_aspect_ratio,
        ) < 0
    {
        frame.sample_aspect_ratio = AVRational::new(0, 1);
    }

    Ok(())
}

/// `fill_frame_props()` (decode.c).
///
/// # Errors
///
/// Always `Ok` in this port; C can return an `av_channel_layout_copy()`
/// allocation error.
pub fn fill_frame_props(ctx: &AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    if frame.color_primaries == AVCOL_PRI_UNSPECIFIED as i32 {
        frame.color_primaries = ctx.option_int("color_primaries") as i32;
    }
    if frame.color_trc == AVCOL_TRC_UNSPECIFIED as i32 {
        frame.color_trc = ctx.option_int("color_trc") as i32;
    }
    if frame.colorspace == AVCOL_SPC_UNSPECIFIED as i32 {
        frame.colorspace = ctx.option_int("colorspace") as i32;
    }
    if frame.color_range == AVCOL_RANGE_UNSPECIFIED as i32 {
        frame.color_range = ctx.option_int("color_range") as i32;
    }
    if frame.chroma_location == AVCHROMA_LOC_UNSPECIFIED as i32 {
        frame.chroma_location = ctx.option_int("chroma_sample_location") as i32;
    }
    if frame.alpha_mode == AVALPHA_MODE_UNSPECIFIED as i32 {
        frame.alpha_mode = ctx.option_int("alpha_mode") as i32;
    }

    if ctx.codec_type == AVMEDIA_TYPE_VIDEO {
        if frame.sample_aspect_ratio.num == 0 {
            frame.sample_aspect_ratio = ctx.sample_aspect_ratio();
        }
        if frame.format == rustmpeg_util::AV_PIX_FMT_NONE {
            frame.format = ctx.pix_fmt();
        }
    } else if ctx.codec_type == AVMEDIA_TYPE_AUDIO {
        if frame.format == rustmpeg_util::AV_SAMPLE_FMT_NONE {
            frame.format = ctx.sample_fmt;
        }
        if frame.ch_layout.nb_channels == 0 {
            frame.ch_layout = ctx.ch_layout();
        }
        if frame.sample_rate == 0 {
            frame.sample_rate = ctx.sample_rate();
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// get_buffer / reget_buffer (decode.c)
// ---------------------------------------------------------------------------

/// `avcodec_default_get_buffer2()`: the local frame model allocates through
/// [`rustmpeg_util::av_frame_get_buffer`] (no frame pool). Hardware frames are
/// not modeled.
#[must_use]
pub fn avcodec_default_get_buffer2(_ctx: &AVCodecContext, frame: &mut AVFrame, _flags: i32) -> i32 {
    if frame.hw_frames_ctx.is_some() {
        return averror(38); // ENOSYS: av_hwframe_get_buffer is not modeled
    }
    av_frame_get_buffer(frame, 0)
}

/// `validate_avframe_allocation()`: `av_assert0` on missing planes becomes
/// `AVERROR_BUG`; unused plane pointers are cleared.
fn validate_avframe_allocation(ctx: &AVCodecContext, frame: &mut AVFrame) -> i32 {
    if ctx.codec_type == AVMEDIA_TYPE_VIDEO {
        let mut num_planes = match av_pix_fmt_count_planes(frame.format) {
            Ok(n) => n,
            Err(_) => 0,
        };
        let desc = av_pix_fmt_desc_get(frame.format);
        let flags = desc.map_or(0, |d| d.flags);
        if num_planes == 1 && flags & u64::from(rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_PALETTE) != 0
        {
            num_planes = 2;
        }
        for i in 0..num_planes.max(0) as usize {
            if !frame.plane_exists(i) {
                return AVERROR_BUG;
            }
        }
        if num_planes > 0 {
            for i in num_planes as usize..rustmpeg_util::AV_NUM_DATA_POINTERS {
                frame.buf[i] = None;
            }
        }
    }
    0
}

/// `ff_attach_decode_data()`: the local `AVFrame::private_ref` carries no
/// FrameDecodeData callbacks (post-process / hwaccel private data are not
/// modeled), so there is nothing to attach.
#[must_use]
pub fn ff_attach_decode_data(_ctx: &AVCodecContext, _frame: &mut AVFrame) -> i32 {
    0
}

/// `FFALIGN()` for positive values.
fn ffalign(x: i64, a: i64) -> i64 {
    if a <= 0 { x } else { (x + a - 1) / a * a }
}

/// `ff_get_buffer()` (decode.c).
///
/// # Errors
///
/// * `AVERROR(EINVAL)` - invalid video dimensions/pixel format, non-empty
///   frame data, or audio samples exceeding `max_samples`.
/// * `AVERROR(ENOSYS)` - hardware frames (not modeled).
/// * Errors from the local buffer allocation.
pub fn ff_get_buffer(ctx: &mut AVCodecContext, frame: &mut AVFrame, flags: i32) -> Result<(), i32> {
    // av_assert0(ff_codec_is_decoder(avctx->codec));
    if !ctx.is_decoder() {
        return Err(AVERROR_BUG);
    }

    let mut override_dimensions = true;
    let mut ret: i32;

    if ctx.codec_type == AVMEDIA_TYPE_VIDEO {
        let width = ctx.width();
        let height = ctx.height();
        if width < 0 || width as u32 > i32::MAX as u32 - STRIDE_ALIGN as u32 {
            ret = averror(22);
        } else {
            ret = av_image_check_size2(
                ffalign(i64::from(width), i64::from(STRIDE_ALIGN)) as u32,
                height as u32,
                ctx.max_pixels(),
                rustmpeg_util::AV_PIX_FMT_NONE,
            );
            if ret >= 0 && ctx.pix_fmt() < 0 {
                ret = averror(22);
            }
        }
        if ret < 0 {
            av_frame_unref(frame);
            return Err(averror(22));
        }

        if frame.width <= 0 || frame.height <= 0 {
            frame.width = ctx.width().max(crate::avcodec::av_ceil_rshift(
                ctx.coded_width,
                ctx.lowres(),
            ));
            frame.height = ctx.height().max(crate::avcodec::av_ceil_rshift(
                ctx.coded_height,
                ctx.lowres(),
            ));
            override_dimensions = false;
        }

        if frame.buf[..4].iter().any(Option::is_some) {
            av_frame_unref(frame);
            return Err(averror(22));
        }
    } else if ctx.codec_type == AVMEDIA_TYPE_AUDIO {
        if i64::from(frame.nb_samples) * i64::from(ctx.ch_layout().nb_channels)
            > ctx.option_int("max_samples")
        {
            av_frame_unref(frame);
            return Err(averror(22));
        }
    }

    ret = match ff_decode_frame_props(ctx, frame) {
        Ok(()) => 0,
        Err(e) => e,
    };
    if ret < 0 {
        av_frame_unref(frame);
        return Err(ret);
    }

    // No hwaccel: the software format is the configured one.
    ctx.sw_pix_fmt = ctx.pix_fmt();

    ret = avcodec_default_get_buffer2(ctx, frame, flags);
    if ret >= 0 {
        ret = validate_avframe_allocation(ctx, frame);
    }
    if ret >= 0 {
        ret = ff_attach_decode_data(ctx, frame);
    }

    if ctx.codec_type == AVMEDIA_TYPE_VIDEO && !override_dimensions {
        frame.width = ctx.width();
        frame.height = ctx.height();
    }

    if ret < 0 {
        av_frame_unref(frame);
        return Err(ret);
    }
    Ok(())
}

/// `reget_buffer_internal()` (decode.c).
fn reget_buffer_internal(
    ctx: &mut AVCodecContext,
    frame: &mut AVFrame,
    flags: i32,
) -> Result<(), i32> {
    // av_assert0(avctx->codec_type == AVMEDIA_TYPE_VIDEO);
    if ctx.codec_type != AVMEDIA_TYPE_VIDEO {
        return Err(AVERROR_BUG);
    }

    // Make sure the discard flag does not persist.
    frame.flags &= !frame_flag::DISCARD;

    if frame.buf[0].is_some()
        && (frame.width != ctx.width()
            || frame.height != ctx.height()
            || frame.format != ctx.pix_fmt())
    {
        av_frame_unref(frame);
    }

    if frame.buf[0].is_none() {
        return ff_get_buffer(ctx, frame, AV_GET_BUFFER_FLAG_REF);
    }

    frame.side_data.clear();

    if flags & FF_REGET_BUFFER_FLAG_READONLY != 0 || av_frame_is_writable(frame) != 0 {
        return ff_decode_frame_props(ctx, frame);
    }

    let old = frame.clone();
    av_frame_unref(frame);
    let ret = ff_get_buffer(ctx, frame, AV_GET_BUFFER_FLAG_REF);
    if ret.is_ok() {
        // av_image_copy2() returns void in C; the error of av_frame_copy is
        // therefore dropped to keep the C return value.
        let _ = av_frame_copy(frame, &old);
    }
    ret
}

/// `ff_reget_buffer()` (decode.c).
///
/// # Errors
///
/// `AVERROR_BUG` for a non-video context, otherwise the
/// [`ff_get_buffer`] / [`ff_decode_frame_props`] error.
pub fn ff_reget_buffer(
    ctx: &mut AVCodecContext,
    frame: &mut AVFrame,
    flags: i32,
) -> Result<(), i32> {
    reget_buffer_internal(ctx, frame, flags)
}
