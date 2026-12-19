//! Generic encoding core - literal port of `libavcodec/encode.c`
//! (`FFmpeg` release/9.1).
//!
//! # Coverage
//!
//! * `avcodec_send_frame()`, `avcodec_receive_packet()`,
//!   `encode_receive_packet_internal()`, `encode_simple_receive_packet()`,
//!   `encode_simple_internal()`, `encode_send_frame_internal()`,
//!   `ff_encode_get_frame()`, `ff_encode_encode_cb()` and
//!   `ff_encode_receive_frame()`: the buffered-frame/buffered-packet state
//!   machine with `AVERROR(EAGAIN)` backpressure, `AVERROR_EOF` after a
//!   drain, and `AV_CODEC_CAP_DELAY` flush semantics.
//! * Audio frame padding: `pad_last_frame()` plus the `frame_size` /
//!   `AV_CODEC_CAP_SMALL_LAST_FRAME` / `AV_CODEC_FLAG2_FIXED_FRAME_SIZE`
//!   checks and `AV_FRAME_DATA_SKIP_SAMPLES` side data.
//! * Packet timestamping: `encode_set_packet_props()`,
//!   `ff_samples_to_time_base()` / `ff_samples_from_time_base()`
//!   (`encode.h`), `ff_encode_reordered_opaque()`.
//! * Buffer helpers: `ff_alloc_packet()`, `avcodec_default_get_encode_buffer()`,
//!   `ff_get_encode_buffer()`, `encode_make_refcounted()`.
//! * `ff_encode_preinit()` (state part) and `ff_encode_flush_buffers()`.
//!
//! # Mapping onto the local codec model
//!
//! The C encode callback `codec->cb.encode(avctx, avpkt, frame, &got_packet)`
//! is mapped onto [`crate::traits::Encoder::send_frame`] followed by
//! [`crate::traits::Encoder::receive_packet`]: a packet from `receive_packet` is `got_packet`,
//! `AVERROR(EAGAIN)`/`AVERROR_EOF` leave the packet empty.
//!
//! # Documented limits
//!
//! * `FF_CODEC_CB_TYPE_RECEIVE_PACKET` encoders, frame threading
//!   (`frame_thread_encoder`), `FF_CODEC_CAP_EOF_FLUSH`, `FF_CODEC_CAP_SETS_PKT_DTS`
//!   and the `AV_CODEC_CAP_ENCODER_RECON_FRAME` validation are not modeled:
//!   every local [`Encoder`] uses the simple encode API.
//! * The local `AVPacket` has no explicit `size` field (the payload length is
//!   the buffer length), no `opaque`/`opaque_ref` and no `side_data` pointer,
//!   so `ff_get_encode_buffer()` takes the requested size as an argument and
//!   `ff_encode_reordered_opaque()` is a no-op.
//! * `ff_alloc_packet()` allocates an exact-size refcounted buffer;
//!   `AV_INPUT_BUFFER_PADDING_SIZE` is not represented (Rust slices are
//!   bounds-checked).
//! * `encode_preinit_video()` / `encode_preinit_audio()` configuration checks,
//!   hardware frames, ICC profile generation, `AVCPBProperties` and the
//!   pass-1 statistics buffer are not modeled.
//! * `av_assert0()` sites are modeled as `AVERROR_BUG` returns instead of
//!   process aborts (the same convention as `avcodec.rs`).
//! * `ff_alloc_packet()` hands out a refcounted clone of `avci->byte_buffer`;
//!   if the encoder writes through `AVPacket::make_writable()` while the
//!   scratch copy is still referenced, the write detaches (copy-on-write).
//!   The next `ff_alloc_packet()` replaces the scratch buffer, so the stale
//!   copy is never observed.
//! * Empty `AVFrame`s are legal inputs in the local codec model, so the
//!   `buffer_frame_queued` / `in_frame_queued` flags preserve C's `buf[0]`
//!   distinction between "a frame was submitted" and "drain requested".
//!
//! # Traps
//!
//! * `AVERROR(EAGAIN)` from the encoder callback is not an error: the packet
//!   stays empty and the caller is expected to submit more frames.
//! * A drain of an encoder without `AV_CODEC_CAP_DELAY` returns
//!   `AVERROR_EOF` from the first receive after `send_frame(NULL)`.
//! * `avcodec_flush_buffers()` is a no-op for encoders without
//!   `AV_CODEC_CAP_ENCODER_FLUSH` (the state machine stays in EOF).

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

use rustmpeg_util::frame::{frame_side_data, pkt_flag};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVBuffer, AVFrame, AVPacket, AVRational, av_frame_copy_props,
    av_frame_get_buffer, av_frame_get_side_data, av_frame_move_ref, av_frame_new_side_data,
    av_frame_ref, av_frame_unref, av_rescale_q, av_sat_add64, averror,
};
use rustmpeg_util::{AVERROR_BUG, AVERROR_EOF};

use crate::avcodec::{
    AV_CODEC_CAP_DELAY, AV_CODEC_FLAG_FRAME_DURATION, AV_CODEC_FLAG2_FIXED_FRAME_SIZE,
    AVCodecContext, AVCodecInstance, AVCodecKind,
};
use crate::codec_desc::{AV_CODEC_PROP_INTRA_ONLY, AV_CODEC_PROP_REORDER, avcodec_descriptor_get};
use crate::codec_id::AVMEDIA_TYPE_AUDIO;
use crate::codec_par::AV_INPUT_BUFFER_PADDING_SIZE;
use crate::decode::{
    AV_CODEC_CAP_PARAM_CHANGE, AV_CODEC_CAP_SMALL_LAST_FRAME, av_packet_alloc, av_packet_move_ref,
    av_packet_unref, avpacket_is_empty,
};
use crate::traits::AVERROR_EAGAIN;

// ---------------------------------------------------------------------------
// EncodeContext (encode.c)
// ---------------------------------------------------------------------------

/// C `EncodeContext` fields (the `AVCodecInternal` base lives in
/// [`crate::avcodec::AVCodecInternal`]).
#[derive(Clone, Debug, Default)]
pub struct EncodeContext {
    /// `AV_PKT_FLAG_KEY` for intra-only formats.
    pub intra_only_flag: i32,
    /// An undersized audio frame was submitted: reject all later frames.
    pub last_audio_frame: bool,
}

impl EncodeContext {
    /// Zeroed context.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// State part of `ff_encode_preinit()`: intra-only packet flag and the
/// reconstructed-frame output frame. The configuration checks of
/// `encode_preinit_video()`/`encode_preinit_audio()` and threading are not
/// modeled (see module docs).
pub(crate) fn ff_encode_preinit(ctx: &mut AVCodecContext) {
    let props = avcodec_descriptor_get(ctx.codec_id).map_or(0, |d| d.props);
    let wants_recon = ctx.flags() & crate::avcodec::AV_CODEC_FLAG_RECON_FRAME != 0;
    let internal = ctx.internal();
    if props & AV_CODEC_PROP_INTRA_ONLY != 0 {
        internal.encode.intra_only_flag = pkt_flag::KEY;
    }
    if wants_recon {
        internal.recon_frame = Some(AVFrame::new());
    }
}

/// `ff_encode_flush_buffers()` (encode.c).
pub fn ff_encode_flush_buffers(ctx: &mut AVCodecContext) {
    av_frame_unref(&mut ctx.internal().in_frame);
    ctx.internal().in_frame_queued = false;
    if let Some(recon) = ctx.internal().recon_frame.as_mut() {
        av_frame_unref(recon);
    }
}

// ---------------------------------------------------------------------------
// Packet buffer helpers (encode.c / encode.h)
// ---------------------------------------------------------------------------

/// `ff_alloc_packet()` (encode.c): give the encoder a scratch packet buffer
/// of `size` bytes.
///
/// # Errors
///
/// `AVERROR(EINVAL)` for a negative/too-large size, or when the packet is not
/// blank.
pub fn ff_alloc_packet(
    ctx: &mut AVCodecContext,
    avpkt: &mut AVPacket,
    size: i64,
) -> Result<(), i32> {
    if size < 0 || size > i64::from(i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32) {
        return Err(averror(22));
    }
    // av_assert0(!avpkt->data)
    if avpkt.buf.is_some() {
        return Err(AVERROR_BUG);
    }

    let buf = AVBuffer::new(size as usize);
    ctx.internal().byte_buffer = Some(buf.clone());
    avpkt.buf = Some(buf);
    avpkt.offset = 0;
    Ok(())
}

/// `avcodec_default_get_encode_buffer()` (encode.c).
///
/// The local `AVPacket` carries no separate `size` field, so the requested
/// size is passed explicitly. `avpkt->{data,buf} != NULL` is
/// `avpkt.buf.is_some()`.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when the packet already has a buffer.
pub fn avcodec_default_get_encode_buffer(
    _ctx: &AVCodecContext,
    avpkt: &mut AVPacket,
    size: usize,
    _flags: i32,
) -> Result<(), i32> {
    if avpkt.buf.is_some() {
        return Err(averror(22));
    }
    avpkt.buf = Some(AVBuffer::new(size));
    avpkt.offset = 0;
    Ok(())
}

/// `ff_get_encode_buffer()` (encode.c): wrapper around
/// `AVCodecContext.get_encode_buffer()` (the default callback here).
///
/// # Errors
///
/// `AVERROR(EINVAL)` for an invalid size or when the callback returns no
/// buffer.
pub fn ff_get_encode_buffer(
    ctx: &AVCodecContext,
    avpkt: &mut AVPacket,
    size: i64,
    flags: i32,
) -> Result<(), i32> {
    if size < 0 || size > i64::from(i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32) {
        return Err(averror(22));
    }
    // av_assert0(!avpkt->data && !avpkt->buf)
    if avpkt.buf.is_some() {
        return Err(AVERROR_BUG);
    }

    if let Err(e) = avcodec_default_get_encode_buffer(ctx, avpkt, size as usize, flags) {
        av_packet_unref(avpkt);
        return Err(e);
    }

    if avpkt.buf.is_none() {
        av_packet_unref(avpkt);
        return Err(averror(22));
    }
    Ok(())
}

/// `encode_make_refcounted()`: local packets are always backed by an
/// [`AVBuffer`], so only the already-refcounted case exists. C allocates and
/// copies when the encoder returned a raw data pointer.
///
/// # Errors
///
/// Always `Ok` in this port.
pub fn encode_make_refcounted(_ctx: &mut AVCodecContext, avpkt: &AVPacket) -> Result<(), i32> {
    if avpkt.buf.is_some() {
        return Ok(());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Audio padding (pad_last_frame)
// ---------------------------------------------------------------------------

/// `pad_last_frame()`: build a padded copy of the last audio frame and mark
/// the padding with `AV_FRAME_DATA_SKIP_SAMPLES`.
fn pad_last_frame(
    ctx: &mut AVCodecContext,
    frame: &mut AVFrame,
    src: &AVFrame,
    out_samples: i32,
) -> Result<(), i32> {
    frame.format = src.format;
    frame.nb_samples = out_samples;
    frame.ch_layout = ctx.ch_layout();
    let mut ret = av_frame_get_buffer(frame, 0);
    if ret < 0 {
        return pad_last_frame_fail(ctx, frame, ret);
    }

    ret = av_frame_copy_props(frame, src);
    if ret < 0 {
        return pad_last_frame_fail(ctx, frame, ret);
    }

    let channels = ctx.ch_layout().nb_channels;
    let sample_fmt = ctx.sample_fmt;
    crate::decode::av_samples_copy(frame, src, 0, 0, src.nb_samples, channels, sample_fmt);
    crate::decode::av_samples_set_silence(
        frame,
        src.nb_samples,
        out_samples - src.nb_samples,
        channels,
        sample_fmt,
    );

    let discard_padding = out_samples - src.nb_samples;
    debug_assert!(discard_padding > 0);
    let Some(sd) = av_frame_new_side_data(frame, frame_side_data::SKIP_SAMPLES, 10) else {
        return pad_last_frame_fail(ctx, frame, averror(12));
    };
    let data = sd.buf.make_mut();
    rustmpeg_util::intreadwrite::av_wl32(&mut data[0..], 0);
    rustmpeg_util::intreadwrite::av_wl32(&mut data[4..], discard_padding as u32);
    rustmpeg_util::intreadwrite::av_wl16(&mut data[8..], 0);
    Ok(())
}

/// The `fail:` label of `pad_last_frame()`.
fn pad_last_frame_fail(ctx: &mut AVCodecContext, frame: &mut AVFrame, ret: i32) -> Result<(), i32> {
    av_frame_unref(frame);
    ctx.internal().encode.last_audio_frame = false;
    Err(ret)
}

// ---------------------------------------------------------------------------
// ff_encode_get_frame / packet properties
// ---------------------------------------------------------------------------

/// `ff_encode_get_frame()` (encode.c): move the buffered frame into the
/// encoder input.
///
/// # Errors
///
/// `AVERROR_EOF` while draining, `AVERROR(EAGAIN)` when no frame is
/// buffered.
pub fn ff_encode_get_frame(ctx: &mut AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    if ctx.internal_ref().draining {
        return Err(AVERROR_EOF);
    }
    if !ctx.internal_ref().buffer_frame_queued && ctx.internal_ref().buffer_frame.buf[0].is_none() {
        return Err(AVERROR_EAGAIN);
    }
    let mut buffered = std::mem::replace(&mut ctx.internal().buffer_frame, AVFrame::new());
    ctx.internal().buffer_frame_queued = false;
    av_frame_move_ref(frame, &mut buffered);
    ctx.internal().in_frame_queued = true;
    Ok(())
}

/// `ff_samples_to_time_base()` (encode.h): rescale samples from the sample
/// rate to `AVCodecContext.time_base`.
#[must_use]
pub fn ff_samples_to_time_base(ctx: &AVCodecContext, samples: i64) -> i64 {
    if samples == AV_NOPTS_VALUE {
        return AV_NOPTS_VALUE;
    }
    av_rescale_q(
        samples,
        AVRational::new(1, ctx.sample_rate()),
        ctx.time_base(),
    )
}

/// `ff_samples_from_time_base()` (encode.h).
#[must_use]
pub fn ff_samples_from_time_base(ctx: &AVCodecContext, duration: i64) -> i64 {
    if duration == 0 {
        return duration;
    }
    av_rescale_q(
        duration,
        ctx.time_base(),
        AVRational::new(1, ctx.sample_rate()),
    )
}

/// `av_packet_new_side_data()` for the local packet model: an existing entry
/// of the same type is replaced, otherwise a new `(type, data)` pair is
/// appended. Returns the payload.
fn packet_new_side_data(pkt: &mut AVPacket, type_: i32, size: usize) -> Option<&mut [u8]> {
    if let Some(i) = pkt.side_data.iter().position(|(t, _)| *t == type_) {
        pkt.side_data[i].1 = vec![0; size];
        return Some(pkt.side_data[i].1.as_mut_slice());
    }
    pkt.side_data.push((type_, vec![0; size]));
    pkt.side_data.last_mut().map(|(_, d)| d.as_mut_slice())
}

/// `encode_set_packet_props()` (encode.c): fill pts/duration of an encoded
/// packet from the source frame and forward skip/padding side data.
fn encode_set_packet_props(
    ctx: &mut AVCodecContext,
    avpkt: &mut AVPacket,
    frame: Option<&AVFrame>,
) -> Result<(), i32> {
    // C dereferences frame here; the caller only reaches this with a frame
    // when the codec has no delay (or with FF_CODEC_CAP_EOF_FLUSH).
    let Some(frame) = frame else {
        return Ok(());
    };

    if avpkt.pts == AV_NOPTS_VALUE {
        avpkt.pts = frame.pts;
        if ctx.codec_type == AVMEDIA_TYPE_AUDIO && avpkt.pts != AV_NOPTS_VALUE {
            avpkt.pts -= ff_samples_to_time_base(ctx, i64::from(ctx.initial_padding));
        }
    }

    if avpkt.duration == 0 {
        if frame.duration != 0 {
            avpkt.duration = frame.duration;
        } else if ctx.codec_type == AVMEDIA_TYPE_AUDIO {
            avpkt.duration = ff_samples_to_time_base(ctx, i64::from(frame.nb_samples));
        }
        if ctx.codec_type == AVMEDIA_TYPE_AUDIO {
            if let Some(frame_sd) = av_frame_get_side_data(frame, frame_side_data::SKIP_SAMPLES) {
                if frame_sd.size() >= 10 {
                    let data = frame_sd.data().to_vec();
                    let skip_samples = rustmpeg_util::intreadwrite::av_rl32(&data) as i32;
                    let mut discard_padding =
                        rustmpeg_util::intreadwrite::av_rl32(&data[4..]) as i32;

                    if discard_padding > 0
                        && ctx.frame_size() != 0
                        && ctx.internal_ref().encode.last_audio_frame
                    {
                        avpkt.duration = av_sat_add64(
                            avpkt.duration,
                            ff_samples_to_time_base(ctx, i64::from(ctx.initial_padding)),
                        );
                        avpkt.duration = avpkt
                            .duration
                            .min(ff_samples_to_time_base(ctx, i64::from(ctx.frame_size())));
                        discard_padding = ctx.frame_size()
                            - ff_samples_from_time_base(ctx, avpkt.duration) as i32;
                    }

                    if skip_samples > 0 || discard_padding > 0 {
                        let packet_sd = packet_new_side_data(
                            avpkt,
                            crate::avcodec::AV_PKT_DATA_SKIP_SAMPLES as i32,
                            10,
                        )
                        .ok_or_else(|| averror(12))?;
                        rustmpeg_util::intreadwrite::av_wl32(
                            &mut packet_sd[0..],
                            skip_samples as u32,
                        );
                        rustmpeg_util::intreadwrite::av_wl32(
                            &mut packet_sd[4..],
                            discard_padding as u32,
                        );
                        packet_sd[8] = data[8];
                        packet_sd[9] = data[9];
                    }
                }
            }
        }
    }

    Ok(())
}

/// `ff_encode_reordered_opaque()`: the local `AVPacket` has no opaque fields,
/// so the C `AV_CODEC_FLAG_COPY_OPAQUE` copy cannot be represented.
///
/// # Errors
///
/// Always `Ok` in this port.
pub fn ff_encode_reordered_opaque(
    _ctx: &AVCodecContext,
    _pkt: &mut AVPacket,
    _frame: Option<&AVFrame>,
) -> Result<(), i32> {
    Ok(())
}

// ---------------------------------------------------------------------------
// ff_encode_encode_cb
// ---------------------------------------------------------------------------

/// Map the C encode callback onto the trait pair (`send_frame` +
/// `receive_packet`).
fn encode_cb(
    ctx: &mut AVCodecContext,
    avpkt: &mut AVPacket,
    frame: Option<&AVFrame>,
    got_packet: &mut bool,
) -> Result<(), i32> {
    let internal = ctx.internal();
    let encoder = match &mut internal.instance {
        AVCodecInstance::Encoder(e) => e,
        AVCodecInstance::Decoder(_) => return Err(averror(22)),
    };
    match frame {
        Some(f) => encoder.send_frame(Some(f))?,
        None => encoder.send_frame(None)?,
    }
    match encoder.receive_packet() {
        Ok(pkt) => {
            *avpkt = pkt;
            *got_packet = true;
            Ok(())
        }
        Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => Ok(()),
        Err(e) => Err(e),
    }
}

/// `ff_encode_encode_cb()` (encode.c): run the encoder callback and finish
/// the packet (props, dts).
///
/// # Errors
///
/// Propagates the encoder callback error and the
/// [`encode_set_packet_props`] / [`ff_encode_reordered_opaque`] errors. The
/// packet is unref'ed on error, and `frame` is unref'ed in every case.
pub fn ff_encode_encode_cb(
    ctx: &mut AVCodecContext,
    avpkt: &mut AVPacket,
    frame: Option<&mut AVFrame>,
    got_packet: &mut bool,
) -> Result<(), i32> {
    *got_packet = false;
    let mut ret = encode_cb(ctx, avpkt, frame.as_deref(), got_packet);

    if ret.is_ok() && *got_packet {
        if avpkt.buf.is_some() {
            if let Err(e) = encode_make_refcounted(ctx, avpkt) {
                ret = Err(e);
            }
        }

        let caps = ctx.codec.map_or(0, |c| c.capabilities);
        // FF_CODEC_CAP_EOF_FLUSH is never set in the local model.
        if ret.is_ok() && (caps & AV_CODEC_CAP_DELAY as i32 == 0 || frame.is_some()) {
            if let Err(e) = encode_set_packet_props(ctx, avpkt, frame.as_deref()) {
                ret = Err(e);
            } else if let Err(e) = ff_encode_reordered_opaque(ctx, avpkt, frame.as_deref()) {
                ret = Err(e);
            }
        }

        let desc_props = avcodec_descriptor_get(ctx.codec_id).map_or(0, |d| d.props);
        if desc_props & AV_CODEC_PROP_REORDER == 0 || caps & AV_CODEC_CAP_DELAY as i32 == 0 {
            avpkt.dts = avpkt.pts;
        }

        if ret.is_err() {
            av_packet_unref(avpkt);
        }
    } else {
        av_packet_unref(avpkt);
    }

    if let Some(f) = frame {
        av_frame_unref(f);
    }

    ret
}

// ---------------------------------------------------------------------------
// Simple encode API
// ---------------------------------------------------------------------------

/// `encode_simple_internal()` (encode.c).
fn encode_simple_internal(ctx: &mut AVCodecContext, avpkt: &mut AVPacket) -> Result<(), i32> {
    if ctx.internal_ref().draining_done {
        return Err(AVERROR_EOF);
    }

    if ctx.internal_ref().in_frame.buf[0].is_none() && !ctx.internal_ref().draining {
        av_frame_unref(&mut ctx.internal().in_frame);
        let mut frame = std::mem::replace(&mut ctx.internal().in_frame, AVFrame::new());
        let ret = ff_encode_get_frame(ctx, &mut frame);
        ctx.internal().in_frame = frame;
        if let Err(e) = ret {
            if e != AVERROR_EOF {
                return Err(e);
            }
        }
    }

    let has_frame =
        ctx.internal_ref().in_frame.buf[0].is_some() || ctx.internal_ref().in_frame_queued;
    let flush;
    if !has_frame {
        let caps = ctx.codec.map_or(0, |c| c.capabilities);
        // avci->frame_thread_encoder is not modeled.
        if caps & AV_CODEC_CAP_DELAY as i32 == 0 {
            return Err(AVERROR_EOF);
        }
        // Flushing is signalled with a NULL frame.
        flush = true;
    } else {
        flush = false;
    }

    let mut got_packet = false;
    let mut frame = std::mem::replace(&mut ctx.internal().in_frame, AVFrame::new());
    let mut frame_arg = if flush { None } else { Some(&mut frame) };
    let ret = ff_encode_encode_cb(ctx, avpkt, frame_arg.as_deref_mut(), &mut got_packet);
    ctx.internal().in_frame = frame;
    ctx.internal().in_frame_queued = false;

    if ctx.internal_ref().draining && !got_packet {
        ctx.internal().draining_done = true;
    }

    ret
}

/// `encode_simple_receive_packet()` (encode.c).
fn encode_simple_receive_packet(ctx: &mut AVCodecContext, avpkt: &mut AVPacket) -> Result<(), i32> {
    while avpkt.buf.is_none() && avpkt.side_data.is_empty() {
        encode_simple_internal(ctx, avpkt)?;
    }
    Ok(())
}

/// `encode_receive_packet_internal()` (encode.c).
pub fn encode_receive_packet_internal(
    ctx: &mut AVCodecContext,
    avpkt: &mut AVPacket,
) -> Result<(), i32> {
    if ctx.internal_ref().draining_done {
        return Err(AVERROR_EOF);
    }

    debug_assert!(avpacket_is_empty(avpkt));

    // AV_CODEC_FLAG_PASS1 statistics buffer: not modeled.

    let ret = encode_simple_receive_packet(ctx, avpkt);
    if ret.is_ok() {
        avpkt.flags |= ctx.internal_ref().encode.intra_only_flag;
    }
    if ret == Err(AVERROR_EOF) {
        ctx.internal().draining_done = true;
    }
    ret
}

/// `encode_send_frame_internal()` (encode.c): validate the frame, pad the
/// last audio frame and buffer a reference for the encoder.
fn encode_send_frame_internal(ctx: &mut AVCodecContext, src: &AVFrame) -> Result<(), i32> {
    if ctx.codec_type == AVMEDIA_TYPE_AUDIO {
        // Extract audio service type metadata.
        if let Some(sd) = av_frame_get_side_data(src, frame_side_data::AUDIO_SERVICE_TYPE) {
            if sd.size() >= 4 {
                let value = rustmpeg_util::intreadwrite::av_rl32(sd.data()) as i32;
                ctx.set_option_int("audio_service_type", i64::from(value));
            }
        }

        // Check for a valid frame size.
        if ctx.frame_size() != 0 {
            // If an undersized frame was already seen, it must have been last.
            if ctx.internal_ref().encode.last_audio_frame {
                return Err(averror(22));
            }
            if src.nb_samples > ctx.frame_size() {
                return Err(averror(22));
            }
            if src.nb_samples < ctx.frame_size() {
                ctx.internal().encode.last_audio_frame = true;
                let caps = ctx.codec.map_or(0, |c| c.capabilities);
                if caps & AV_CODEC_CAP_SMALL_LAST_FRAME as i32 == 0
                    || ctx.flags2() & AV_CODEC_FLAG2_FIXED_FRAME_SIZE != 0
                {
                    let pad_samples = if ctx.internal_ref().pad_samples != 0 {
                        ctx.internal_ref().pad_samples
                    } else {
                        ctx.frame_size()
                    };
                    let out_samples = (i64::from(src.nb_samples) + i64::from(pad_samples) - 1)
                        / i64::from(pad_samples)
                        * i64::from(pad_samples);
                    if out_samples != i64::from(src.nb_samples) {
                        let mut dst =
                            std::mem::replace(&mut ctx.internal().buffer_frame, AVFrame::new());
                        let ret = pad_last_frame(ctx, &mut dst, src, out_samples as i32);
                        ctx.internal().buffer_frame = dst;
                        ret?;
                        return encode_finish(ctx);
                    }
                }
            }
        }
    } else {
        let caps = ctx.codec.map_or(0, |c| c.capabilities);
        if caps & AV_CODEC_CAP_PARAM_CHANGE as i32 == 0 {
            // The hwaccel branch (AV_PIX_FMT_FLAG_HWACCEL + hw_frames_ctx)
            // is not modeled: the local frame has no hw frames dimensions.
            if src.format != ctx.pix_fmt() || src.width != ctx.width() || src.height != ctx.height()
            {
                return Err(averror(22));
            }
        }
    }

    // The local model buffers the frame by clone. `av_frame_ref()` is used
    // when there is data; for a data-less source C allocates a buffer (and
    // fails for an unset format), which the local model has no reason to do.
    let ret = if src.buf[0].is_some() {
        av_frame_ref(&mut ctx.internal().buffer_frame, src)
    } else {
        ctx.internal().buffer_frame = src.clone();
        0
    };
    if ret < 0 {
        return Err(ret);
    }
    encode_finish(ctx)
}

/// The `finish:` label of `encode_send_frame_internal()`.
fn encode_finish(ctx: &mut AVCodecContext) -> Result<(), i32> {
    // encode_generate_icc_profile(): CONFIG_LCMS2 is not modeled.
    if ctx.flags() & AV_CODEC_FLAG_FRAME_DURATION == 0 {
        ctx.internal().buffer_frame.duration = 0;
    }
    Ok(())
}

/// `avcodec_send_frame()` (encode.c).
///
/// # Errors
///
/// * `AVERROR(EINVAL)` - not open as an encoder, or an invalid/padded frame.
/// * `AVERROR_EOF` - draining was already started.
/// * `AVERROR(EAGAIN)` - a frame is still buffered.
/// * Encoder errors from the eager encode.
pub fn avcodec_send_frame(ctx: &mut AVCodecContext, frame: Option<&AVFrame>) -> Result<(), i32> {
    if !ctx.is_open_and(AVCodecKind::Encoder) {
        return Err(averror(22));
    }

    if ctx.internal_ref().draining {
        return Err(AVERROR_EOF);
    }

    if ctx.internal_ref().buffer_frame_queued || ctx.internal_ref().buffer_frame.buf[0].is_some() {
        return Err(AVERROR_EAGAIN);
    }

    match frame {
        None => ctx.internal().draining = true,
        Some(frame) => {
            encode_send_frame_internal(ctx, frame)?;
            ctx.internal().buffer_frame_queued = true;
        }
    }

    if avpacket_is_empty(&ctx.internal_ref().buffer_pkt) {
        let mut pkt = std::mem::replace(&mut ctx.internal().buffer_pkt, av_packet_alloc());
        let ret = encode_receive_packet_internal(ctx, &mut pkt);
        ctx.internal().buffer_pkt = pkt;
        if let Err(e) = ret {
            if e != AVERROR_EAGAIN && e != AVERROR_EOF {
                return Err(e);
            }
        }
    }

    let n = ctx.frame_num();
    ctx.set_frame_num(n + 1);

    Ok(())
}

/// `avcodec_receive_packet()` (encode.c).
///
/// # Errors
///
/// `AVERROR(EINVAL)` when not open as an encoder, `AVERROR(EAGAIN)` when
/// more frames are needed, `AVERROR_EOF` when drained, or the encoder error.
pub fn avcodec_receive_packet(ctx: &mut AVCodecContext, avpkt: &mut AVPacket) -> Result<(), i32> {
    av_packet_unref(avpkt);

    if !ctx.is_open_and(AVCodecKind::Encoder) {
        return Err(averror(22));
    }

    if !avpacket_is_empty(&ctx.internal_ref().buffer_pkt) {
        av_packet_move_ref(avpkt, &mut ctx.internal().buffer_pkt);
    } else {
        encode_receive_packet_internal(ctx, avpkt)?;
    }

    Ok(())
}

/// `ff_encode_receive_frame()` (encode.c): pull the encoder's reconstructed
/// frame.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when recon output was not requested, `AVERROR(EAGAIN)`
/// when none is ready, `AVERROR_EOF` when drained.
pub fn ff_encode_receive_frame(ctx: &mut AVCodecContext, frame: &mut AVFrame) -> Result<(), i32> {
    let internal = ctx.internal();
    let draining_done = internal.draining_done;
    let Some(recon) = internal.recon_frame.as_mut() else {
        return Err(averror(22));
    };
    if recon.buf[0].is_none() {
        return Err(if draining_done {
            AVERROR_EOF
        } else {
            AVERROR_EAGAIN
        });
    }
    let mut recon = std::mem::replace(recon, AVFrame::new());
    av_frame_move_ref(frame, &mut recon);
    Ok(())
}
