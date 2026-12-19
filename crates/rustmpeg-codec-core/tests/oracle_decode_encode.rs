//! Oracle tests for the generic encode/decode cores
//! ([`rustmpeg_codec_core::decode`], [`rustmpeg_codec_core::encode`]) against
//! the C state-machine semantics of `libavcodec/decode.c` / `encode.c`
//! (`FFmpeg` release/9.1).
//!
//! The mock codecs implement the local `Decoder`/`Encoder` traits and log
//! every call; the tests drive sequences of send/receive calls and check the
//! exact error codes (`AVERROR(EAGAIN)`, `AVERROR_EOF`, `AVERROR(EINVAL)`,
//! `AVERROR_BUG`), buffering, drain and flush behaviour.
//!
//! The end-to-end check uses the existing codecs of this crate
//! (`IdentityPcmEncoder` / `IdentityPcmDecoder`) through the new core. FLAC /
//! AAC live in `rustmpeg-codecs-audio`, which depends on this crate, so they
//! cannot be imported here without a dependency cycle; their own oracle tests
//! cover them on top of this core (`cargo test -p rustmpeg-codecs-audio`).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use rustmpeg_codec_core::avcodec as core;
use rustmpeg_codec_core::avcodec::{
    AVCodec, AVCodecContext, AVCodecHandle, AVCodecInstance, AVCodecKind,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::decode as dec;
use rustmpeg_codec_core::encode as enc;
use rustmpeg_codec_core::traits::{
    AVERROR_EAGAIN, Decoder, Encoder, IdentityPcmDecoder, IdentityPcmEncoder,
};
use rustmpeg_util::intreadwrite::av_wl32;
use rustmpeg_util::{
    AV_PIX_FMT_YUV420P, AV_SAMPLE_FMT_S16, AVBuffer, AVChannelLayout, AVERROR_BUG, AVERROR_EOF,
    AVFrame, AVPacket, av_frame_new_side_data, frame_side_data,
};

// ---------------------------------------------------------------------------
// Shared mock state
// ---------------------------------------------------------------------------

#[derive(Default)]
struct DecState {
    /// Every send_packet argument (`None` = flush).
    sent: Vec<Option<AVPacket>>,
    /// Frames returned by the decoder.
    frames: VecDeque<AVFrame>,
    /// Packets held back until the flush packet.
    held: Vec<AVPacket>,
    flushed: bool,
    flush_calls: usize,
    /// Hold packets until flush (a decoder with delay).
    hold: bool,
    /// Automatically produce an audio frame per submitted packet.
    auto_frame: bool,
    /// When set, receive_frame() always returns this error.
    fail_recv: Option<i32>,
}

struct MockDecoder {
    st: Arc<Mutex<DecState>>,
    id: i32,
}

fn mock_decoder(id: i32) -> (MockDecoder, Arc<Mutex<DecState>>) {
    let st = Arc::new(Mutex::new(DecState {
        auto_frame: true,
        ..DecState::default()
    }));
    (
        MockDecoder {
            st: Arc::clone(&st),
            id,
        },
        st,
    )
}

fn frame_from_packet(pkt: &AVPacket) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = (pkt.size() / 2) as i32;
    f.sample_rate = 48000;
    f.ch_layout = AVChannelLayout::from_mask(0x4).unwrap();
    f.pts = pkt.pts;
    f.pkt_dts = pkt.dts;
    f.duration = pkt.duration;
    f.buf[0] = Some(AVBuffer::from_bytes(pkt.data()));
    f
}

impl Decoder for MockDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let mut s = self.st.lock().unwrap();
        match packet {
            None => {
                s.sent.push(None);
                s.flush_calls += 1;
                s.flushed = true;
                for p in std::mem::take(&mut s.held) {
                    s.frames.push_back(frame_from_packet(&p));
                }
            }
            Some(pkt) => {
                s.sent.push(Some(pkt.clone()));
                if s.hold {
                    s.held.push(pkt.clone());
                } else if s.auto_frame {
                    s.frames.push_back(frame_from_packet(pkt));
                }
            }
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        let mut s = self.st.lock().unwrap();
        if let Some(e) = s.fail_recv {
            return Err(e);
        }
        if let Some(f) = s.frames.pop_front() {
            return Ok(f);
        }
        if s.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        let mut s = self.st.lock().unwrap();
        s.frames.clear();
        s.held.clear();
        s.flushed = false;
        s.flush_calls = 0;
    }

    fn codec_id(&self) -> i32 {
        self.id
    }

    fn name(&self) -> &'static str {
        "mock_decoder"
    }
}

#[derive(Default)]
struct EncState {
    sent: Vec<Option<AVFrame>>,
    queue: VecDeque<AVPacket>,
    held: Vec<AVFrame>,
    flushed: bool,
    hold: bool,
    auto_packet: bool,
}

struct MockEncoder {
    st: Arc<Mutex<EncState>>,
    id: i32,
}

fn mock_encoder(id: i32) -> (MockEncoder, Arc<Mutex<EncState>>) {
    let st = Arc::new(Mutex::new(EncState {
        auto_packet: true,
        ..EncState::default()
    }));
    (
        MockEncoder {
            st: Arc::clone(&st),
            id,
        },
        st,
    )
}

fn packet_from_frame(f: &AVFrame) -> AVPacket {
    let mut p = AVPacket::new(f.plane(0));
    p.pts = f.pts;
    p.duration = f.duration;
    p.time_base = f.time_base;
    p
}

impl Encoder for MockEncoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        let mut s = self.st.lock().unwrap();
        match frame {
            None => {
                s.sent.push(None);
                s.flushed = true;
                for f in std::mem::take(&mut s.held) {
                    s.queue.push_back(packet_from_frame(&f));
                }
            }
            Some(f) => {
                s.sent.push(Some(f.clone()));
                if s.hold {
                    s.held.push(f.clone());
                } else if s.auto_packet {
                    s.queue.push_back(packet_from_frame(f));
                }
            }
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        let mut s = self.st.lock().unwrap();
        if let Some(p) = s.queue.pop_front() {
            return Ok(p);
        }
        if s.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        let mut s = self.st.lock().unwrap();
        s.queue.clear();
        s.held.clear();
        s.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        self.id
    }

    fn name(&self) -> &'static str {
        "mock_encoder"
    }
}

// ---------------------------------------------------------------------------
// Context helpers
// ---------------------------------------------------------------------------

fn audio_par() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x4);
    par
}

fn video_par() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.format = AV_PIX_FMT_YUV420P;
    par.width = 32;
    par.height = 32;
    par
}

fn open_decoder(par: &AVCodecParameters, mock: MockDecoder) -> AVCodecContext {
    let codec = AVCodec {
        name: "mock_decoder",
        long_name: "",
        media_type: par.codec_type,
        id: par.codec_id,
        capabilities: 0,
        kind: AVCodecKind::Decoder,
    };
    let mut ctx = core::avcodec_alloc_context3(Some(&codec));
    core::avcodec_parameters_to_context(&mut ctx, par).unwrap();
    let handle = AVCodecHandle {
        codec,
        instance: AVCodecInstance::Decoder(Box::new(mock)),
    };
    core::avcodec_open2(&mut ctx, Some(handle), None).unwrap();
    ctx
}

fn open_encoder(par: &AVCodecParameters, mock: MockEncoder) -> AVCodecContext {
    let codec = AVCodec {
        name: "mock_encoder",
        long_name: "",
        media_type: par.codec_type,
        id: par.codec_id,
        capabilities: 0,
        kind: AVCodecKind::Encoder,
    };
    let mut ctx = core::avcodec_alloc_context3(Some(&codec));
    core::avcodec_parameters_to_context(&mut ctx, par).unwrap();
    let handle = AVCodecHandle {
        codec,
        instance: AVCodecInstance::Encoder(Box::new(mock)),
    };
    core::avcodec_open2(&mut ctx, Some(handle), None).unwrap();
    ctx
}

fn add_cap(ctx: &mut AVCodecContext, cap: i64) {
    ctx.codec.as_mut().unwrap().capabilities |= cap as i32;
}

fn audio_frame(data: &[u8], pts: i64, nb_samples: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = nb_samples;
    f.sample_rate = 48000;
    f.ch_layout = AVChannelLayout::from_mask(0x4).unwrap();
    f.pts = pts;
    f.pkt_dts = pts;
    f.duration = i64::from(nb_samples);
    f.buf[0] = Some(AVBuffer::from_bytes(data));
    f
}

fn add_skip_samples(frame: &mut AVFrame, skip: u32, discard: u32, sr: u8, dr: u8) {
    let sd = av_frame_new_side_data(frame, frame_side_data::SKIP_SAMPLES, 10).unwrap();
    let d = sd.buf.make_mut();
    av_wl32(&mut d[0..], skip);
    av_wl32(&mut d[4..], discard);
    d[8] = sr;
    d[9] = dr;
}

fn skip_samples_payload(frame: &AVFrame) -> Option<[u8; 10]> {
    let sd = rustmpeg_util::av_frame_get_side_data(frame, frame_side_data::SKIP_SAMPLES)?;
    let d = sd.data();
    if d.len() < 10 {
        return None;
    }
    let mut out = [0u8; 10];
    out.copy_from_slice(&d[..10]);
    Some(out)
}

// ---------------------------------------------------------------------------
// Decoder state machine
// ---------------------------------------------------------------------------

#[test]
fn decode_state_machine_eagain_eof_and_flush() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_decoder(&audio_par(), mock);
    let mut frame = AVFrame::new();

    // Nothing sent yet: EAGAIN.
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EAGAIN)
    );

    // Zero-size packet with a data pointer: EINVAL.
    assert_eq!(
        dec::avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[]))),
        Err(-22)
    );

    let mut pkt = AVPacket::new(&[1u8, 2, 3, 4]);
    pkt.pts = 1024;
    dec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();

    // The eager decode on send filled buffer_frame.
    dec::avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
    assert_eq!(frame.pts, 1024);
    assert_eq!(frame.nb_samples, 2);

    // Queue drained: EAGAIN again.
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EAGAIN)
    );

    // Drain.
    dec::avcodec_send_packet(&mut ctx, None).unwrap();
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EOF)
    );
    // Sending after the drain started: EOF.
    assert_eq!(
        dec::avcodec_send_packet(&mut ctx, Some(&pkt)),
        Err(AVERROR_EOF)
    );

    // Flush resets the state machine.
    core::avcodec_flush_buffers(&mut ctx);
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EAGAIN)
    );
    dec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();
    dec::avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
    assert_eq!(frame.pts, 1024);
}

#[test]
fn decode_buffered_packet_eagain() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_decoder(&audio_par(), mock);
    let mut frame = AVFrame::new();

    let p1 = AVPacket::new(&[1u8, 2]);
    let p2 = AVPacket::new(&[3u8, 4]);
    let p3 = AVPacket::new(&[5u8, 6]);

    // p1 is decoded eagerly -> buffer_frame occupied.
    dec::avcodec_send_packet(&mut ctx, Some(&p1)).unwrap();
    // p2 is buffered (buffer_frame still occupied).
    dec::avcodec_send_packet(&mut ctx, Some(&p2)).unwrap();
    // p3 cannot be buffered: EAGAIN.
    assert_eq!(
        dec::avcodec_send_packet(&mut ctx, Some(&p3)),
        Err(AVERROR_EAGAIN)
    );

    dec::avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
    assert_eq!(frame.plane(0), &[1u8, 2]);
    dec::avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
    assert_eq!(frame.plane(0), &[3u8, 4]);
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EAGAIN)
    );
}

#[test]
fn decode_side_data_only_packet_is_not_a_drain() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_decoder(&audio_par(), mock);
    // A packet with a NULL data pointer reaches the decoder only with
    // AV_CODEC_CAP_DELAY (C's `!pkt->data` check).
    add_cap(&mut ctx, core::AV_CODEC_CAP_DELAY);

    let mut pkt = dec::av_packet_alloc();
    pkt.side_data
        .push((core::AV_PKT_DATA_SKIP_SAMPLES as i32, vec![0u8; 10]));
    // No payload but side data: queued like C `avpkt->side_data_elems`.
    dec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();

    let s = st.lock().unwrap();
    assert_eq!(s.sent.len(), 1);
    assert!(s.sent[0].is_some(), "the packet reaches the decoder");
    drop(s);

    dec::avcodec_send_packet(&mut ctx, None).unwrap();
}

#[test]
fn decode_cap_delay_flushes_delayed_frames() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().hold = true;
    let mut ctx = open_decoder(&audio_par(), mock);
    add_cap(&mut ctx, core::AV_CODEC_CAP_DELAY);
    let mut frame = AVFrame::new();

    let pkt = AVPacket::new(&[1u8, 2]);
    dec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();
    // No frame yet (held for the flush).
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EAGAIN)
    );

    dec::avcodec_send_packet(&mut ctx, None).unwrap();
    // The flush packet produced the delayed frame.
    dec::avcodec_receive_frame(&mut ctx, &mut frame).unwrap();
    assert_eq!(frame.plane(0), &[1u8, 2]);

    // Then EOF.
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EOF)
    );
    // The flush packet is passed once to obtain the delayed frame and once
    // more to discover that the decoder is drained (exactly like C).
    assert_eq!(st.lock().unwrap().flush_calls, 2);
}

#[test]
fn decode_without_cap_delay_does_not_flush_decoder() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().hold = true;
    let mut ctx = open_decoder(&audio_par(), mock);
    let mut frame = AVFrame::new();

    let pkt = AVPacket::new(&[1u8, 2]);
    dec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();
    dec::avcodec_send_packet(&mut ctx, None).unwrap();
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut frame),
        Err(AVERROR_EOF)
    );
    // No AV_CODEC_CAP_DELAY: the decoder never sees the flush packet.
    assert_eq!(st.lock().unwrap().flush_calls, 0);
}

#[test]
fn decode_discard_samples_skip_and_padding() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().auto_frame = false;
    let mut ctx = open_decoder(&audio_par(), mock);
    ctx.set_pkt_timebase(rustmpeg_util::AVRational::new(1, 48000));

    let data: Vec<u8> = (0u8..16).collect();
    let mut f = audio_frame(&data, 100, 8);
    add_skip_samples(&mut f, 2, 1, 0, 0);
    st.lock().unwrap().frames.push_back(f);

    // Get the frame into the pipeline through a packet.
    let pkt = AVPacket::new(&[9u8, 9]);
    dec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();
    let mut out = AVFrame::new();
    dec::avcodec_receive_frame(&mut ctx, &mut out).unwrap();

    assert_eq!(out.nb_samples, 5); // 8 - 2 skipped - 1 padding
    assert_eq!(out.pts, 102); // shifted by 2 samples
    assert_eq!(out.duration, 5);
    // guess_correct_pts(): first frame, both counters stay at 0 -> pts wins.
    assert_eq!(out.best_effort_timestamp, 102);
    // The 2 skipped samples were removed from the front (S16 mono: 4 bytes).
    assert_eq!(&out.plane(0)[..12], &data[4..16]);
}

#[test]
fn decode_discard_whole_frame_returns_eagain() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().auto_frame = false;
    let mut ctx = open_decoder(&audio_par(), mock);

    let mut f = audio_frame(&[0u8; 16], 7, 8);
    add_skip_samples(&mut f, 8, 0, 0, 0);
    st.lock().unwrap().frames.push_back(f);

    dec::avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[1u8]))).unwrap();
    let mut out = AVFrame::new();
    // The whole frame is discarded: the loop continues and then needs input.
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut out),
        Err(AVERROR_EAGAIN)
    );
}

#[test]
fn decode_flag2_skip_manual_keeps_side_data() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().auto_frame = false;
    let mut ctx = open_decoder(&audio_par(), mock);
    ctx.set_option_int("flags2", core::AV_CODEC_FLAG2_SKIP_MANUAL);

    let mut f = audio_frame(&[0u8; 16], 3, 8);
    add_skip_samples(&mut f, 2, 1, 7, 8);
    st.lock().unwrap().frames.push_back(f);

    dec::avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[1u8]))).unwrap();
    let mut out = AVFrame::new();
    dec::avcodec_receive_frame(&mut ctx, &mut out).unwrap();

    // No samples are removed; the side data is passed through.
    assert_eq!(out.nb_samples, 8);
    assert_eq!(out.pts, 3);
    assert_eq!(
        skip_samples_payload(&out),
        Some([2, 0, 0, 0, 1, 0, 0, 0, 7, 8])
    );
}

#[test]
fn decode_frame_validate_returns_bug() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().auto_frame = false;
    let mut ctx = open_decoder(&audio_par(), mock);
    // A frame without buffer and format.
    st.lock().unwrap().frames.push_back(AVFrame::new());

    // The invalid frame is caught by the eager decode inside send_packet
    // (C would hit av_assert0(frame->buf[0])); the model returns AVERROR_BUG.
    assert_eq!(
        dec::avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[1u8]))),
        Err(AVERROR_BUG)
    );
    let mut out = AVFrame::new();
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut out),
        Err(AVERROR_EAGAIN)
    );
    assert!(out.buf[0].is_none(), "the failed frame was unref'd");
}

#[test]
fn decode_draining_error_limit() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().fail_recv = Some(rustmpeg_util::AVERROR_INVALIDDATA);
    let mut ctx = open_decoder(&audio_par(), mock);
    add_cap(&mut ctx, core::AV_CODEC_CAP_DELAY);
    dec::avcodec_send_packet(&mut ctx, None).unwrap();
    let mut out = AVFrame::new();

    // nb_errors_max = 20 + 1 (no threads): the first 21 errors are returned.
    for _ in 0..21 {
        assert_eq!(
            dec::avcodec_receive_frame(&mut ctx, &mut out),
            Err(rustmpeg_util::AVERROR_INVALIDDATA)
        );
    }
    // The 22nd drains with AVERROR_BUG and forces EOF afterwards.
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut out),
        Err(AVERROR_BUG)
    );
    assert_eq!(
        dec::avcodec_receive_frame(&mut ctx, &mut out),
        Err(AVERROR_EOF)
    );
}

#[test]
fn decode_cropping_invalid_and_unaligned() {
    let (mock, st) = mock_decoder(AV_CODEC_ID_H264);
    st.lock().unwrap().auto_frame = false;
    let mut ctx = open_decoder(&video_par(), mock);
    let mut out = AVFrame::new();

    // Invalid crop rectangle: silently zeroed (C warns), frame survives.
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 32;
    f.height = 32;
    rustmpeg_util::av_frame_get_buffer(&mut f, 32);
    f.crop_left = 32;
    st.lock().unwrap().frames.push_back(f);
    dec::avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[1u8]))).unwrap();
    dec::avcodec_receive_frame(&mut ctx, &mut out).unwrap();
    assert_eq!(out.width, 32);
    assert_eq!(out.crop_left, 0);

    // Valid crop with AV_CODEC_FLAG_UNALIGNED: exact crop applied.
    ctx.set_option_int("flags", core::AV_CODEC_FLAG_UNALIGNED);
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 32;
    f.height = 32;
    rustmpeg_util::av_frame_get_buffer(&mut f, 32);
    f.crop_left = 4;
    f.crop_top = 4;
    f.crop_right = 4;
    f.crop_bottom = 4;
    st.lock().unwrap().frames.push_back(f);
    dec::avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[1u8]))).unwrap();
    dec::avcodec_receive_frame(&mut ctx, &mut out).unwrap();
    assert_eq!(out.width, 24);
    assert_eq!(out.height, 24);
    assert_eq!(out.data_offset[0], 4 * out.linesize[0] as usize + 4);

    // apply_cropping = 0: the crop rectangle is left untouched.
    ctx.set_option_int("apply_cropping", 0);
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 32;
    f.height = 32;
    rustmpeg_util::av_frame_get_buffer(&mut f, 32);
    f.crop_left = 4;
    f.crop_right = 4;
    st.lock().unwrap().frames.push_back(f);
    dec::avcodec_send_packet(&mut ctx, Some(&AVPacket::new(&[1u8]))).unwrap();
    dec::avcodec_receive_frame(&mut ctx, &mut out).unwrap();
    assert_eq!(out.width, 32);
    assert_eq!(out.crop_left, 4);
}

#[test]
fn decode_param_change_side_data() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_decoder(&audio_par(), mock);

    let mut param_pkt = AVPacket::new(&[1u8]);
    let mut payload = Vec::new();
    payload.extend_from_slice(&4u32.to_le_bytes()); // AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE
    payload.extend_from_slice(&44100u32.to_le_bytes());
    param_pkt
        .side_data
        .push((core::AV_PKT_DATA_PARAM_CHANGE as i32, payload.clone()));

    // Unsupported parameter change: ignored unless AV_EF_EXPLODE is set.
    dec::avcodec_send_packet(&mut ctx, Some(&param_pkt)).unwrap();
    assert_eq!(ctx.sample_rate(), 48000);
    // Consume the eagerly decoded frame so the next send decodes eagerly.
    let mut frame = AVFrame::new();
    dec::avcodec_receive_frame(&mut ctx, &mut frame).unwrap();

    ctx.set_option_int("err_detect", core::AV_EF_EXPLODE);
    assert_eq!(
        dec::avcodec_send_packet(&mut ctx, Some(&param_pkt)),
        Err(-22)
    );

    // With AV_CODEC_CAP_PARAM_CHANGE the new sample rate is applied.
    add_cap(&mut ctx, dec::AV_CODEC_CAP_PARAM_CHANGE);
    ctx.set_option_int("err_detect", 0);
    dec::avcodec_send_packet(&mut ctx, Some(&param_pkt)).unwrap();
    assert_eq!(ctx.sample_rate(), 44100);
}

#[test]
fn decode_frame_props_from_last_packet() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_decoder(&audio_par(), mock);

    let mut pkt = AVPacket::new(&[1u8, 2, 3, 4]);
    pkt.pts = 42;
    pkt.duration = 7;
    pkt.flags = rustmpeg_util::pkt_flag::DISCARD;
    pkt.side_data.push((
        core::AV_PKT_DATA_SKIP_SAMPLES as i32,
        vec![1, 0, 0, 0, 2, 0, 0, 0, 3, 4],
    ));
    dec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();

    let mut frame = AVFrame::new();
    dec::ff_decode_frame_props(&ctx, &mut frame).unwrap();
    assert_eq!(frame.pts, 42);
    assert_eq!(frame.duration, 7);
    assert_eq!(
        frame.flags & rustmpeg_util::frame_flag::DISCARD,
        rustmpeg_util::frame_flag::DISCARD
    );
    assert_eq!(
        skip_samples_payload(&frame),
        Some([1, 0, 0, 0, 2, 0, 0, 0, 3, 4])
    );
    // fill_frame_props() pulled the context values.
    assert_eq!(frame.sample_rate, 48000);
    assert_eq!(frame.format, AV_SAMPLE_FMT_S16);
}

// ---------------------------------------------------------------------------
// Encoder state machine
// ---------------------------------------------------------------------------

#[test]
fn encode_state_machine_eagain_eof_and_flush() {
    let (mock, _st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut par = audio_par();
    par.sample_rate = 44100;
    let mut ctx = open_encoder(&par, mock);
    let mut pkt = AVPacket::new(&[]);

    assert_eq!(
        enc::avcodec_receive_packet(&mut ctx, &mut pkt),
        Err(AVERROR_EAGAIN)
    );

    let frame = audio_frame(b"abcd", 7, 2);
    enc::avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
    enc::avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();
    assert_eq!(pkt.data(), b"abcd");
    assert_eq!(pkt.pts, 7);

    assert_eq!(
        enc::avcodec_receive_packet(&mut ctx, &mut pkt),
        Err(AVERROR_EAGAIN)
    );

    enc::avcodec_send_frame(&mut ctx, None).unwrap();
    assert_eq!(
        enc::avcodec_receive_packet(&mut ctx, &mut pkt),
        Err(AVERROR_EOF)
    );
    assert_eq!(enc::avcodec_send_frame(&mut ctx, None), Err(AVERROR_EOF));
    assert_eq!(
        enc::avcodec_send_frame(&mut ctx, Some(&frame)),
        Err(AVERROR_EOF)
    );

    // Without AV_CODEC_CAP_ENCODER_FLUSH the flush is a no-op: EOF stays.
    core::avcodec_flush_buffers(&mut ctx);
    assert_eq!(
        enc::avcodec_receive_packet(&mut ctx, &mut pkt),
        Err(AVERROR_EOF)
    );

    // With the capability declared, the state machine resets.
    add_cap(&mut ctx, core::AV_CODEC_CAP_ENCODER_FLUSH);
    core::avcodec_flush_buffers(&mut ctx);
    assert_eq!(
        enc::avcodec_receive_packet(&mut ctx, &mut pkt),
        Err(AVERROR_EAGAIN)
    );
    // ... and the encoder is usable again.
    enc::avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
    enc::avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();
    assert_eq!(pkt.data(), b"abcd");
}

#[test]
fn encode_cap_delay_flushes_delayed_packet() {
    let (mock, st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    st.lock().unwrap().hold = true;
    let mut par = audio_par();
    par.sample_rate = 48000;
    let mut ctx = open_encoder(&par, mock);
    add_cap(&mut ctx, core::AV_CODEC_CAP_DELAY);
    let mut pkt = AVPacket::new(&[]);

    let frame = audio_frame(b"abcd", 11, 2);
    enc::avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
    // Held by the encoder: nothing to receive yet.
    assert_eq!(
        enc::avcodec_receive_packet(&mut ctx, &mut pkt),
        Err(AVERROR_EAGAIN)
    );

    enc::avcodec_send_frame(&mut ctx, None).unwrap();
    enc::avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();
    assert_eq!(pkt.data(), b"abcd");
    assert_eq!(pkt.pts, 11);

    assert_eq!(
        enc::avcodec_receive_packet(&mut ctx, &mut pkt),
        Err(AVERROR_EOF)
    );
}

#[test]
fn encode_frame_size_pads_last_frame() {
    let (mock, st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut par = audio_par();
    par.frame_size = 8;
    let mut ctx = open_encoder(&par, mock);

    let frame = audio_frame(&[0u8; 10], 0, 5);
    enc::avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
    let mut pkt = AVPacket::new(&[]);
    enc::avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();

    let s = st.lock().unwrap();
    let sent = s.sent[0].as_ref().unwrap();
    assert_eq!(sent.nb_samples, 8, "padded to frame_size");
    assert_eq!(
        skip_samples_payload(sent),
        Some([0, 0, 0, 0, 3, 0, 0, 0, 0, 0]),
        "discard padding marks the 3 silence samples"
    );
    drop(s);

    // An undersized frame must be the last one.
    assert_eq!(enc::avcodec_send_frame(&mut ctx, Some(&frame)), Err(-22));
}

#[test]
fn encode_small_last_frame_cap_disables_padding() {
    let (mock, st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut par = audio_par();
    par.frame_size = 8;
    let mut ctx = open_encoder(&par, mock);
    add_cap(&mut ctx, dec::AV_CODEC_CAP_SMALL_LAST_FRAME);

    let frame = audio_frame(&[0u8; 10], 0, 5);
    enc::avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
    let mut pkt = AVPacket::new(&[]);
    enc::avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();

    let s = st.lock().unwrap();
    assert_eq!(s.sent[0].as_ref().unwrap().nb_samples, 5);
}

#[test]
fn encode_fixed_frame_size_flag_forces_padding() {
    let (mock, st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut par = audio_par();
    par.frame_size = 8;
    let mut ctx = open_encoder(&par, mock);
    add_cap(&mut ctx, dec::AV_CODEC_CAP_SMALL_LAST_FRAME);
    ctx.set_option_int("flags2", core::AV_CODEC_FLAG2_FIXED_FRAME_SIZE);

    let frame = audio_frame(&[0u8; 10], 0, 5);
    enc::avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
    let mut pkt = AVPacket::new(&[]);
    enc::avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();

    let s = st.lock().unwrap();
    assert_eq!(s.sent[0].as_ref().unwrap().nb_samples, 8);
}

#[test]
fn encode_skip_samples_side_data_forwarded() {
    let (mock, _st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut par = audio_par();
    par.sample_rate = 48000;
    let mut ctx = open_encoder(&par, mock);

    let mut frame = audio_frame(&[0u8; 20], 100, 10);
    add_skip_samples(&mut frame, 1, 2, 3, 4);
    enc::avcodec_send_frame(&mut ctx, Some(&frame)).unwrap();
    let mut pkt = AVPacket::new(&[]);
    enc::avcodec_receive_packet(&mut ctx, &mut pkt).unwrap();

    assert_eq!(pkt.pts, 100);
    assert_eq!(pkt.duration, 10);
    let sd = pkt
        .side_data
        .iter()
        .find(|(t, _)| *t == core::AV_PKT_DATA_SKIP_SAMPLES as i32)
        .map(|(_, d)| d.clone())
        .unwrap();
    assert_eq!(&sd[..10], &[1, 0, 0, 0, 2, 0, 0, 0, 3, 4]);
}

#[test]
fn encode_frame_duration_flag() {
    // Without AV_CODEC_FLAG_FRAME_DURATION the duration is cleared.
    let (mock, st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_encoder(&audio_par(), mock);
    enc::avcodec_send_frame(&mut ctx, Some(&audio_frame(b"ab", 1, 1))).unwrap();
    assert_eq!(st.lock().unwrap().sent[0].as_ref().unwrap().duration, 0);

    // With the flag it is preserved.
    let (mock, st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_encoder(&audio_par(), mock);
    ctx.set_option_int("flags", core::AV_CODEC_FLAG_FRAME_DURATION);
    enc::avcodec_send_frame(&mut ctx, Some(&audio_frame(b"ab", 1, 1))).unwrap();
    assert_eq!(st.lock().unwrap().sent[0].as_ref().unwrap().duration, 1);
}

#[test]
fn encode_buffer_helpers() {
    let (mock, _st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_encoder(&audio_par(), mock);

    let mut pkt = dec::av_packet_alloc();
    enc::ff_alloc_packet(&mut ctx, &mut pkt, 100).unwrap();
    assert_eq!(pkt.size(), 100);
    assert_eq!(pkt.buf.as_ref().unwrap().len(), 100);

    // Non-blank packet: av_assert0 -> AVERROR_BUG.
    assert_eq!(
        enc::ff_alloc_packet(&mut ctx, &mut pkt, 10),
        Err(AVERROR_BUG)
    );
    // Invalid sizes.
    let mut blank = dec::av_packet_alloc();
    assert_eq!(enc::ff_alloc_packet(&mut ctx, &mut blank, -1), Err(-22));

    let mut pkt2 = dec::av_packet_alloc();
    enc::ff_get_encode_buffer(&ctx, &mut pkt2, 64, 0).unwrap();
    assert_eq!(pkt2.size(), 64);
    assert_eq!(
        enc::ff_get_encode_buffer(&ctx, &mut pkt2, 64, 0),
        Err(AVERROR_BUG)
    );
    assert_eq!(
        enc::avcodec_default_get_encode_buffer(&ctx, &mut pkt2, 8, 0),
        Err(-22)
    );
}

#[test]
fn encode_receive_frame_without_recon_is_einval() {
    let (mock, _st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_encoder(&audio_par(), mock);
    let mut frame = AVFrame::new();
    assert_eq!(dec::avcodec_receive_frame(&mut ctx, &mut frame), Err(-22));
}

// ---------------------------------------------------------------------------
// get_buffer / reget_buffer
// ---------------------------------------------------------------------------

#[test]
fn get_buffer_audio_and_max_samples() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    let mut ctx = open_decoder(&audio_par(), mock);

    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = 100;
    f.ch_layout = AVChannelLayout::from_mask(0x4).unwrap();
    dec::ff_get_buffer(&mut ctx, &mut f, 0).unwrap();
    assert!(f.buf[0].is_some());

    ctx.set_option_int("max_samples", 10);
    let mut g = AVFrame::new();
    g.format = AV_SAMPLE_FMT_S16;
    g.nb_samples = 100;
    g.ch_layout = AVChannelLayout::from_mask(0x4).unwrap();
    assert_eq!(dec::ff_get_buffer(&mut ctx, &mut g, 0), Err(-22));
    assert!(g.buf[0].is_none(), "the failed frame was unref'd");
}

#[test]
fn get_buffer_video_dimensions_and_prefilled_data() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_H264);
    let mut ctx = open_decoder(&video_par(), mock);

    let mut f = AVFrame::new();
    dec::ff_get_buffer(&mut ctx, &mut f, 0).unwrap();
    assert_eq!(f.width, 32);
    assert_eq!(f.height, 32);
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    assert!(f.buf[0].is_some());
    assert_eq!(ctx.sw_pix_fmt, AV_PIX_FMT_YUV420P);

    // Pre-filled data is rejected.
    let mut g = AVFrame::new();
    g.buf[0] = Some(AVBuffer::new(8));
    assert_eq!(dec::ff_get_buffer(&mut ctx, &mut g, 0), Err(-22));

    // Unset pixel format is rejected.
    ctx.set_pix_fmt(rustmpeg_util::AV_PIX_FMT_NONE);
    let mut h = AVFrame::new();
    assert_eq!(dec::ff_get_buffer(&mut ctx, &mut h, 0), Err(-22));

    // Hardware frames are not modeled: AVERROR(ENOSYS).
    let mut hw = AVFrame::new();
    hw.hw_frames_ctx = Some(AVBuffer::new(1));
    assert_eq!(
        dec::avcodec_default_get_buffer2(&ctx, &mut hw, 0),
        -38
    );
}

#[test]
fn reget_buffer_reallocates_shared_frame_and_keeps_data() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_H264);
    let mut ctx = open_decoder(&video_par(), mock);

    let mut f = AVFrame::new();
    dec::ff_get_buffer(&mut ctx, &mut f, 0).unwrap();
    f.plane_mut(0)[..4].copy_from_slice(&[9, 8, 7, 6]);

    // Read-only: no reallocation even when shared.
    let shared = f.clone();
    dec::ff_reget_buffer(&mut ctx, &mut f, dec::FF_REGET_BUFFER_FLAG_READONLY).unwrap();
    assert_eq!(&f.plane(0)[..4], &[9, 8, 7, 6]);
    drop(shared);

    // Shared + writable request: new buffer, data copied.
    let shared = f.clone();
    assert!(!f.is_writable());
    dec::ff_reget_buffer(&mut ctx, &mut f, 0).unwrap();
    assert!(f.is_writable());
    assert_eq!(&f.plane(0)[..4], &[9, 8, 7, 6]);
    drop(shared);
}

// ---------------------------------------------------------------------------
// End-to-end: existing codecs through the new core
// ---------------------------------------------------------------------------

#[test]
fn end_to_end_identity_codec() {
    // --- encode ---
    let par = audio_par();
    let codec = AVCodec {
        name: "pcm_identity_test_double",
        long_name: "",
        media_type: AVMEDIA_TYPE_AUDIO,
        id: AV_CODEC_ID_PCM_S16LE,
        capabilities: 0,
        kind: AVCodecKind::Encoder,
    };
    let mut ectx = core::avcodec_alloc_context3(Some(&codec));
    core::avcodec_parameters_to_context(&mut ectx, &par).unwrap();
    let handle = AVCodecHandle {
        codec,
        instance: AVCodecInstance::Encoder(Box::new(IdentityPcmEncoder::new(
            AV_CODEC_ID_PCM_S16LE,
        ))),
    };
    core::avcodec_open2(&mut ectx, Some(handle), None).unwrap();

    let inputs: Vec<Vec<u8>> = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]];
    let mut packets = Vec::new();
    for (i, data) in inputs.iter().enumerate() {
        let mut f = AVFrame::new();
        f.pts = i as i64 * 100;
        f.buf[0] = Some(AVBuffer::from_bytes(data));
        enc::avcodec_send_frame(&mut ectx, Some(&f)).unwrap();
        let mut pkt = AVPacket::new(&[]);
        enc::avcodec_receive_packet(&mut ectx, &mut pkt).unwrap();
        packets.push(pkt);
    }
    enc::avcodec_send_frame(&mut ectx, None).unwrap();

    // --- decode ---
    let codec = AVCodec {
        name: "pcm_identity_test_double",
        long_name: "",
        media_type: AVMEDIA_TYPE_AUDIO,
        id: AV_CODEC_ID_PCM_S16LE,
        capabilities: 0,
        kind: AVCodecKind::Decoder,
    };
    let mut dctx = core::avcodec_alloc_context3(Some(&codec));
    core::avcodec_parameters_to_context(&mut dctx, &par).unwrap();
    let handle = AVCodecHandle {
        codec,
        instance: AVCodecInstance::Decoder(Box::new(IdentityPcmDecoder::new(
            AV_CODEC_ID_PCM_S16LE,
        ))),
    };
    core::avcodec_open2(&mut dctx, Some(handle), None).unwrap();

    for (i, pkt) in packets.iter().enumerate() {
        dec::avcodec_send_packet(&mut dctx, Some(pkt)).unwrap();
        let mut out = AVFrame::new();
        dec::avcodec_receive_frame(&mut dctx, &mut out).unwrap();
        assert_eq!(out.plane(0), inputs[i].as_slice());
        assert_eq!(out.pts, i as i64 * 100);
    }
    dec::avcodec_send_packet(&mut dctx, None).unwrap();
    let mut out = AVFrame::new();
    assert_eq!(
        dec::avcodec_receive_frame(&mut dctx, &mut out),
        Err(AVERROR_EOF)
    );
}

// ------------------------------------------------------------------------
// Small helper ports
// ------------------------------------------------------------------------

#[test]
fn packet_helpers() {
    let mut p = dec::av_packet_alloc();
    assert!(dec::avpacket_is_empty(&p));
    assert!(!dec::avpacket_has_data(&p));
    assert_eq!(p.pts, rustmpeg_util::AV_NOPTS_VALUE);
    assert_eq!(p.pos, -1);

    let src = AVPacket::new(&[1, 2, 3]);
    dec::av_packet_ref(&mut p, &src).unwrap();
    assert_eq!(p.data(), &[1, 2, 3]);
    assert_eq!(p.buf.as_ref().unwrap().ref_count(), 2);
    assert!(!dec::avpacket_is_empty(&p));

    let mut dst = dec::av_packet_alloc();
    dec::av_packet_move_ref(&mut dst, &mut p);
    assert_eq!(dst.data(), &[1, 2, 3]);
    assert!(dec::avpacket_is_empty(&p));

    dec::av_packet_unref(&mut dst);
    assert!(dec::avpacket_is_empty(&dst));
}

#[test]
fn samples_to_time_base_helpers() {
    let (mock, _st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut par = audio_par();
    par.sample_rate = 48000;
    let ctx = open_encoder(&par, mock);
    assert_eq!(enc::ff_samples_to_time_base(&ctx, 480), 480); // 1/48000 time base
    assert_eq!(enc::ff_samples_from_time_base(&ctx, 480), 480);
    assert_eq!(
        enc::ff_samples_to_time_base(&ctx, rustmpeg_util::AV_NOPTS_VALUE),
        rustmpeg_util::AV_NOPTS_VALUE
    );
    assert_eq!(enc::ff_samples_from_time_base(&ctx, 0), 0);
}

#[test]
fn send_receive_wrong_direction_is_einval() {
    let (mock, _st) = mock_decoder(AV_CODEC_ID_PCM_S16LE);
    let mut dctx = open_decoder(&audio_par(), mock);
    assert_eq!(enc::avcodec_send_frame(&mut dctx, None), Err(-22));
    assert_eq!(
        enc::avcodec_receive_packet(&mut dctx, &mut AVPacket::new(&[])),
        Err(-22)
    );

    let (mock, _st) = mock_encoder(AV_CODEC_ID_PCM_S16LE);
    let mut ectx = open_encoder(&audio_par(), mock);
    assert_eq!(dec::avcodec_send_packet(&mut ectx, None), Err(-22));
    let mut frame = AVFrame::new();
    assert_eq!(dec::avcodec_receive_frame(&mut ectx, &mut frame), Err(-22));
}
