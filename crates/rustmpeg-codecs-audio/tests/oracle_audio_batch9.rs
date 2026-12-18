//! Oracle tests for the batch-9 audio codecs: PCM DVD-Audio (`pcm-dvda.c`),
//! HCOM (`hcom.c`) and the `RoQ` DPCM encoder (`roqaudioenc.c`), compared
//! sample for sample / byte for byte against system `FFmpeg` 9.1.
//!
//! Fixture provenance (all embedded, so the tests need no ffmpeg at run time):
//! - `pcm_dvda/*`: the FATE DVD-Audio sample `pcm_dvda-96k24bit.aob`
//!   (fate-suite.ffmpeg.org, stereo 96 kHz 24-bit), demuxed with ffprobe 9.1
//!   into `packets.bin` (length-prefixed `u32le len` + payload) with `ref.s32`
//!   the interleaved `s32le` decode from `ffmpeg -cpuflags 0` 9.1.
//! - `hcom/*`: a crafted 8-entry HCOM file (tree dictionary, initial sample,
//!   pseudo-random bitstream) decoded by `ffmpeg -cpuflags 0` 9.1; the
//!   extradata the demuxer derives, the packet payload and the `u8` decode are
//!   embedded for both `compresstype` 1 (delta) and 0 (non-delta).
//! - `roqaudioenc/*`: deterministic mono/stereo `s16le` 22050 Hz input and the
//!   packets produced by `ffmpeg -cpuflags 0 ... -c:a roq_dpcm -f roq` 9.1
//!   (the RoQ chunk preamble plus payload is exactly the encoder packet). The
//!   `mono_short8` input ends in a 500-sample frame (padded by the generic
//!   encode layer) and `mono3` has fewer than eight frames, so its single
//!   packet is emitted by the flush call.
//!
//! Every comparison below asserts max error 0 on every sample of every frame
//! (the whole stream, not a prefix), or byte equality for the encoder.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_HCOM, AV_CODEC_ID_PCM_DVDA, AV_CODEC_ID_ROQ_DPCM, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::hcom::HcomDecoder;
use rustmpeg_codecs_audio::pcm_dvda::PcmDvdaDecoder;
use rustmpeg_codecs_audio::roqaudioenc::RoqDpcmEncoder;
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AVBuffer, AVERROR_INVALIDDATA, AVFrame, AVPacket};

/// Split the length-prefixed packet fixture (`u32le len` + payload).
fn packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        if pos + len > data.len() {
            break;
        }
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    out
}

fn ref_s32(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Assert every sample matches (max error 0) and report the first mismatch.
fn assert_sample_exact_i32(got: &[i32], want: &[i32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: sample count");
    let mut max_err = 0i64;
    let mut first = None;
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        let e = (i64::from(*a) - i64::from(*b)).abs();
        if e != 0 && first.is_none() {
            first = Some(i);
        }
        max_err = max_err.max(e);
    }
    assert_eq!(
        max_err,
        0,
        "{label}: max error {max_err} (first mismatch at sample {first:?}, \
         got {:?} want {:?})",
        first.map(|i| got[i]),
        first.map(|i| want[i])
    );
}

fn audio_param(
    codec_id: i32,
    extradata: &[u8],
    sample_rate: i32,
    channels: i32,
) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
    par.extradata = extradata.to_vec();
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout::from_mask(if channels == 2 { 0x3 } else { 0x4 });
    par
}

// ---------------------------------------------------------------------------
// PCM DVD-Audio (pcm-dvda.c)
// ---------------------------------------------------------------------------

fn decode_pcm_dvda(pk: &[u8]) -> Vec<i32> {
    let mut d = PcmDvdaDecoder::new();
    d.open(&audio_param(AV_CODEC_ID_PCM_DVDA, &[], 96000, 2))
        .unwrap();
    let mut got = Vec::new();
    for p in packets(pk) {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            let n = f.nb_samples as usize * f.channels as usize;
            got.extend(ref_s32(&f.plane(0)[..n * 4]));
        }
    }
    got
}

#[test]
fn pcm_dvda_oracle_sample_exact() {
    let got = decode_pcm_dvda(include_bytes!("pcm_dvda/packets.bin"));
    let want = ref_s32(include_bytes!("pcm_dvda/ref.s32"));
    assert_eq!(got.len(), 16024, "all samples decoded");
    assert_sample_exact_i32(&got, &want, "pcm_dvda");
}

#[test]
fn pcm_dvda_truncation_never_panics() {
    let pk = include_bytes!("pcm_dvda/packets.bin");
    let pkts = packets(pk);

    let mut d = PcmDvdaDecoder::new();
    d.open(&audio_param(AV_CODEC_ID_PCM_DVDA, &[], 96000, 2))
        .unwrap();
    // Every prefix of every packet: errors or frames, never a panic.
    for p in pkts.iter().take(4) {
        for len in (0..=p.len()).step_by(13) {
            let _ = d.send_packet(Some(&AVPacket::new(&p[..len])));
            while d.receive_frame().is_ok() {}
        }
    }
    // Random noise packets.
    let mut state = 0x1234_5678u32;
    for len in [0usize, 1, 10, 11, 12, 17, 18, 19, 64, 200] {
        let mut data = vec![0u8; len];
        for b in &mut data {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (state >> 24) as u8;
        }
        let _ = d.send_packet(Some(&AVPacket::new(&data)));
        while d.receive_frame().is_ok() {}
    }
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}

#[test]
fn pcm_dvda_invalid_packets_rejected() {
    let mut d = PcmDvdaDecoder::new();
    d.open(&audio_param(AV_CODEC_ID_PCM_DVDA, &[], 96000, 2))
        .unwrap();
    // Too small for the 11-byte header.
    assert_eq!(
        d.send_packet(Some(&AVPacket::new(&[0u8; 10]))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // Header size beyond the packet.
    let mut pkt = [0u8; 16];
    pkt[2] = 200; // private_header_length
    assert_eq!(
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // Invalid channel assignment (21 is out of range).
    let mut pkt = [0u8; 24];
    pkt[2] = 13; // header_size = 16
    pkt[9] = 21;
    assert_eq!(
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

// ---------------------------------------------------------------------------
// HCOM (hcom.c)
// ---------------------------------------------------------------------------

fn decode_hcom(ed: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut d = HcomDecoder::new();
    d.open(&audio_param(AV_CODEC_ID_HCOM, ed, 22050, 1))
        .unwrap();
    d.send_packet(Some(&AVPacket::new(payload))).unwrap();
    let mut got = Vec::new();
    while let Ok(f) = d.receive_frame() {
        got.extend_from_slice(&f.plane(0)[..f.nb_samples as usize]);
    }
    got
}

#[test]
fn hcom_delta_oracle_sample_exact() {
    let got = decode_hcom(
        include_bytes!("hcom/delta1_extradata.bin"),
        include_bytes!("hcom/delta1_payload.bin"),
    );
    let want = include_bytes!("hcom/delta1_ref.u8");
    assert_eq!(got.len(), 1600, "all samples decoded");
    assert_eq!(&got[..], &want[..], "hcom delta1");
}

#[test]
fn hcom_non_delta_oracle_sample_exact() {
    let got = decode_hcom(
        include_bytes!("hcom/delta0_extradata.bin"),
        include_bytes!("hcom/delta0_payload.bin"),
    );
    let want = include_bytes!("hcom/delta0_ref.u8");
    assert_eq!(got.len(), 1600, "all samples decoded");
    assert_eq!(&got[..], &want[..], "hcom delta0");
}

#[test]
fn hcom_truncation_never_panics() {
    let ed = include_bytes!("hcom/delta1_extradata.bin");
    let payload = include_bytes!("hcom/delta1_payload.bin");

    // Every extradata prefix either opens or errors, never panics.
    for len in 0..ed.len() {
        let mut d = HcomDecoder::new();
        let _ = d.open(&audio_param(AV_CODEC_ID_HCOM, &ed[..len], 22050, 1));
    }
    // Corrupted extradata bytes (dictionary indices may go out of range).
    let mut state = 0xDEAD_BEEFu32;
    for _ in 0..128 {
        let mut bad = ed.to_vec();
        for _ in 0..4 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let idx = (state as usize) % bad.len();
            bad[idx] ^= (state >> 24) as u8;
        }
        let mut d = HcomDecoder::new();
        let _ = d.open(&audio_param(AV_CODEC_ID_HCOM, &bad, 22050, 1));
    }

    let mut d = HcomDecoder::new();
    d.open(&audio_param(AV_CODEC_ID_HCOM, ed, 22050, 1))
        .unwrap();
    for len in (0..=payload.len()).step_by(7) {
        let _ = d.send_packet(Some(&AVPacket::new(&payload[..len])));
        while d.receive_frame().is_ok() {}
    }
    let mut state = 0x9E37_79B9u32;
    for len in [0usize, 1, 2, 5, 9, 16, 31, 64, 129, 256, 4000] {
        let mut data = vec![0u8; len];
        for b in &mut data {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (state >> 24) as u8;
        }
        let _ = d.send_packet(Some(&AVPacket::new(&data)));
        while d.receive_frame().is_ok() {}
    }
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}

#[test]
fn hcom_invalid_params_rejected() {
    let ed = include_bytes!("hcom/delta1_extradata.bin");
    // HCOM is mono only.
    let mut d = HcomDecoder::new();
    assert_eq!(
        d.open(&audio_param(AV_CODEC_ID_HCOM, ed, 22050, 2)),
        Err(AVERROR_INVALIDDATA)
    );
    // No extradata.
    let mut d = HcomDecoder::new();
    assert_eq!(
        d.open(&audio_param(AV_CODEC_ID_HCOM, &[], 22050, 1)),
        Err(AVERROR_INVALIDDATA)
    );
    // Root entry is a leaf (dict[0].l < 0).
    let mut bad = ed.to_vec();
    bad[6] = 0xFF;
    bad[7] = 0xFF;
    let mut d = HcomDecoder::new();
    assert_eq!(
        d.open(&audio_param(AV_CODEC_ID_HCOM, &bad, 22050, 1)),
        Err(AVERROR_INVALIDDATA)
    );
}

// ---------------------------------------------------------------------------
// RoQ DPCM encoder (roqaudioenc.c)
// ---------------------------------------------------------------------------

/// Feed `pcm` in 735-sample frames (the encoder's frame size), then flush;
/// collect every packet.
fn roq_encode(pcm: &[u8], channels: i32) -> Vec<Vec<u8>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ROQ_DPCM);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 22050;
    par.ch_layout = ChannelLayout::from_mask(if channels == 2 { 0x3 } else { 0x4 });
    let mut enc = RoqDpcmEncoder::new();
    enc.open(&par).unwrap();

    let frame_bytes = 735 * channels as usize * 2;
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < pcm.len() {
        let end = (pos + frame_bytes).min(pcm.len());
        let chunk = &pcm[pos..end];
        let n = chunk.len() / (channels as usize * 2);
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16;
        f.nb_samples = n as i32;
        f.channels = channels;
        f.sample_rate = 22050;
        f.buf[0] = Some(AVBuffer::from_bytes(chunk));
        f.linesize[0] = chunk.len() as i32;
        enc.send_frame(Some(&f)).unwrap();
        pos = end;
        while let Ok(p) = enc.receive_packet() {
            out.push(p.data().to_vec());
        }
    }
    enc.send_frame(None).unwrap();
    while let Ok(p) = enc.receive_packet() {
        out.push(p.data().to_vec());
    }
    out
}

fn check_roq(pcm: &[u8], channels: i32, pkts: &[u8], label: &str) {
    let expected = packets(pkts);
    let got = roq_encode(pcm, channels);
    assert_eq!(got.len(), expected.len(), "{label}: packet count");
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(g.len(), e.len(), "{label}: packet {i} size");
        if g != e {
            let at = g.iter().zip(e.iter()).position(|(a, b)| a != b).unwrap();
            panic!(
                "{label}: packet {i} differs at byte {at}: got {:02x} want {:02x}",
                g[at], e[at]
            );
        }
    }
}

#[test]
fn roq_dpcm_mono_byte_exact() {
    check_roq(
        include_bytes!("roqaudioenc/mono10.s16"),
        1,
        include_bytes!("roqaudioenc/mono10_pkts.bin"),
        "roq mono10",
    );
}

#[test]
fn roq_dpcm_stereo_byte_exact() {
    check_roq(
        include_bytes!("roqaudioenc/stereo9.s16"),
        2,
        include_bytes!("roqaudioenc/stereo9_pkts.bin"),
        "roq stereo9",
    );
}

#[test]
fn roq_dpcm_short_last_frame_padded() {
    // 7 full frames + 500 samples: the generic layer pads the tail to 735.
    check_roq(
        include_bytes!("roqaudioenc/mono_short8.s16"),
        1,
        include_bytes!("roqaudioenc/mono_short8_pkts.bin"),
        "roq mono_short8",
    );
}

#[test]
fn roq_dpcm_flush_emits_buffered() {
    // Fewer than 8 frames: nothing is emitted until the flush call.
    check_roq(
        include_bytes!("roqaudioenc/mono3.s16"),
        1,
        include_bytes!("roqaudioenc/mono3_pkts.bin"),
        "roq mono3",
    );
}

#[test]
fn roq_dpcm_invalid_params_rejected() {
    // More than two channels.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ROQ_DPCM);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 22050;
    par.ch_layout = ChannelLayout::from_mask(0x7);
    let mut enc = RoqDpcmEncoder::new();
    assert_eq!(enc.open(&par), Err(-22));
    // Wrong sample rate.
    par.ch_layout = ChannelLayout::from_mask(0x4);
    par.sample_rate = 44100;
    let mut enc = RoqDpcmEncoder::new();
    assert_eq!(enc.open(&par), Err(-22));
}

#[test]
fn roq_dpcm_arbitrary_input_never_panics() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ROQ_DPCM);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 22050;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    let mut enc = RoqDpcmEncoder::new();
    enc.open(&par).unwrap();

    let mut state = 0xDEAD_BEEFu32;
    for n in [0usize, 1, 2, 3, 735, 736, 1000] {
        let mut data = vec![0u8; n * 4];
        for b in &mut data {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (state >> 24) as u8;
        }
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16;
        f.nb_samples = n as i32;
        f.channels = 2;
        f.buf[0] = Some(AVBuffer::from_bytes(&data));
        f.linesize[0] = data.len() as i32;
        let _ = enc.send_frame(Some(&f));
        while enc.receive_packet().is_ok() {}
    }
    enc.send_frame(None).unwrap();
    while enc.receive_packet().is_ok() {}
    assert_eq!(
        enc.receive_packet().unwrap_err(),
        rustmpeg_util::AVERROR_EOF
    );
}
