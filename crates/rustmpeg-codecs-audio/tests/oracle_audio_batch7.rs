//! Oracle tests for the batch-7 audio encoders: PCM Blu-ray, PCM DVD and
//! DFPWM, compared byte for byte against system `FFmpeg` 9.1.
//!
//! Fixture provenance (all embedded, so the tests need no ffmpeg at run time):
//! - `pcm_blurayenc/*`: raw PCM inputs plus the packet stream produced by
//!   `ffmpeg -c:a pcm_bluray`, muxed to MPEG-TS and demuxed back to raw
//!   packets (`-c copy -f data`); the packets are length-prefixed
//!   (`u32le len` + payload).
//! - `pcm_dvdenc/*`: the same pipeline with `-c:a pcm_dvd`.
//! - `dfpwmenc/*`: raw `u8` PCM inputs and the length-prefixed packet stream
//!   produced by `ffmpeg -c:a dfpwm -f dfpwm`.
//!
//! The encoders are deterministic, so "sample-exact" here is byte-exact
//! (max error 0) on every packet.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DFPWM, AV_CODEC_ID_PCM_BLURAY, AV_CODEC_ID_PCM_DVD, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::dfpwmenc::DfpwmEncoder;
use rustmpeg_codecs_audio::pcm_blurayenc::PcmBlurayEncoder;
use rustmpeg_codecs_audio::pcm_dvdenc::PcmDvdEncoder;
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_U8, AVBuffer, AVERROR_EOF, AVFrame,
    AVPacket,
};

/// Split the length-prefixed packet fixture (`u32le len` + payload).
fn packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    out
}

fn assert_bytes(got: &[u8], want: &[u8], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: byte count");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let lo = i.saturating_sub(8);
        let hi = (i + 9).min(got.len());
        panic!(
            "{label}: first diff at byte {i}: got {:?} want {:?}",
            &got[lo..hi],
            &want[lo..hi]
        );
    }
}

fn audio_frame(data: &[u8], nb_samples: i32, fmt: i32, channels: i32, mask: u64) -> AVFrame {
    let mut f = AVFrame::new();
    f.nb_samples = nb_samples;
    f.format = fmt;
    f.ch_layout = rustmpeg_util::AVChannelLayout {
        order: 1, // AV_CHANNEL_ORDER_NATIVE
        nb_channels: channels,
        mask,
        map: Vec::new(),
    };
    f.buf[0] = Some(AVBuffer::from_bytes(data));
    f.linesize[0] = data.len() as i32;
    f
}

// ---------------------------------------------------------------------------
// pcm_blurayenc
// ---------------------------------------------------------------------------

fn run_bluray(inp: &[u8], pkts_data: &[u8], fmt: i32, channels: i32, mask: u64) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    par.format = fmt;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(mask);
    let mut e = PcmBlurayEncoder::new();
    e.open(&par).unwrap();

    let fs = e.frame_size() as usize;
    let bps = if fmt == AV_SAMPLE_FMT_S16 { 2 } else { 4 };
    let frame_bytes = fs * channels as usize * bps;
    assert_eq!(inp.len() % frame_bytes, 0, "fixture is whole frames");

    let want = packets(pkts_data);
    let mut got = Vec::new();
    for chunk in inp.chunks(frame_bytes) {
        let f = audio_frame(chunk, fs as i32, fmt, channels, mask);
        e.send_frame(Some(&f)).unwrap();
        while let Ok(p) = e.receive_packet() {
            got.push(p);
        }
    }
    assert_eq!(got.len(), want.len(), "packet count");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_bytes(g.data(), w, &format!("pcm_blurayenc packet {i}"));
    }
}

#[test]
fn pcm_blurayenc_s16_stereo_oracle_byte_exact() {
    run_bluray(
        include_bytes!("pcm_blurayenc/s16_stereo.in.pcm"),
        include_bytes!("pcm_blurayenc/s16_stereo.pkts.bin"),
        AV_SAMPLE_FMT_S16,
        2,
        0x3,
    );
}

#[test]
fn pcm_blurayenc_s16_51_oracle_byte_exact() {
    // 5.1 (side) exercises the L/R/C/LBack/RBack/LF reordering.
    run_bluray(
        include_bytes!("pcm_blurayenc/s16_51.in.pcm"),
        include_bytes!("pcm_blurayenc/s16_51.pkts.bin"),
        AV_SAMPLE_FMT_S16,
        6,
        0x60F,
    );
}

#[test]
fn pcm_blurayenc_s32_stereo_oracle_byte_exact() {
    run_bluray(
        include_bytes!("pcm_blurayenc/s32_stereo.in.pcm"),
        include_bytes!("pcm_blurayenc/s32_stereo.pkts.bin"),
        AV_SAMPLE_FMT_S32,
        2,
        0x3,
    );
}

/// 7.1 with `s32` input hits the upstream quirk where the low 24 bits are
/// written verbatim (no `>> 8`), unlike every other branch.
#[test]
fn pcm_blurayenc_s32_71_oracle_byte_exact() {
    run_bluray(
        include_bytes!("pcm_blurayenc/s32_71.in.pcm"),
        include_bytes!("pcm_blurayenc/s32_71.pkts.bin"),
        AV_SAMPLE_FMT_S32,
        8,
        0x63F,
    );
}

#[test]
fn pcm_blurayenc_truncation_never_panics() {
    let inp = include_bytes!("pcm_blurayenc/s16_stereo.in.pcm");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    let mut e = PcmBlurayEncoder::new();
    e.open(&par).unwrap();

    for len in (0..=inp.len()).step_by(97) {
        let f = audio_frame(&inp[..len], 240, AV_SAMPLE_FMT_S16, 2, 0x3);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    // Empty / negative frame sizes emit no packet and never panic.
    for nb in [0i32, -1] {
        let f = audio_frame(&[], nb, AV_SAMPLE_FMT_S16, 2, 0x3);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    // Every accepted layout encodes without panicking even with a short plane.
    for mask in [0x4u64, 0x7, 0x103, 0x107, 0x603, 0x607, 0x60F, 0x637, 0x63F] {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
        par.format = AV_SAMPLE_FMT_S32;
        par.sample_rate = 96000;
        par.ch_layout = ChannelLayout::from_mask(mask);
        let mut e = PcmBlurayEncoder::new();
        e.open(&par).unwrap();
        let f = audio_frame(&[1, 2, 3], 8, AV_SAMPLE_FMT_S32, par.ch_layout.nb_channels, mask);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    e.send_frame(None).unwrap();
    assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn pcm_blurayenc_invalid_params_rejected() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    par.format = AV_SAMPLE_FMT_U8; // not advertised
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    assert!(PcmBlurayEncoder::new().open(&par).is_err());

    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 44100; // not advertised
    assert!(PcmBlurayEncoder::new().open(&par).is_err());

    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x33); // quad: not in the switch
    assert!(PcmBlurayEncoder::new().open(&par).is_err());

    // Encoding before open fails cleanly.
    let mut e = PcmBlurayEncoder::new();
    let f = audio_frame(&[0; 8], 2, AV_SAMPLE_FMT_S16, 2, 0x3);
    assert!(e.send_frame(Some(&f)).is_err());
}

// ---------------------------------------------------------------------------
// pcm_dvdenc
// ---------------------------------------------------------------------------

fn run_dvd(inp: &[u8], pkts_data: &[u8], fmt: i32, channels: i32, mask: u64) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD);
    par.format = fmt;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(mask);
    let mut e = PcmDvdEncoder::new();
    e.open(&par).unwrap();

    let fs = e.frame_size() as usize;
    let bps = if fmt == AV_SAMPLE_FMT_S16 { 2 } else { 4 };
    let frame_bytes = fs * channels as usize * bps;
    assert_eq!(inp.len() % frame_bytes, 0, "fixture is whole frames");

    let want = packets(pkts_data);
    let mut got = Vec::new();
    for chunk in inp.chunks(frame_bytes) {
        let f = audio_frame(chunk, fs as i32, fmt, channels, mask);
        e.send_frame(Some(&f)).unwrap();
        while let Ok(p) = e.receive_packet() {
            got.push(p);
        }
    }
    assert_eq!(got.len(), want.len(), "packet count");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_bytes(g.data(), w, &format!("pcm_dvdenc packet {i}"));
    }
}

#[test]
fn pcm_dvdenc_s16_stereo_oracle_byte_exact() {
    run_dvd(
        include_bytes!("pcm_dvdenc/s16_stereo.in.pcm"),
        include_bytes!("pcm_dvdenc/s16_stereo.pkts.bin"),
        AV_SAMPLE_FMT_S16,
        2,
        0x3,
    );
}

#[test]
fn pcm_dvdenc_s32_stereo_oracle_byte_exact() {
    run_dvd(
        include_bytes!("pcm_dvdenc/s32_stereo.in.pcm"),
        include_bytes!("pcm_dvdenc/s32_stereo.pkts.bin"),
        AV_SAMPLE_FMT_S32,
        2,
        0x3,
    );
}

/// Mono `s32` shares one 12-byte group between two sample pairs.
#[test]
fn pcm_dvdenc_s32_mono_oracle_byte_exact() {
    run_dvd(
        include_bytes!("pcm_dvdenc/s32_mono.in.pcm"),
        include_bytes!("pcm_dvdenc/s32_mono.pkts.bin"),
        AV_SAMPLE_FMT_S32,
        1,
        0x4,
    );
}

#[test]
fn pcm_dvdenc_s32_51_oracle_byte_exact() {
    run_dvd(
        include_bytes!("pcm_dvdenc/s32_51.in.pcm"),
        include_bytes!("pcm_dvdenc/s32_51.pkts.bin"),
        AV_SAMPLE_FMT_S32,
        6,
        0x60F,
    );
}

#[test]
fn pcm_dvdenc_truncation_never_panics() {
    let inp = include_bytes!("pcm_dvdenc/s32_stereo.in.pcm");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD);
    par.format = AV_SAMPLE_FMT_S32;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    let mut e = PcmDvdEncoder::new();
    e.open(&par).unwrap();

    for len in (0..=inp.len()).step_by(53) {
        let f = audio_frame(&inp[..len], 168, AV_SAMPLE_FMT_S32, 2, 0x3);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    // nb_samples not a multiple of samples_per_block: leftover samples are
    // dropped exactly like upstream (no packet when a block is incomplete).
    for nb in [0i32, -1, 1, 3, 169] {
        let f = audio_frame(&inp[..inp.len().min(64)], nb, AV_SAMPLE_FMT_S32, 2, 0x3);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    // 8 channels (two groups per block) and the default multi-group path.
    for mask in [0x63Fu64, 0x60F, 0x107, 0x7] {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD);
        par.format = AV_SAMPLE_FMT_S32;
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout::from_mask(mask);
        let mut e = PcmDvdEncoder::new();
        if e.open(&par).is_err() {
            continue;
        }
        let f = audio_frame(&[0xAB; 97], 8, AV_SAMPLE_FMT_S32, par.ch_layout.nb_channels, mask);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    e.send_frame(None).unwrap();
    assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn pcm_dvdenc_invalid_params_rejected() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 44100; // only 48/96 kHz
    par.ch_layout = ChannelLayout::from_mask(0x3);
    assert!(PcmDvdEncoder::new().open(&par).is_err());

    par.sample_rate = 48000;
    par.format = AV_SAMPLE_FMT_U8;
    assert!(PcmDvdEncoder::new().open(&par).is_err());

    par.format = AV_SAMPLE_FMT_S16;
    par.ch_layout = ChannelLayout::from_mask(0x107); // 4.0: not advertised
    assert!(PcmDvdEncoder::new().open(&par).is_err());

    // Encoding before open fails cleanly.
    let mut e = PcmDvdEncoder::new();
    let f = audio_frame(&[0; 8], 2, AV_SAMPLE_FMT_S16, 2, 0x3);
    assert!(e.send_frame(Some(&f)).is_err());
}

// ---------------------------------------------------------------------------
// dfpwmenc
// ---------------------------------------------------------------------------

fn run_dfpwm(inp: &[u8], pkts_data: &[u8], channels: i32) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DFPWM);
    par.format = AV_SAMPLE_FMT_U8;
    par.sample_rate = 8000;
    par.ch_layout = ChannelLayout::from_mask(if channels == 1 { 0x4 } else { 0x3 });
    let mut e = DfpwmEncoder::new();
    e.open(&par).unwrap();
    assert_eq!(e.frame_size(), 4096);
    assert_eq!(e.pad_samples(), [1u8, 8, 4, 8, 2, 8, 4, 8][(channels & 7) as usize]);

    let fs = e.frame_size() as usize;
    let frame_bytes = fs * channels as usize;
    assert_eq!(inp.len() % frame_bytes, 0, "fixture is whole frames");

    let want = packets(pkts_data);
    let mut got = Vec::new();
    for chunk in inp.chunks(frame_bytes) {
        let f = audio_frame(chunk, fs as i32, AV_SAMPLE_FMT_U8, channels, 0);
        e.send_frame(Some(&f)).unwrap();
        while let Ok(p) = e.receive_packet() {
            got.push(p);
        }
    }
    assert_eq!(got.len(), want.len(), "packet count");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_bytes(g.data(), w, &format!("dfpwmenc packet {i}"));
    }
}

#[test]
fn dfpwmenc_mono_oracle_byte_exact() {
    run_dfpwm(
        include_bytes!("dfpwmenc/mono.in.pcm"),
        include_bytes!("dfpwmenc/mono.pkts.bin"),
        1,
    );
}

#[test]
fn dfpwmenc_stereo_oracle_byte_exact() {
    run_dfpwm(
        include_bytes!("dfpwmenc/stereo.in.pcm"),
        include_bytes!("dfpwmenc/stereo.pkts.bin"),
        2,
    );
}

#[test]
fn dfpwmenc_truncation_never_panics() {
    let inp = include_bytes!("dfpwmenc/mono.in.pcm");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DFPWM);
    par.format = AV_SAMPLE_FMT_U8;
    par.sample_rate = 8000;
    par.ch_layout = ChannelLayout::from_mask(0x4);
    let mut e = DfpwmEncoder::new();
    e.open(&par).unwrap();

    for len in (0..=inp.len()).step_by(41) {
        let f = audio_frame(&inp[..len], 4096, AV_SAMPLE_FMT_U8, 1, 0x4);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    // Sample counts that are not a multiple of eight truncate, never panic.
    for nb in [0i32, -1, 1, 7, 4097] {
        let f = audio_frame(&inp[..inp.len().min(32)], nb, AV_SAMPLE_FMT_U8, 1, 0x4);
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
    // Non-default frame size is accepted when it is a multiple of 8 samples.
    let mut par2 = par.clone();
    par2.frame_size = 512;
    let mut e2 = DfpwmEncoder::new();
    e2.open(&par2).unwrap();
    assert_eq!(e2.frame_size(), 512);
    // ... and falls back to 4096 otherwise.
    par2.frame_size = 513;
    let mut e3 = DfpwmEncoder::new();
    e3.open(&par2).unwrap();
    assert_eq!(e3.frame_size(), 4096);

    e.send_frame(None).unwrap();
    assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn dfpwmenc_invalid_params_rejected() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DFPWM);
    par.format = AV_SAMPLE_FMT_S16; // only u8 is advertised
    par.sample_rate = 8000;
    par.ch_layout = ChannelLayout::from_mask(0x4);
    assert!(DfpwmEncoder::new().open(&par).is_err());

    let mut e = DfpwmEncoder::new();
    let f = audio_frame(&[0; 8], 8, AV_SAMPLE_FMT_U8, 1, 0x4);
    assert!(e.send_frame(Some(&f)).is_err());
}

// ---------------------------------------------------------------------------
// Cross-checks against the already-oracle-validated decoders
// ---------------------------------------------------------------------------

/// Encoding with our Blu-ray PCM encoder and decoding with our Blu-ray PCM
/// decoder must reproduce the `s16` source exactly (PCM is lossless).
#[test]
fn pcm_blurayenc_roundtrip_with_pcm_bluray_decoder() {
    use rustmpeg_codecs_audio::pcm_bluray::PcmBlurayDecoder;

    let pcm = include_bytes!("pcm_blurayenc/s16_stereo.in.pcm");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    let mut e = PcmBlurayEncoder::new();
    e.open(&par).unwrap();
    let f = audio_frame(pcm, 240, AV_SAMPLE_FMT_S16, 2, 0x3);
    e.send_frame(Some(&f)).unwrap();
    let pkt = e.receive_packet().unwrap();

    let mut d = PcmBlurayDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(pkt.data()))).unwrap();
    let out = d.receive_frame().unwrap();
    assert_eq!(out.format, AV_SAMPLE_FMT_S16);
    assert_eq!(out.ch_layout.nb_channels, 2);
    assert_eq!(out.plane(0)[..], pcm[..240 * 4]);
}
