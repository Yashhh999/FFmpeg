//! Oracle tests for the batch-6 audio codecs: PCM Blu-ray / PAMF, PCM DVD and
//! the SMPTE 302M encoder, compared exactly against system `FFmpeg` 9.1.
//!
//! Fixture provenance (all embedded, so the tests need no ffmpeg at run time):
//! - `pcm_bluray/*`: MPEG-TS/M2TS files written by `ffmpeg -c:a pcm_bluray`
//!   from a two-tone `aevalsrc` signal, demuxed to a length-prefixed packet
//!   stream (`u32le len` + payload) with `-c:a copy -f data`; references are
//!   the same stream decoded by ffmpeg to `s16le`/`s32le`.
//! - `pcm_dvd/*`: the same source signal encoded with `ffmpeg -c:a pcm_dvd`
//!   into a VOB, plus a 0.25 s prefix of the FATE sample
//!   `pcm-dvd/coolitnow-partial.vob`; packets and `s16le`/`s32le` references
//!   extracted the same way.
//! - `s302menc/*`: raw PCM inputs and the packet stream produced by
//!   `ffmpeg -c:a s302m -strict -2`; the encoder tests reproduce each oracle
//!   packet byte for byte.
//!
//! The PCM decoders are lossless containers, so "sample-exact" here is
//! byte-exact (max error 0) on every frame.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_PCM_BLURAY, AV_CODEC_ID_PCM_DVD, AV_CODEC_ID_S302M, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::pcm_bluray::PcmBlurayDecoder;
use rustmpeg_codecs_audio::pcm_dvd::PcmDvdDecoder;
use rustmpeg_codecs_audio::s302m::S302mDecoder;
use rustmpeg_codecs_audio::s302menc::S302mEncoder;
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVBuffer, AVERROR_EOF, AVFrame, AVPacket,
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

/// Drain every queued frame of a decoder.
fn drain(d: &mut impl Decoder) -> Vec<AVFrame> {
    let mut out = Vec::new();
    while let Ok(f) = d.receive_frame() {
        out.push(f);
    }
    out
}

// ---------------------------------------------------------------------------
// pcm_bluray
// ---------------------------------------------------------------------------

fn run_bluray(pkts: &[&[u8]], want: &[u8], fmt: i32, channels: i32) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 48000;
    let mut d = PcmBlurayDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        for f in drain(&mut d) {
            assert_eq!(f.format, fmt, "pcm_bluray packet {i}: sample format");
            assert_eq!(f.sample_rate, 48000, "pcm_bluray packet {i}: sample rate");
            assert_eq!(
                f.ch_layout.nb_channels, channels,
                "pcm_bluray packet {i}: channels"
            );
            got.extend_from_slice(f.plane(0));
        }
    }
    assert_bytes(&got, want, "pcm_bluray");
}

#[test]
fn pcm_bluray_stereo16_oracle_sample_exact() {
    run_bluray(
        &packets(include_bytes!("pcm_bluray/stereo16.pkts.bin")),
        include_bytes!("pcm_bluray/stereo16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        2,
    );
}

#[test]
fn pcm_bluray_mono16_oracle_sample_exact() {
    run_bluray(
        &packets(include_bytes!("pcm_bluray/mono16.pkts.bin")),
        include_bytes!("pcm_bluray/mono16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        1,
    );
}

#[test]
fn pcm_bluray_51_oracle_sample_exact() {
    run_bluray(
        &packets(include_bytes!("pcm_bluray/51_16.pkts.bin")),
        include_bytes!("pcm_bluray/51_16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        6,
    );
}

#[test]
fn pcm_bluray_50_oracle_sample_exact() {
    run_bluray(
        &packets(include_bytes!("pcm_bluray/50_16.pkts.bin")),
        include_bytes!("pcm_bluray/50_16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        5,
    );
}

#[test]
fn pcm_bluray_22_oracle_sample_exact() {
    run_bluray(
        &packets(include_bytes!("pcm_bluray/22_16.pkts.bin")),
        include_bytes!("pcm_bluray/22_16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        4,
    );
}

#[test]
fn pcm_bluray_71_24_oracle_sample_exact() {
    run_bluray(
        &packets(include_bytes!("pcm_bluray/71_24.pkts.bin")),
        include_bytes!("pcm_bluray/71_24.ref.s32"),
        AV_SAMPLE_FMT_S32,
        8,
    );
}

#[test]
fn pcm_bluray_truncation_never_panics() {    let pkts = packets(include_bytes!("pcm_bluray/stereo16.pkts.bin"));
    let full = pkts[0];
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 48000;
    let mut d = PcmBlurayDecoder::new();
    d.open(&par).unwrap();

    for len in 0..full.len() {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
        while d.receive_frame().is_ok() {}
    }
    // Invalid sample depth / rate / channel configuration headers.
    for b in [0u8, 3, 0x80, 0xFF] {
        let mut bogus = full.to_vec();
        bogus[2] = b;
        bogus[3] = b;
        let _ = d.send_packet(Some(&AVPacket::new(&bogus)));
        while d.receive_frame().is_ok() {}
    }
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
}

/// PAMF shares `decode_frame()` with Blu-ray but takes depth/layout from the
/// parameters. Stereo has as many source as coded channels, so the decoded
/// output is the raw big-endian words re-emitted natively.
#[test]
fn pcm_pamf_stereo16_oracle_sample_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_PAMF;
    use rustmpeg_codecs_audio::pcm_bluray::PcmPamfDecoder;

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_PAMF);
    par.bits_per_coded_sample = 16;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 48000;
    let mut d = PcmPamfDecoder::new();
    d.open(&par).unwrap();

    let mut src = Vec::new();
    let mut want = Vec::new();
    for i in 0..1000i32 {
        let v = (i.wrapping_mul(2311) as i16).wrapping_add(77);
        src.extend_from_slice(&v.to_be_bytes());
        want.extend_from_slice(&v.to_le_bytes());
    }
    d.send_packet(Some(&AVPacket::new(&src))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.format, AV_SAMPLE_FMT_S16);
    assert_eq!(f.ch_layout.nb_channels, 2);
    assert_eq!(f.nb_samples, 500);
    assert_bytes(f.plane(0), &want, "pcm_pamf");

    // Unsupported depth and layout are rejected at open time.
    par.bits_per_coded_sample = 8;
    assert!(PcmPamfDecoder::new().open(&par).is_err());
    par.bits_per_coded_sample = 16;
    par.ch_layout = ChannelLayout::from_mask(0x33);
    assert!(PcmPamfDecoder::new().open(&par).is_err());
}

// ---------------------------------------------------------------------------
// pcm_dvd
// ---------------------------------------------------------------------------

fn run_dvd(pkts: &[&[u8]], want: &[u8], fmt: i32, channels: i32) {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD);
    let mut d = PcmDvdDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        for f in drain(&mut d) {
            assert_eq!(f.format, fmt, "pcm_dvd packet {i}: sample format");
            assert_eq!(f.sample_rate, 48000, "pcm_dvd packet {i}: sample rate");
            assert_eq!(
                f.ch_layout.nb_channels, channels,
                "pcm_dvd packet {i}: channels"
            );
            got.extend_from_slice(f.plane(0));
        }
    }
    assert_bytes(&got, want, "pcm_dvd");
}

#[test]
fn pcm_dvd_stereo16_oracle_sample_exact() {
    run_dvd(
        &packets(include_bytes!("pcm_dvd/stereo16.pkts.bin")),
        include_bytes!("pcm_dvd/stereo16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        2,
    );
}

#[test]
fn pcm_dvd_mono24_oracle_sample_exact() {
    run_dvd(
        &packets(include_bytes!("pcm_dvd/mono24.pkts.bin")),
        include_bytes!("pcm_dvd/mono24.ref.s32"),
        AV_SAMPLE_FMT_S32,
        1,
    );
}

#[test]
fn pcm_dvd_51_24_oracle_sample_exact() {
    run_dvd(
        &packets(include_bytes!("pcm_dvd/51_24.pkts.bin")),
        include_bytes!("pcm_dvd/51_24.ref.s32"),
        AV_SAMPLE_FMT_S32,
        6,
    );
}

#[test]
fn pcm_dvd_8ch24_oracle_sample_exact() {
    run_dvd(
        &packets(include_bytes!("pcm_dvd/8ch24.pkts.bin")),
        include_bytes!("pcm_dvd/8ch24.ref.s32"),
        AV_SAMPLE_FMT_S32,
        8,
    );
}

/// Real-world FATE sample prefix (24-bit stereo, packets that end mid-block
/// so the leftover-sample carry is exercised).
#[test]
fn pcm_dvd_fate_prefix_oracle_sample_exact() {
    run_dvd(
        &packets(include_bytes!("pcm_dvd/fate20.pkts.bin")),
        include_bytes!("pcm_dvd/fate20.ref.s32"),
        AV_SAMPLE_FMT_S32,
        2,
    );
}

#[test]
fn pcm_dvd_truncation_never_panics() {
    let pkts = packets(include_bytes!("pcm_dvd/51_24.pkts.bin"));
    let full = pkts[0];
    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD);
    let mut d = PcmDvdDecoder::new();
    d.open(&par).unwrap();

    for len in 0..full.len() {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
        while d.receive_frame().is_ok() {}
    }
    // Reserved 28-bit depth must be rejected; arbitrary headers must not panic.
    let mut bogus = full.to_vec();
    bogus[1] |= 0xC0;
    let _ = d.send_packet(Some(&AVPacket::new(&bogus)));
    while d.receive_frame().is_ok() {}
    for b in [0u8, 0x40, 0x80, 0xFF] {
        bogus[1] = b;
        bogus[2] = b;
        let _ = d.send_packet(Some(&AVPacket::new(&bogus)));
        while d.receive_frame().is_ok() {}
    }
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
}

// ---------------------------------------------------------------------------
// s302menc
// ---------------------------------------------------------------------------

fn layout_for(channels: i32) -> ChannelLayout {
    match channels {
        2 => ChannelLayout::from_mask(0x3),
        6 => ChannelLayout::from_mask(0x3F),
        _ => ChannelLayout::default(),
    }
}

/// Encode `pcm` frame by frame, splitting it exactly like the oracle packets,
/// and compare every packet byte for byte with `FFmpeg`'s encoder output.
fn run_s302menc(pcm: &[u8], pkts_data: &[u8], channels: i32, bits: i32, sample_fmt: i32) {
    let pkts = packets(pkts_data);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_S302M);
    par.ch_layout = layout_for(channels);
    par.sample_rate = 48000;
    par.format = sample_fmt;
    par.bits_per_raw_sample = bits;
    let mut e = S302mEncoder::new();
    e.open(&par).unwrap();

    let bytes_per_sample = if sample_fmt == AV_SAMPLE_FMT_S16 { 2 } else { 4 };
    let mut off = 0usize;
    for (i, p) in pkts.iter().enumerate() {
        let samples = (p.len() - 4) * 8 / (channels as usize * (bits as usize + 4));
        let n = samples * channels as usize * bytes_per_sample;
        let data = &pcm[off..off + n];
        off += n;

        let mut f = AVFrame::new();
        f.nb_samples = samples as i32;
        f.format = sample_fmt;
        f.ch_layout = rustmpeg_util::AVChannelLayout {
            order: 1,
            nb_channels: channels,
            mask: layout_for(channels).mask,
            map: Vec::new(),
        };
        f.buf[0] = Some(AVBuffer::from_bytes(data));
        f.linesize[0] = n as i32;

        e.send_frame(Some(&f)).unwrap();
        let out = e.receive_packet().unwrap();
        assert_bytes(out.data(), p, &format!("s302menc packet {i}"));
    }
    assert_eq!(off, pcm.len(), "s302menc: input fully consumed");
    e.send_frame(None).unwrap();
    assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn s302menc_stereo16_oracle_byte_exact() {
    run_s302menc(
        include_bytes!("s302menc/stereo16.in.pcm"),
        include_bytes!("s302menc/stereo16.pkts.bin"),
        2,
        16,
        AV_SAMPLE_FMT_S16,
    );
}

#[test]
fn s302menc_stereo24_oracle_byte_exact() {
    run_s302menc(
        include_bytes!("s302menc/stereo24.in.pcm"),
        include_bytes!("s302menc/stereo24.pkts.bin"),
        2,
        24,
        AV_SAMPLE_FMT_S32,
    );
}

#[test]
fn s302menc_51_oracle_byte_exact() {
    run_s302menc(
        include_bytes!("s302menc/51_16.in.pcm"),
        include_bytes!("s302menc/51_16.pkts.bin"),
        6,
        16,
        AV_SAMPLE_FMT_S16,
    );
}

/// 20-bit depth has no oracle encoder option in the CLI, so re-encode the
/// oracle-decoded `s32` samples of the 20-bit S302M FATE vector: the encoder
/// must reproduce the original packet stream byte for byte.
#[test]
fn s302menc_20bit_reencode_fate_vector_byte_exact() {
    run_s302menc(
        include_bytes!("s302menc/kat20.ref.s32"),
        include_bytes!("s302menc/kat20.pkts.bin"),
        2,
        20,
        AV_SAMPLE_FMT_S32,
    );
}

/// Our encoder output decoded by the already-oracle-validated S302M decoder
/// must reproduce the source PCM exactly (S302M is lossless for 16-bit).
#[test]
fn s302menc_roundtrip_sample_exact() {
    let pcm = include_bytes!("s302menc/stereo16.in.pcm");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_S302M);
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 48000;
    par.format = AV_SAMPLE_FMT_S16;
    let mut e = S302mEncoder::new();
    e.open(&par).unwrap();

    let mut f = AVFrame::new();
    f.nb_samples = (pcm.len() / 4) as i32;
    f.format = AV_SAMPLE_FMT_S16;
    f.buf[0] = Some(AVBuffer::from_bytes(pcm));
    f.linesize[0] = pcm.len() as i32;
    e.send_frame(Some(&f)).unwrap();
    let pkt = e.receive_packet().unwrap();

    let mut d = S302mDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(pkt.data()))).unwrap();
    let out = d.receive_frame().unwrap();
    assert_eq!(out.format, AV_SAMPLE_FMT_S16);
    assert_eq!(out.ch_layout.nb_channels, 2);
    assert_bytes(out.plane(0), pcm, "s302menc roundtrip");
}

#[test]
fn s302menc_invalid_params_and_truncation_never_panics() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_S302M);
    par.ch_layout = ChannelLayout::from_mask(0x7); // 3 channels: odd
    par.sample_rate = 48000;
    par.format = AV_SAMPLE_FMT_S16;
    assert!(S302mEncoder::new().open(&par).is_err());

    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.format = rustmpeg_util::AV_SAMPLE_FMT_FLT; // not advertised by the codec
    assert!(S302mEncoder::new().open(&par).is_err());

    par.format = AV_SAMPLE_FMT_S16;
    let mut e = S302mEncoder::new();
    e.open(&par).unwrap();
    // Truncated (and empty) input frames must not panic.
    for len in [0usize, 1, 2, 3, 5, 17] {
        let mut f = AVFrame::new();
        f.nb_samples = 4;
        f.format = AV_SAMPLE_FMT_S16;
        f.buf[0] = Some(AVBuffer::from_bytes(&[0xAB; 17][..len]));
        f.linesize[0] = len as i32;
        let _ = e.send_frame(Some(&f));
        while e.receive_packet().is_ok() {}
    }
}
