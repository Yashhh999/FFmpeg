//! Oracle tests for the batch-5 audio decoders, compared sample-exactly
//! against the system FFmpeg 9.1.
//!
//! Fixture provenance:
//! - FastAudio packets were demuxed from the FATE/samples.ffmpeg.org MobiClip
//!   sample `B7.moflex` (`ffmpeg -map 0:a:0 -c:a copy -f data`) and stored as
//!   a length-prefixed stream (`u32le len` + payload); the reference is the
//!   first 20 packets of `ffmpeg -map 0:a:0 -c:a pcm_f32le -f f32le` output.
//! - RKA packets are the first two frames of the FATE sample
//!   `lossless-audio/luckynight-partial.rka`, length-prefixed the same way;
//!   `extradata.bin` is the file's 16-byte codec header and the reference is
//!   `ffmpeg -f s16le` output (interleaved `s16`, 32768 samples per frame).
//! - QDMC packets are the first eight frames of the FATE sample
//!   `qdmc/rumcoke.mov`; `extradata.bin` is the 64-byte QuickTime `frma`
//!   atom and the reference is `ffmpeg -cpuflags 0 -f s16le` output.
//!
//! QDMC note: the reference is FFmpeg's scalar C decode (`-cpuflags 0`).
//! The default SIMD build uses hand-written AVX2/FMA3 FFT codelets whose
//! float rounding differs from the C split-radix FFT by up to 1 LSB in 5 of
//! 131072 samples over these eight packets; the scalar path is reproduced
//! bit-exactly here (verified against the real `tx_template.c` compiled
//! locally), so exactness is asserted against that documented reference.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FASTAUDIO, AV_CODEC_ID_QDMC, AV_CODEC_ID_RKA};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::fastaudio::FastAudioDecoder;
use rustmpeg_codecs_audio::qdmc::QdmcDecoder;
use rustmpeg_codecs_audio::rka::RkaDecoder;
use rustmpeg_util::AVPacket;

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

/// Interleave planar `f32` planes (as raw little-endian bytes) into the packed
/// layout produced by FFmpeg's `pcm_f32le` conversion.
fn interleave(planes: &[Vec<u8>], channels: usize, samples: usize, bps: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples * channels * bps);
    for i in 0..samples {
        for p in planes.iter().take(channels) {
            let off = i * bps;
            out.extend_from_slice(&p[off..off + bps]);
        }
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

/// FastAudio: 20 packets from `B7.moflex`, stereo 44.1 kHz fltp.
#[test]
fn fastaudio_oracle_sample_exact() {
    let pkts = packets(include_bytes!("fastaudio/b7_20.pkts.bin"));
    let want = include_bytes!("fastaudio/b7_20.ref.f32");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FASTAUDIO);
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 44100;

    let mut d = FastAudioDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(
                f.format,
                rustmpeg_util::AV_SAMPLE_FMT_FLTP,
                "packet {i}: format"
            );
            assert_eq!(f.sample_rate, 44100, "packet {i}: sample rate");
            assert_eq!(f.ch_layout.nb_channels, 2, "packet {i}: channels");
            let planes: Vec<Vec<u8>> = (0..2).map(|ch| f.plane(ch).to_vec()).collect();
            got.extend_from_slice(&interleave(&planes, 2, f.nb_samples as usize, 4));
        }
    }

    assert_bytes(&got, want, "fastaudio");
}

/// FastAudio: truncated and corrupted packets never panic.
#[test]
fn fastaudio_truncation_never_panics() {
    let pkts = packets(include_bytes!("fastaudio/b7_20.pkts.bin"));
    let full = pkts[0];

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FASTAUDIO);
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 44100;
    let mut d = FastAudioDecoder::new();
    d.open(&par).unwrap();

    for len in 0..full.len() {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
        while d.receive_frame().is_ok() {}
    }
    let mut corrupt = full.to_vec();
    for b in corrupt.iter_mut().take(64) {
        *b ^= 0xA5;
    }
    let _ = d.send_packet(Some(&AVPacket::new(&corrupt)));
    while d.receive_frame().is_ok() {}
    d.send_packet(None).unwrap();
    let _ = d.receive_frame();

    // Mono and unusual channel counts also stay panic-free.
    for channels in [1i32, 2, 6] {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FASTAUDIO);
        par.ch_layout = ChannelLayout::from_mask((1u64 << channels) - 1);
        par.sample_rate = 32000;
        let mut d = FastAudioDecoder::new();
        d.open(&par).unwrap();
        for len in 0..100.min(full.len()) {
            let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
            while d.receive_frame().is_ok() {}
        }
    }
}

/// RKA: two frames from the FATE `luckynight-partial.rka` sample.
#[test]
fn rka_oracle_sample_exact() {
    let extradata = include_bytes!("rka/extradata.bin");
    let pkts = packets(include_bytes!("rka/prefix2.pkts.bin"));
    let want = include_bytes!("rka/prefix2.ref.s16");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RKA);
    par.extradata = extradata.to_vec();
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 44100;
    par.bits_per_raw_sample = 16;

    let mut d = RkaDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(
                f.format,
                rustmpeg_util::AV_SAMPLE_FMT_S16P,
                "packet {i}: format"
            );
            assert_eq!(f.sample_rate, 44100, "packet {i}: sample rate");
            assert_eq!(f.ch_layout.nb_channels, 2, "packet {i}: channels");
            let planes: Vec<Vec<u8>> = (0..2).map(|ch| f.plane(ch).to_vec()).collect();
            got.extend_from_slice(&interleave(&planes, 2, f.nb_samples as usize, 2));
        }
    }

    assert_bytes(&got, want, "rka");
}

/// RKA: truncated and corrupted packets never panic.
#[test]
fn rka_truncation_never_panics() {
    let extradata = include_bytes!("rka/extradata.bin");
    let pkts = packets(include_bytes!("rka/prefix2.pkts.bin"));
    let full = pkts[0];

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RKA);
    par.extradata = extradata.to_vec();
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 44100;

    let mut d = RkaDecoder::new();
    d.open(&par).unwrap();

    for len in 0..600.min(full.len()) {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
        while d.receive_frame().is_ok() {}
    }
    let mut corrupt = full.to_vec();
    for b in corrupt.iter_mut().take(128) {
        *b ^= 0xA5;
    }
    let _ = d.send_packet(Some(&AVPacket::new(&corrupt)));
    while d.receive_frame().is_ok() {}
    d.send_packet(None).unwrap();
    let _ = d.receive_frame();
}

/// QDMC: eight packets from the FATE `rumcoke.mov` sample, packed s16.
#[test]
fn qdmc_oracle_sample_exact() {
    let extradata = include_bytes!("qdmc/extradata.bin");
    let pkts = packets(include_bytes!("qdmc/prefix8.pkts.bin"));
    let want = include_bytes!("qdmc/prefix8.ref.s16");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_QDMC);
    par.extradata = extradata.to_vec();
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 44100;

    let mut d = QdmcDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(
                f.format,
                rustmpeg_util::AV_SAMPLE_FMT_S16,
                "packet {i}: format"
            );
            assert_eq!(f.sample_rate, 44100, "packet {i}: sample rate");
            assert_eq!(f.ch_layout.nb_channels, 2, "packet {i}: channels");
            got.extend_from_slice(f.plane(0));
        }
    }

    assert_bytes(&got, want, "qdmc");
}

/// QDMC: truncated and corrupted packets never panic.
#[test]
fn qdmc_truncation_never_panics() {
    let extradata = include_bytes!("qdmc/extradata.bin");
    let pkts = packets(include_bytes!("qdmc/prefix8.pkts.bin"));
    let full = pkts[0];

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_QDMC);
    par.extradata = extradata.to_vec();
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 44100;

    let mut d = QdmcDecoder::new();
    d.open(&par).unwrap();

    for len in 0..600.min(full.len()) {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
        while d.receive_frame().is_ok() {}
    }
    let mut corrupt = full.to_vec();
    for b in corrupt.iter_mut().take(128) {
        *b ^= 0xA5;
    }
    let _ = d.send_packet(Some(&AVPacket::new(&corrupt)));
    while d.receive_frame().is_ok() {}
    d.send_packet(None).unwrap();
    let _ = d.receive_frame();
}
