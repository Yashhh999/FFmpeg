//! Oracle tests for the small audio decoders in this crate (bonk, ra288,
//! siren), compared sample-exactly against the system FFmpeg 9.1.
//!
//! Fixture provenance is documented per test; every fixture is embedded, so
//! the tests need no ffmpeg at run time. References were produced with
//! `ffmpeg -cpuflags 0` so the portable C codelets/DSP are compared (the
//! ports implement the C paths, not the x86 assembly).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BONK;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSNSIREN;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RA_288;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SIREN;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::bonk::BonkDecoder;
use rustmpeg_codecs_audio::ra288::Ra288Decoder;
use rustmpeg_codecs_audio::siren::SirenDecoder;
use rustmpeg_util::AVPacket;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn i16s(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn max_error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "sample count");
    got.iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
}

/// RealAudio 2.0 (28.8K): packets from the FATE sample
/// `realaudio/ra4_288.ra`, reference decoded by ffmpeg 9.1 to f32le
/// (`ra_288` decodes to AV_SAMPLE_FMT_FLT).
#[test]
fn ra288_oracle_sample_exact() {
    let pkts = include_bytes!("ra288/ra4_pkts.bin");
    let want = f32s(include_bytes!("ra288/ra4_ref.f32"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RA_288);
    par.block_align = 38;
    let mut d = Ra288Decoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for p in pkts.chunks_exact(38) {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 160);
        got.extend(f32s(f.plane(0)));
    }

    assert_eq!(max_error(&got, &want), 0.0);
}

/// Bonk: synthetic stream (this is the only way to exercise the decoder -
/// there is no Bonk encoder, and the FATE suite carries no Bonk sample).
/// Extradata: stereo, 44.1 kHz, lossless, mid/side, 4 taps, 1x downsampling,
/// 8 samples/packet, 160 samples total. Packet payload is seeded
/// pseudo-random bytes; the reference is the system ffmpeg 9.1 s16le
/// (AV_SAMPLE_FMT_S16P) decode. Packet boundaries are the raw demuxer's
/// 1024-byte reads.
#[test]
fn bonk_oracle_sample_exact() {
    let extradata = include_bytes!("bonk/crafted_extradata.bin");
    let pkts = include_bytes!("bonk/crafted_pkts.bin");
    let want = i16s(include_bytes!("bonk/crafted_ref.s16"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_BONK);
    par.extradata = extradata.to_vec();
    par.ch_layout.nb_channels = 2;
    par.ch_layout.mask = 3;
    par.sample_rate = 44100;
    let mut d = BonkDecoder::new();
    d.open(&par).unwrap();

    let mut got: Vec<i16> = Vec::new();
    for p in pkts.chunks(1024) {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.format, rustmpeg_util::AV_SAMPLE_FMT_S16P);
            let planes: Vec<Vec<i16>> = (0..f.channels as usize)
                .map(|ch| i16s(&f.plane(ch)[..f.nb_samples as usize * 2]))
                .collect();
            for i in 0..f.nb_samples as usize {
                for plane in &planes {
                    got.push(plane[i]);
                }
            }
        }
    }
    let _ = d.send_packet(None);

    assert_eq!(got, want);
}

/// Garbage/truncated packets must never panic (the ra288 and siren modules
/// carry their own garbage unit tests).
#[test]
fn bonk_garbage_never_panics() {
    let extradata = include_bytes!("bonk/crafted_extradata.bin");
    let pkts = include_bytes!("bonk/crafted_pkts.bin");
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_BONK);
    par.extradata = extradata.to_vec();
    par.ch_layout.nb_channels = 2;
    par.ch_layout.mask = 3;
    par.sample_rate = 44100;
    let mut d = BonkDecoder::new();
    d.open(&par).unwrap();

    // Truncated prefixes and byte-flipped variants of real packets.
    for cut in [1usize, 2, 7, 31, 63, 64, 100, 255, 256, 257, 511, 1023] {
        let p = &pkts[..cut.min(pkts.len())];
        let _ = d.send_packet(Some(&AVPacket::new(p)));
        while d.receive_frame().is_ok() {}
    }
    for k in 0..pkts.len().min(4096) {
        if k % 97 == 0 {
            let mut v = pkts[..k].to_vec();
            v.push(!pkts.get(k).copied().unwrap_or(0));
            let _ = d.send_packet(Some(&AVPacket::new(&v)));
            while d.receive_frame().is_ok() {}
        }
    }
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}
}

/// MSN Siren: the FATE sample `msnsiren/msnsiren2.wav` (the only Siren
/// sample in the FATE suite), decoded by ffmpeg 9.1 to f32le. Packets are
/// the wav demuxer's 160-byte reads (four 40-byte Siren frames each).
#[test]
fn msnsiren_oracle_sample_exact() {
    let pkts = include_bytes!("siren/msnsiren_pkts.bin");
    let want = f32s(include_bytes!("siren/msnsiren_ref.f32"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_MSNSIREN);
    par.sample_rate = 16000;
    par.ch_layout.nb_channels = 1;
    let mut d = SirenDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for p in pkts.chunks(160) {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, 320);
            got.extend(f32s(f.plane(0)));
        }
    }

    assert_eq!(max_error(&got, &want), 0.0);
}

/// Plain Siren 7 path: the FATE MSN Siren bitstream decoded with the
/// `siren` decoder forced (`ffmpeg -cpuflags 0 -max_size 40 -c:a siren`),
/// i.e. with Siren 7 parameters (no sample-rate bits, no checksum,
/// esf_adjustment 7, scale factor 22). Frames the decoder rejects are
/// skipped, exactly like the CLI with `-max_error_rate 1`; the reference
/// is the CLI f32le output (130 of the 204 frames decode).
#[test]
fn siren_plain_oracle_sample_exact() {
    let pkts = include_bytes!("siren/msnsiren_pkts.bin");
    let want = f32s(include_bytes!("siren/siren_plain_ref.f32"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SIREN);
    par.sample_rate = 16000;
    par.ch_layout.nb_channels = 1;
    let mut d = SirenDecoder::new();
    d.open(&par).unwrap();

    let mut got = Vec::new();
    for p in pkts.chunks(40) {
        if d.send_packet(Some(&AVPacket::new(p))).is_ok() {
            while let Ok(f) = d.receive_frame() {
                assert_eq!(f.nb_samples, 320);
                got.extend(f32s(f.plane(0)));
            }
        }
    }

    assert_eq!(got.len(), want.len(), "decoded frame count");
    assert_eq!(max_error(&got, &want), 0.0);
}

/// Bonk lossy path: mono, 2x downsampling, 6 taps, 4 samples/packet,
/// 80 samples total, non-lossless (16-bit quantizer + output shift) and no
/// mid/side. Packets are 1024-byte raw-demuxer reads, so the second packet
/// spans a frame boundary (the decoder buffers leftover bits).
#[test]
fn bonk_lossy_mono_oracle_sample_exact() {
    let extradata = include_bytes!("bonk/lossy_mono_ds2_extradata.bin");
    let pkts = include_bytes!("bonk/lossy_mono_ds2_pkts.bin");
    let want = i16s(include_bytes!("bonk/lossy_mono_ds2_ref.s16"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_BONK);
    par.extradata = extradata.to_vec();
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 1;
    par.sample_rate = 44100;
    let mut d = BonkDecoder::new();
    d.open(&par).unwrap();

    let mut got: Vec<i16> = Vec::new();
    for p in pkts.chunks(1024) {
        // Upstream also rejects one frame mid-stream: the bitstream buffer is
        // reset on error (C's fail: label) and the remaining packet data still
        // decodes afterwards, so the full 10-frame reference is produced.
        let _ = d.send_packet(Some(&AVPacket::new(p)));
        while let Ok(f) = d.receive_frame() {
            got.extend(i16s(&f.plane(0)[..f.nb_samples as usize * 2]));
        }
    }

    assert_eq!(got, want);
}
