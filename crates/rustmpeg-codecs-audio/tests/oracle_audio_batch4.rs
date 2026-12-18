//! Oracle tests for the batch-4 audio decoders (assorted DPCM, SMPTE 302M,
//! LucasArts VIMA), compared sample-exactly against the system FFmpeg 9.1.
//!
//! Fixture provenance: packets were demuxed from the upstream FATE samples
//! (`wc4-xan/wc4_2.avi`, `interplay-mve/interplay-logo-2MB.mve`,
//! `sol/lsl7sample.sol`, `idroq/idlogo.roq`, `smush/ronin_part.znm`) with
//! `ffmpeg -c:a copy -f data` and stored as a length-prefixed stream
//! (`u32le len` + payload). References are the raw decoder output
//! (`-f s16le`); the S302M vectors were encoded with the system `s302m`
//! encoder into MPEG-TS and decoded to `s16le`/`s32le` references. Every
//! fixture is embedded, so the tests need no ffmpeg at run time.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_VIMA, AV_CODEC_ID_CBD2_DPCM, AV_CODEC_ID_DERF_DPCM,
    AV_CODEC_ID_GREMLIN_DPCM, AV_CODEC_ID_INTERPLAY_DPCM, AV_CODEC_ID_ROQ_DPCM,
    AV_CODEC_ID_S302M, AV_CODEC_ID_SDX2_DPCM, AV_CODEC_ID_SOL_DPCM, AV_CODEC_ID_WADY_DPCM,
    AV_CODEC_ID_XAN_DPCM,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::dpcm::DpcmDecoder;
use rustmpeg_codecs_audio::s302m::S302mDecoder;
use rustmpeg_codecs_audio::vima::VimaDecoder;
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVPacket};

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

/// Pull all queued frames, concatenating their (interleaved) plane 0.
fn drain(d: &mut impl Decoder) -> Vec<u8> {
    let mut out = Vec::new();
    while let Ok(f) = d.receive_frame() {
        out.extend_from_slice(f.plane(0));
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

fn dpcm_params(id: i32, channels: i32, tag: u32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, id);
    par.ch_layout = ChannelLayout::from_mask(if channels == 2 { 0x3 } else { 0x4 });
    par.sample_rate = 22050;
    par.codec_tag = tag;
    par
}

/// Decode every fixture packet and compare each frame's plane 0 with the
/// oracle reference, byte for byte.
fn run_dpcm(id: i32, tag: u32, pkts: &[&[u8]], want: &[u8]) {
    let mut d = DpcmDecoder::new(id);
    d.open(&dpcm_params(id, 2, tag)).unwrap();
    let mut off = 0;
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let got = drain(&mut d);
        assert!(off + got.len() <= want.len(), "codec {id}: overrun at packet {i}");
        assert_bytes(&got, &want[off..off + got.len()], &format!("codec {id} packet {i}"));
        off += got.len();
    }
    d.send_packet(None).unwrap();
    let tail = drain(&mut d);
    assert_bytes(&tail, &want[off..], &format!("codec {id} flush"));
    off += tail.len();
    assert_eq!(off, want.len(), "codec {id}: total bytes");
}

#[test]
fn dpcm_roq_oracle_sample_exact() {
    let pkts = packets(include_bytes!("dpcm/roq.pkts.bin"));
    run_dpcm(AV_CODEC_ID_ROQ_DPCM, 0, &pkts, include_bytes!("dpcm/roq.ref.s16"));
}

#[test]
fn dpcm_interplay_oracle_sample_exact() {
    let pkts = packets(include_bytes!("dpcm/interplay.pkts.bin"));
    run_dpcm(
        AV_CODEC_ID_INTERPLAY_DPCM,
        0,
        &pkts,
        include_bytes!("dpcm/interplay.ref.s16"),
    );
}

#[test]
fn dpcm_sol16_oracle_sample_exact() {
    // The Sierra SOL sample uses codec tag 3 (16-bit delta table).
    let pkts = packets(include_bytes!("dpcm/sol.pkts.bin"));
    run_dpcm(AV_CODEC_ID_SOL_DPCM, 3, &pkts, include_bytes!("dpcm/sol.ref.s16"));
}

#[test]
fn dpcm_xan_oracle_sample_exact() {
    let pkts = packets(include_bytes!("dpcm/xan.pkts.bin"));
    run_dpcm(AV_CODEC_ID_XAN_DPCM, 0, &pkts, include_bytes!("dpcm/xan.ref.s16"));
}

#[test]
fn vima_oracle_sample_exact() {
    let pkts = packets(include_bytes!("vima/vima.pkts.bin"));
    let want = include_bytes!("vima/vima.ref.s16");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ADPCM_VIMA);
    par.ch_layout = ChannelLayout::from_mask(0x3); // stereo
    par.sample_rate = 22050;

    let mut d = VimaDecoder::new();
    d.open(&par).unwrap();

    let mut off = 0;
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let got = drain(&mut d);
        assert!(off + got.len() <= want.len(), "vima: overrun at packet {i}");
        assert_bytes(&got, &want[off..off + got.len()], &format!("vima packet {i}"));
        off += got.len();
    }
    d.send_packet(None).unwrap();
    let tail = drain(&mut d);
    assert_bytes(&tail, &want[off..], "vima flush");
    off += tail.len();
    assert_eq!(off, want.len(), "vima: total bytes");
}

/// S302M vector: `(packets, reference, expected sample format, expected
/// channel count)`.
fn run_s302m(pkts: &[&[u8]], want: &[u8], fmt: i32, channels: i32) {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_S302M);
    let mut d = S302mDecoder::new();
    d.open(&par).unwrap();
    par.ch_layout = ChannelLayout::default();

    let mut off = 0;
    for (i, p) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let mut got = Vec::new();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.format, fmt, "s302m packet {i}: sample format");
            assert_eq!(f.sample_rate, 48000, "s302m packet {i}: sample rate");
            assert_eq!(f.ch_layout.nb_channels, channels, "s302m packet {i}: channels");
            got.extend_from_slice(f.plane(0));
        }
        assert!(off + got.len() <= want.len(), "s302m: overrun at packet {i}");
        assert_bytes(&got, &want[off..off + got.len()], &format!("s302m packet {i}"));
        off += got.len();
    }
    d.send_packet(None).unwrap();
    let tail = drain(&mut d);
    assert_bytes(&tail, &want[off..], "s302m flush");
    off += tail.len();
    assert_eq!(off, want.len(), "s302m: total bytes");
}

#[test]
fn s302m_16bit_oracle_sample_exact() {
    run_s302m(
        &packets(include_bytes!("s302m/16.pkts.bin")),
        include_bytes!("s302m/16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        2,
    );
}

#[test]
fn s302m_20bit_oracle_sample_exact() {
    run_s302m(
        &packets(include_bytes!("s302m/20.pkts.bin")),
        include_bytes!("s302m/20.ref.s32"),
        AV_SAMPLE_FMT_S32,
        2,
    );
}

#[test]
fn s302m_24bit_oracle_sample_exact() {
    run_s302m(
        &packets(include_bytes!("s302m/24.pkts.bin")),
        include_bytes!("s302m/24.ref.s32"),
        AV_SAMPLE_FMT_S32,
        2,
    );
}

#[test]
fn s302m_6ch_16bit_oracle_sample_exact() {
    run_s302m(
        &packets(include_bytes!("s302m/6ch16.pkts.bin")),
        include_bytes!("s302m/6ch16.ref.s16"),
        AV_SAMPLE_FMT_S16,
        6,
    );
}

/// Every DPCM codec must survive truncated / corrupted packets without
/// panicking (upstream returns an error or decodes garbage, never crashes).
#[test]
fn dpcm_truncation_never_panics() {
    let ids = [
        AV_CODEC_ID_ROQ_DPCM,
        AV_CODEC_ID_INTERPLAY_DPCM,
        AV_CODEC_ID_XAN_DPCM,
        AV_CODEC_ID_SOL_DPCM,
        AV_CODEC_ID_SDX2_DPCM,
        AV_CODEC_ID_GREMLIN_DPCM,
        AV_CODEC_ID_DERF_DPCM,
        AV_CODEC_ID_WADY_DPCM,
        AV_CODEC_ID_CBD2_DPCM,
    ];
    let full = include_bytes!("dpcm/xan.pkts.bin");

    for id in ids {
        let tag = if id == AV_CODEC_ID_SOL_DPCM { 3 } else { 0 };
        let mut d = DpcmDecoder::new(id);
        d.open(&dpcm_params(id, 2, tag)).unwrap();

        for len in 0..300.min(full.len()) {
            let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
            while d.receive_frame().is_ok() {}
        }
        // Corrupted payload of a full packet.
        let mut corrupt = full.to_vec();
        for b in corrupt.iter_mut().take(64) {
            *b ^= 0xA5;
        }
        let _ = d.send_packet(Some(&AVPacket::new(&corrupt)));
        while d.receive_frame().is_ok() {}
        d.send_packet(None).unwrap();
        let _ = d.receive_frame();
    }

    // Mono as well, including the SOL 4-bit tables selected by codec tag.
    for (id, tag) in [
        (AV_CODEC_ID_SOL_DPCM, 1u32),
        (AV_CODEC_ID_SOL_DPCM, 2),
        (AV_CODEC_ID_WADY_DPCM, 0),
        (AV_CODEC_ID_DERF_DPCM, 0),
        (AV_CODEC_ID_GREMLIN_DPCM, 0),
    ] {
        let mut d = DpcmDecoder::new(id);
        d.open(&dpcm_params(id, 1, tag)).unwrap();
        for len in 0..64.min(full.len()) {
            let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
            while d.receive_frame().is_ok() {}
        }
    }
}

/// VIMA: arbitrary truncations and header edge cases never panic.
#[test]
fn vima_truncation_never_panics() {
    let pkts = packets(include_bytes!("vima/vima.pkts.bin"));
    let full = pkts[0];

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ADPCM_VIMA);
    par.ch_layout = ChannelLayout::from_mask(0x3);
    par.sample_rate = 22050;
    let mut d = VimaDecoder::new();
    d.open(&par).unwrap();

    for len in 0..300.min(full.len()) {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
        while d.receive_frame().is_ok() {}
    }
    // Sample count larger than the packet allows.
    let mut bogus = full.to_vec();
    bogus[0..4].copy_from_slice(&0x7fff_ffffu32.to_be_bytes());
    let _ = d.send_packet(Some(&AVPacket::new(&bogus)));
    while d.receive_frame().is_ok() {}
}

/// S302M: short/invalid headers and truncated payloads never panic.
#[test]
fn s302m_truncation_never_panics() {
    let pkts = packets(include_bytes!("s302m/16.pkts.bin"));
    let full = pkts[0];

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_S302M);
    let mut d = S302mDecoder::new();
    d.open(&par).unwrap();
    par.ch_layout = ChannelLayout::default();

    for len in 0..200.min(full.len()) {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..len])));
        while d.receive_frame().is_ok() {}
    }
    // Header claims a different frame size.
    let mut bogus = full.to_vec();
    bogus[0] ^= 0xFF;
    let _ = d.send_packet(Some(&AVPacket::new(&bogus)));
    while d.receive_frame().is_ok() {}

    // Header-valid but too-small payload: upstream computes nb_samples == 0
    // and then divides by it; the port rejects the packet instead.
    let h: u32 = (3 << 16) | (3 << 14); // 3 payload bytes, 8 channels, 16-bit
    let mut tiny = h.to_be_bytes().to_vec();
    tiny.extend_from_slice(&[0u8; 3]);
    assert!(d.send_packet(Some(&AVPacket::new(&tiny))).is_err());
}
