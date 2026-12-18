//! Oracle tests for the batch audio decoders in this crate (TrueSpeech,
//! DSS SP, BMV audio), compared sample-exactly against the system FFmpeg 9.1.
//!
//! Fixture provenance: packets were demuxed from the upstream FATE samples
//! with `ffprobe -show_packets -show_data`; references were produced with
//! `ffmpeg -cpuflags 0` (scalar C paths, matching these scalar ports).
//! Every fixture is embedded, so the tests need no ffmpeg at run time.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_BMV_AUDIO, AV_CODEC_ID_DSS_SP, AV_CODEC_ID_TRUESPEECH,
    AV_CODEC_ID_WESTWOOD_SND1,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::bmvaudio::BmvAudioDecoder;
use rustmpeg_codecs_audio::dss_sp::DssSpDecoder;
use rustmpeg_codecs_audio::truespeech::TruespeechDecoder;
use rustmpeg_codecs_audio::ws_snd1::WsSnd1Decoder;
use rustmpeg_util::AVPacket;

/// Split the length-prefixed packet fixture (`u32le len` + payload).
fn packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
            as usize;
        pos += 4;
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    out
}

fn i16s(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// Decode every packet, concatenating the s16 output. Asserts that each
/// packet produced exactly one frame with the expected sample count.
fn decode_all<D: Decoder>(
    d: &mut D,
    pkts: &[&[u8]],
    expected_samples: impl Fn(&[u8]) -> i32,
) -> Vec<i16> {
    let mut got = Vec::new();
    for p in pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let mut frames = 0;
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, expected_samples(p), "frame sample count");
            got.extend(i16s(f.plane(0)));
            frames += 1;
        }
        assert_eq!(frames, 1, "one frame per packet");
    }
    got
}

fn assert_exact(got: &[i16], want: &[i16], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: sample count");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let lo = i.saturating_sub(4);
        let hi = (i + 5).min(got.len());
        panic!(
            "{label}: first diff at sample {i}: got {:?} want {:?}",
            &got[lo..hi],
            &want[lo..hi]
        );
    }
}

/// TrueSpeech: 120 packets (64 bytes = 2 blocks of 32) from the FATE sample
/// `truespeech/a6.wav`, 240 samples per block, reference decoded to s16le.
#[test]
fn truespeech_oracle_sample_exact() {
    let pkts = packets(include_bytes!("truespeech/a6_120_pkts.bin"));
    let want = i16s(include_bytes!("truespeech/a6_120_ref.s16"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TRUESPEECH);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 4;
    let mut d = TruespeechDecoder::new();
    d.open(&par).unwrap();

    let got = decode_all(&mut d, &pkts, |p| (p.len() / 32) as i32 * 240);
    assert_exact(&got, &want, "truespeech");
}

/// Truncated / empty TrueSpeech packets must error, never panic.
#[test]
fn truespeech_truncated_never_panics() {
    let pkts = packets(include_bytes!("truespeech/a6_120_pkts.bin"));
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TRUESPEECH);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 4;
    let mut d = TruespeechDecoder::new();
    d.open(&par).unwrap();
    for p in &pkts[..20] {
        for cut in 0..p.len() {
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
        }
    }
    // Garbage bytes of every length.
    for len in 0..64 {
        let junk: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(37)).collect();
        let _ = d.send_packet(Some(&AVPacket::new(&junk)));
        while d.receive_frame().is_ok() {}
    }
}

/// DSS SP: 120 frames (42 bytes each, 264 samples per frame) from the FATE
/// sample `dss/sp.dss`, reference decoded to s16le with `-cpuflags 0`.
#[test]
fn dss_sp_oracle_sample_exact() {
    let pkts = packets(include_bytes!("dss_sp/sp_120_pkts.bin"));
    let want = i16s(include_bytes!("dss_sp/sp_120_ref.s16"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DSS_SP);
    par.sample_rate = 11025;
    let mut d = DssSpDecoder::new();
    d.open(&par).unwrap();

    let got = decode_all(&mut d, &pkts, |_| 264);
    assert_exact(&got, &want, "dss_sp");
}

/// DSS SP edge-case FATE vectors: paused stream, swap-at-start, pause block
/// and a long run of empty frames.
#[test]
fn dss_sp_edge_cases_sample_exact() {
    let cases: [(&[u8], &[u8]); 4] = [
        (
            include_bytes!("dss_sp/sp_paused_pkts.bin"),
            include_bytes!("dss_sp/sp_paused_ref.s16"),
        ),
        (
            include_bytes!("dss_sp/olympus_swap_start_pkts.bin"),
            include_bytes!("dss_sp/olympus_swap_start_ref.s16"),
        ),
        (
            include_bytes!("dss_sp/olympus_pause_block_pkts.bin"),
            include_bytes!("dss_sp/olympus_pause_block_ref.s16"),
        ),
        (
            include_bytes!("dss_sp/olympus_empty56_pkts.bin"),
            include_bytes!("dss_sp/olympus_empty56_ref.s16"),
        ),
    ];
    for (n, (pkts_raw, ref_raw)) in cases.iter().enumerate() {
        let pkts = packets(pkts_raw);
        let want = i16s(ref_raw);
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DSS_SP);
        par.sample_rate = 11025;
        let mut d = DssSpDecoder::new();
        d.open(&par).unwrap();
        let got = decode_all(&mut d, &pkts, |_| 264);
        assert_exact(&got, &want, &format!("dss_sp case {n}"));
    }
}

/// BMV audio: 21 packets from the FATE sample `bmv/SURFING-partial.BMV`,
/// packed stereo s16.
#[test]
fn bmv_audio_oracle_sample_exact() {
    let pkts = packets(include_bytes!("bmv_audio/surfing_40_pkts.bin"));
    let want = i16s(include_bytes!("bmv_audio/surfing_40_ref.s16"));

    let mut par = AVCodecParameters::new(2, AV_CODEC_ID_BMV_AUDIO);
    par.sample_rate = 22050;
    let mut d = BmvAudioDecoder::new();
    d.open(&par).unwrap();

    let got = decode_all(&mut d, &pkts, |p| p[0] as i32 * 32);
    assert_exact(&got, &want, "bmv_audio");
}

/// Every truncation and a byte-flip sweep of real DSS SP / BMV packets must
/// not panic.
#[test]
fn dss_bmv_malformed_never_panics() {
    let dss_pkts = packets(include_bytes!("dss_sp/sp_120_pkts.bin"));
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DSS_SP);
    par.sample_rate = 11025;
    let mut d = DssSpDecoder::new();
    d.open(&par).unwrap();
    for p in &dss_pkts[..8] {
        for cut in 0..=p.len() {
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
        }
        for i in 0..p.len() {
            let mut q = p.to_vec();
            q[i] ^= 0xFF;
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }

    // Variable-rate DSS SP (extradata 0x01) is implemented but cannot be
    // oracle-tested: the 9.1 demuxer rejects codec-1 files. It must not panic.
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DSS_SP);
    par.sample_rate = 11025;
    par.extradata = vec![1];
    let mut d = DssSpDecoder::new();
    d.open(&par).unwrap();
    for p in &dss_pkts[..16] {
        let _ = d.send_packet(Some(&AVPacket::new(p)));
        while d.receive_frame().is_ok() {}
    }

    let bmv_pkts = packets(include_bytes!("bmv_audio/surfing_40_pkts.bin"));
    let mut par = AVCodecParameters::new(2, AV_CODEC_ID_BMV_AUDIO);
    par.sample_rate = 22050;
    let mut d = BmvAudioDecoder::new();
    d.open(&par).unwrap();
    for p in &bmv_pkts[..8] {
        for cut in 0..=p.len() {
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
        }
    }
}

/// Westwood SND1: 11 packets from the FATE sample `vqa/ws_snd.vqa`, packed
/// mono u8 output.
#[test]
fn ws_snd1_oracle_sample_exact() {
    let pkts = packets(include_bytes!("ws_snd1/vqa_pkts.bin"));
    let want = include_bytes!("ws_snd1/vqa_ref.u8");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_WESTWOOD_SND1);
    par.sample_rate = 22050;
    let mut d = WsSnd1Decoder::new();
    d.open(&par).unwrap();

    let mut got: Vec<u8> = Vec::new();
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            got.extend_from_slice(f.plane(0));
        }
    }
    assert_eq!(got.len(), want.len(), "ws_snd1: byte count");
    assert_eq!(got, want, "ws_snd1 output differs from ffmpeg 9.1");
}

/// Truncated / corrupted Westwood SND1 packets must never panic.
#[test]
fn ws_snd1_malformed_never_panics() {
    let pkts = packets(include_bytes!("ws_snd1/vqa_pkts.bin"));
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_WESTWOOD_SND1);
    par.sample_rate = 22050;
    let mut d = WsSnd1Decoder::new();
    d.open(&par).unwrap();
    for p in &pkts {
        for cut in 0..=p.len() {
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(7) {
            let mut q = p.to_vec();
            q[i] ^= 0xA5;
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
}
