//! Batch 16 oracle tests: FTR Voice decoder (`ftr.c`), G.729 parser
//! (`g729_parser.c`) and Micronas SC-4 parser (`misc4_parser.c`).
//!
//! Every fixture under `tests/<codec>/` was produced with the system
//! `FFmpeg` 9.1 binaries and is embedded, so the tests never invoke ffmpeg.
//!
//! * FTR: ADTS AAC streams encoded by ffmpeg 9.1 (`aac` encoder), FTR
//!   packets assembled exactly like the `RealMedia` muxer (one ADTS subframe
//!   per channel group), and references decoded by ffmpeg 9.1
//!   (`-cpuflags 0`, planar f32). The "inverted" fixture additionally sets
//!   the ADTS `original/copy` bit and applies FTR's payload obfuscation to
//!   two subframes - the decoder must undo it and reproduce the same
//!   reference bit-exactly.
//! * G.729: the existing embedded G.729 packet/reference pair (oracle
//!   `FFmpeg` 9.1 decode of a raw g729 stream). The parser must split the
//!   concatenated stream back into the original packets for every
//!   chunking, and decoding the parsed packets must match the reference
//!   sample-exactly (max error 0).
//! * Misc4: the existing embedded Micronas SC-4 packet/extradata/reference
//!   trio. Parsing the concatenated packets must reconstruct the packet
//!   list byte-identically; decoding the parsed packets repeats the
//!   sample-exact comparison against the `FFmpeg` 9.1 reference (the final
//!   frame is truncated upstream, so only its written prefix is compared -
//!   same documented caveat as `oracle_audio_batch2.rs`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FTR, AV_CODEC_ID_G729, AV_CODEC_ID_MISC4};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Parser, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::ftr::FtrDecoder;
use rustmpeg_codecs_audio::g729::G729Decoder;
use rustmpeg_codecs_audio::g729_parser::G729Parser;
use rustmpeg_codecs_audio::misc4::Misc4Decoder;
use rustmpeg_codecs_audio::misc4_parser::Misc4Parser;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

/// Split the length-prefixed packet fixture (`u32le len` + payload).
fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        out.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    out
}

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

fn assert_f32_exact(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: sample count");
    let mut max_err = 0f32;
    let mut max_i = 0usize;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite at {i}");
        let e = (a - b).abs();
        if e > max_err {
            max_err = e;
            max_i = i;
        }
    }
    assert_eq!(
        max_err, 0.0,
        "{label}: max error {max_err} at {max_i}: got {} want {}",
        got[max_i], want[max_i]
    );
}

/// Drive a parser over `data` with `chunk`-sized inputs (`0` = whole buffer)
/// and collect the emitted packets.
fn drive<P: Parser>(parser: &mut P, data: &[u8], chunk: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let n = match chunk {
            0 => data.len() - pos,
            c => c.min(data.len() - pos),
        };
        let (consumed, pkt) = parser.parse(&data[pos..pos + n]).unwrap();
        let emitted = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        pos += consumed;
        if consumed == 0 && !emitted {
            break;
        }
    }
    loop {
        let (consumed, pkt) = parser.parse(&[]).unwrap();
        let got = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        if consumed == 0 && !got {
            break;
        }
    }
    out
}

/* ---------------------------------- FTR ---------------------------------- */

fn ftr_decoder(channels: i32) -> FtrDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FTR);
    par.ch_layout.nb_channels = channels;
    let mut d = FtrDecoder::new();
    d.open(&par).unwrap();
    d
}

fn decode_ftr(pkts: &[Vec<u8>], channels: usize) -> Vec<Vec<f32>> {
    let mut d = ftr_decoder(i32::try_from(channels).unwrap());
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); channels];
    for p in pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 1024);
        assert_eq!(usize::try_from(f.channels).unwrap(), channels);
        for (ch, plane) in planes.iter_mut().enumerate() {
            plane.extend(f32s(f.plane(ch)));
        }
    }
    let _ = d.send_packet(None);
    planes
}

#[test]
fn ftr_mono_sample_exact() {
    let pkts = packets(&load("ftr", "mono_pkts.bin"));
    let want = f32s(&load("ftr", "mono_ref0.f32"));
    let got = decode_ftr(&pkts, 1);
    assert_f32_exact(&got[0], &want, "ftr mono");
}

#[test]
fn ftr_stereo_two_contexts_sample_exact() {
    let pkts = packets(&load("ftr", "stereo_pkts.bin"));
    let want0 = f32s(&load("ftr", "stereo_ref0.f32"));
    let want1 = f32s(&load("ftr", "stereo_ref1.f32"));
    let got = decode_ftr(&pkts, 2);
    assert_f32_exact(&got[0], &want0, "ftr stereo ch0");
    assert_f32_exact(&got[1], &want1, "ftr stereo ch1");
}

#[test]
fn ftr_obfuscated_subframes_sample_exact() {
    let pkts = packets(&load("ftr", "inverted_pkts.bin"));
    let want0 = f32s(&load("ftr", "stereo_ref0.f32"));
    let want1 = f32s(&load("ftr", "stereo_ref1.f32"));
    let got = decode_ftr(&pkts, 2);
    assert_f32_exact(&got[0], &want0, "ftr inverted ch0");
    assert_f32_exact(&got[1], &want1, "ftr inverted ch1");
}

#[test]
fn ftr_stereo_subframe_sample_exact() {
    let pkts = packets(&load("ftr", "stsub_pkts.bin"));
    let want0 = f32s(&load("ftr", "stsub_ref0.f32"));
    let want1 = f32s(&load("ftr", "stsub_ref1.f32"));
    let got = decode_ftr(&pkts, 2);
    assert_f32_exact(&got[0], &want0, "ftr stsub ch0");
    assert_f32_exact(&got[1], &want1, "ftr stsub ch1");
}

#[test]
fn ftr_truncation_never_panics() {
    let pkts = packets(&load("ftr", "stereo_pkts.bin"));
    for p in &pkts {
        for cut in [0usize, 1, 5, 6, 7, 8, 11, 12, 13, p.len() / 2, p.len() - 1] {
            let cut = cut.min(p.len());
            let mut d = ftr_decoder(2);
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
            let _ = d.send_packet(None);
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(41) {
            let mut q = p.clone();
            q[i] ^= 0x5A;
            let mut d = ftr_decoder(2);
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
}

#[test]
fn ftr_receive_before_send_is_eagain() {
    let mut d = ftr_decoder(1);
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
}

/* -------------------------------- G.729 --------------------------------- */

fn g729_fixture() -> (Vec<Vec<u8>>, Vec<i16>) {
    let pkts: Vec<Vec<u8>> = include_str!("g729_parser/g729_pkts.hex")
        .lines()
        .map(|l| hex_bytes(l.trim()))
        .collect();
    let want = i16s(&hex_bytes(include_str!("g729_parser/g729_ref.hex").trim()));
    (pkts, want)
}

#[test]
fn g729_parser_splits_exactly_for_every_chunking() {
    let (pkts, _) = g729_fixture();
    let stream: Vec<u8> = pkts.concat();
    for chunk in [0usize, 1, 3, 7, 10, 13, 100] {
        let mut p = G729Parser::new().with_stream_info(8000, 1, 80);
        let got = drive(&mut p, &stream, chunk);
        assert_eq!(got, pkts, "g729 packet split differs (chunk {chunk})");
        assert_eq!(p.duration(), 80);
    }
}

#[test]
fn g729_parser_decode_sample_exact() {
    let (pkts, want) = g729_fixture();
    let stream: Vec<u8> = pkts.concat();
    let mut p = G729Parser::new().with_stream_info(8000, 1, 80);
    let parsed = drive(&mut p, &stream, 7);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_G729);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    let mut d = G729Decoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<i16> = Vec::new();
    for pkt in &parsed {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 80);
        got.extend(f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
    }
    assert_eq!(got.len(), want.len(), "g729 sample count");
    let mut max_err = 0i32;
    let mut max_i = 0usize;
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        let e = (i32::from(*a) - i32::from(*b)).abs();
        if e > max_err {
            max_err = e;
            max_i = i;
        }
    }
    assert_eq!(
        max_err, 0,
        "g729 max error {max_err} at {max_i}: got {} want {}",
        got[max_i], want[max_i]
    );
}

#[test]
fn g729_parser_six_point_four_heuristic() {
    let (pkts, _) = g729_fixture();
    let stream: Vec<u8> = pkts.concat();
    let mut p = G729Parser::new().with_stream_info(6400, 1, 0);
    let got = drive(&mut p, &stream, 5);
    assert!(got[..got.len() - 1].iter().all(|p| p.len() == 8), "6.4k blocks are 8 bytes");
    assert_eq!(got.last().map(Vec::len), Some(stream.len() % 8).filter(|n| *n != 0));
    assert_eq!(got.concat(), stream, "no bytes lost");
}

#[test]
fn g729_parser_garbage_never_panics() {
    let (pkts, _) = g729_fixture();
    for chunk in [
        &[][..],
        &[0u8; 1],
        &[0xff; 3],
        &pkts[0][..5],
        &pkts[0][..],
        &[0x00; 21],
    ] {
        for bit_rate in [0i64, 6400, 8000, 16000] {
            let mut p = G729Parser::new().with_stream_info(bit_rate, 2, 0);
            let _ = p.parse(chunk);
            let _ = p.parse(&[]);
        }
    }
}

/* -------------------------------- Misc4 --------------------------------- */

#[test]
fn misc4_parser_reconstructs_packet_list() {
    let pkts = packets(&load("misc4_parser", "pkts.bin"));
    let stream: Vec<u8> = pkts.concat();
    let mut p = Misc4Parser::new().with_sample_rate(8000);
    let parsed = drive(&mut p, &stream, 0);
    assert_eq!(parsed, pkts, "misc4 packet split");
}

#[test]
fn misc4_parser_chunked_is_lossless() {
    let pkts = packets(&load("misc4_parser", "pkts.bin"));
    let stream: Vec<u8> = pkts.concat();
    for chunk in [1usize, 3, 5, 17, 4096] {
        let mut p = Misc4Parser::new().with_sample_rate(8000);
        let parsed = drive(&mut p, &stream, chunk);
        assert_eq!(parsed.concat(), stream, "misc4 lost bytes (chunk {chunk})");
    }
}

#[test]
fn misc4_parser_decode_sample_exact() {
    let extradata = load("misc4_parser", "extradata.bin");
    let pkts = packets(&load("misc4_parser", "pkts.bin"));
    let want = i16s(&load("misc4_parser", "ref.s16"));

    let stream: Vec<u8> = pkts.concat();
    let mut p = Misc4Parser::new().with_sample_rate(8000);
    let parsed = drive(&mut p, &stream, 0);
    assert_eq!(parsed, pkts);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_MISC4);
    par.extradata = extradata;
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    let mut d = Misc4Decoder::new();
    d.open(&par).unwrap();
    for p in &parsed {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
    }
    let _ = d.send_packet(None);

    let mut frames: Vec<Vec<i16>> = Vec::new();
    let mut repeats = 0usize;
    loop {
        match d.receive_frame() {
            Ok(f) => {
                repeats = 0;
                assert_eq!(f.nb_samples, 58);
                frames.push(i16s(f.plane(0)));
            }
            Err(e) if e == AVERROR_EOF => break,
            // One packet of the sample is rejected by the C decoder too.
            Err(_) => {
                repeats += 1;
                assert!(repeats < 10_000, "decoder stopped making progress");
            }
        }
    }

    let written_last = d.last_frame_written();
    let last_len = frames.last().map_or(0, Vec::len);
    let mut pos = 0usize;
    for (idx, f) in frames.iter().enumerate() {
        let last = idx + 1 == frames.len();
        let n = if last { written_last } else { f.len() };
        assert_eq!(&f[..n], &want[pos..pos + n], "misc4 frame {idx}");
        pos += n;
    }
    assert_eq!(
        pos + (last_len - written_last),
        want.len(),
        "misc4: sample count"
    );
}

#[test]
fn misc4_parser_garbage_never_panics() {
    let pkts = packets(&load("misc4_parser", "pkts.bin"));
    for chunk in [&[][..], &[0u8; 1], &[0x11, 0x1b], &[0xff; 9], &pkts[0][..7]] {
        for rate in [0i32, 8000, 16000, 48000] {
            let mut p = Misc4Parser::new().with_sample_rate(rate);
            let _ = p.parse(chunk);
            let _ = p.parse(&[]);
        }
    }
}
