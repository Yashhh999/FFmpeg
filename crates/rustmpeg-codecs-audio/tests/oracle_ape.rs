//! APE (Monkey's Audio) 3.99 decoder test.
//!
//! Fixtures were encoded by a Python mirror of the FFmpeg APE range encoder
//! (`.tools/my/ape_gen8.py`, `.tools/my/ape_probe.py`), wrapped into a real
//! v3.99 container, and decoded by the system FFmpeg 9.1 oracle into
//! `-f s16le` reference PCM (`ape_ref.hex`). `ape_pkts.hex` holds the
//! demuxer-style packets ([nblocks LE][skip LE] + word-swapped frame data),
//! exactly what libavformat/ape.c hands to the decoder.
//!
//! Frames: 20 / 100 / 200 / 400 blocks, mono, 16-bit, compression level 2000
//! (`fset` 1 -> 16-tap adaptive filter, fracbits 11), version 3990 entropy
//! (counts_3980 + pivot coder), mono_3950 predictor.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APE, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::apedec::ApeDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

#[test]
fn ape_oracle_synthetic_3990_frames() {
    let ref_b = hex_bytes(include_str!("ape_ref.hex").trim());
    let want: Vec<i16> = ref_b
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let expected_sizes = [20usize, 100, 200, 400];
    assert_eq!(want.len(), expected_sizes.iter().sum::<usize>());

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APE);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = 1;
    par.bits_per_coded_sample = 16;
    par.extradata = vec![0x96, 0x0F, 0xD0, 0x07, 0x00, 0x00]; // version 3990, level 2000, flags 0

    let mut d = ApeDecoder::new();
    d.open(&par).expect("open ape");

    let mut got: Vec<i16> = Vec::new();
    let lines: Vec<&str> = include_str!("ape_pkts.hex").lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert_eq!(lines.len(), expected_sizes.len());
    for (idx, line) in lines.iter().enumerate() {
        let pkt = hex_bytes(line);
        d.send_packet(Some(&AVPacket::new(&pkt))).expect("send packet");
        let f = d.receive_frame().expect("frame");
        assert_eq!(f.nb_samples as usize, expected_sizes[idx], "frame {idx} nb_samples");
        assert_eq!(f.channels, 1);
        let plane = f.plane(0);
        got.extend(plane.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
        // no second frame should be queued
        assert!(d.receive_frame().is_err(), "unexpected extra frame after {idx}");
    }
    assert_eq!(got.len(), want.len());
    let mismatches: Vec<(usize, i16, i16)> = got
        .iter()
        .zip(want.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| (i, *a, *b))
        .collect();
    eprintln!("ape got {} samples, mismatches {}", got.len(), mismatches.len());
    if !mismatches.is_empty() {
        eprintln!("first mismatches: {:?}", &mismatches[..mismatches.len().min(12)]);
    }
    assert!(mismatches.is_empty(), "APE sample mismatch vs oracle");
}
