//! QDM2 oracle test: the FATE suite sample `qdm2/subpacket12.mov`
//! (fate-suite.ffmpeg.org/qdm2/) decoded by this port vs the system
//! FFmpeg 9.1 oracle.
//!
//! Fixtures (binary, no ffmpeg needed at test time):
//! - `subpacket12_extradata.bin`: the 84-byte QuickTime `wave`/`QDCA`/`QDCP`
//!   extradata (1 channel, 44.1 kHz, 48 kb/s, group size 2048, FFT size 128,
//!   checksum size 512).
//! - `subpacket12_packets.bin`: the eight 512-byte audio packets of the MOV
//!   (all eight are byte-identical in the file).
//! - `subpacket12_ref.s16`: oracle decode of the whole file,
//!   `ffmpeg -i subpacket12.mov -f s16le`, 32768 bytes = 8 frames x 2048
//!   mono samples, output format `AV_SAMPLE_FMT_S16`.
//!
//! The decoder is a literal port of `libavcodec/qdm2.c`; the only floating
//! transforms are the 256-point inverse RDFT (a 128-point complex
//! split-radix FFT plus twiddles) and the MPEG synthesis filter, both ported
//! operation for operation. The comparison is sample-exact (max error 0).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QDM2;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::qdm2::Qdm2Decoder;
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AVPacket};
use std::path::{Path, PathBuf};

const CHECKSUM_SIZE: usize = 512;
const FRAME_SAMPLES: usize = 2048;

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("qdm2")
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(data_dir().join(name)).unwrap_or_else(|e| panic!("missing fixture {name}: {e}"))
}

fn s16(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[test]
fn qdm2_subpacket12_sample_exact() {
    let extradata = read("subpacket12_extradata.bin");
    let packets = read("subpacket12_packets.bin");
    let want = s16(&read("subpacket12_ref.s16"));

    assert_eq!(packets.len() % CHECKSUM_SIZE, 0);
    let nb_packets = packets.len() / CHECKSUM_SIZE;
    assert_eq!(want.len(), nb_packets * FRAME_SAMPLES);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_QDM2);
    par.extradata = extradata;
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x4); // mono

    let mut dec = Qdm2Decoder::new();
    dec.open(&par).unwrap();

    let mut got: Vec<i16> = Vec::new();
    for (n, pkt) in packets.chunks_exact(CHECKSUM_SIZE).enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_S16);
        assert_eq!(f.nb_samples, FRAME_SAMPLES as i32);
        assert_eq!(f.channels, 1);
        let frame = s16(f.plane(0));
        assert_eq!(frame.len(), FRAME_SAMPLES);

        // Per-frame check: exact for every frame.
        let frame_want = &want[n * FRAME_SAMPLES..(n + 1) * FRAME_SAMPLES];
        let mut maxerr = 0i32;
        let mut first_diff = None;
        for (i, (&a, &b)) in frame.iter().zip(frame_want.iter()).enumerate() {
            let e = (a as i32 - b as i32).abs();
            maxerr = maxerr.max(e);
            if a != b && first_diff.is_none() {
                first_diff = Some((i, a, b));
            }
        }
        eprintln!("frame {n}: maxerr {maxerr} first_diff {first_diff:?}");
        assert_eq!(
            maxerr, 0,
            "frame {n} not sample-exact (first diff {first_diff:?})"
        );
        got.extend(frame);
    }

    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(want.iter()).all(|(a, b)| a == b));
}

#[test]
fn qdm2_truncated_packet_never_panics() {
    let extradata = read("subpacket12_extradata.bin");
    let packets = read("subpacket12_packets.bin");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_QDM2);
    par.extradata = extradata;
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(0x4);

    let mut dec = Qdm2Decoder::new();
    dec.open(&par).unwrap();

    // Every prefix length of the first packet must not panic; shorter than
    // checksum_size is rejected, longer prefixes decode or error cleanly.
    let pkt = &packets[..CHECKSUM_SIZE];
    for len in 0..=pkt.len() {
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..len])));
        while dec.receive_frame().is_ok() {}
    }

    // Byte-level corruptions must not panic either.
    let mut seed = 0xdead_beefu32;
    for _ in 0..16 {
        let mut bad = pkt.to_vec();
        for b in bad.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if seed & 0x8000_0000 != 0 {
                *b ^= (seed >> 24) as u8;
            }
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&bad)));
        while dec.receive_frame().is_ok() {}
    }
}
