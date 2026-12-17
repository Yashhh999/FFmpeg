//! MACE oracle tests: FATE `qt-surge-suite` samples decoded by the system
//! FFmpeg 9.1 (`ffmpeg -i surge-N-8-MAC{3,6}.mov -f s16le ref.s16`), then fed to
//! this port packet by packet. Output is `AV_SAMPLE_FMT_S16P`; the reference is
//! interleaved s16le and is deinterleaved before the exact comparison.
//!
//! Fixtures (binary, no ffmpeg needed at test time):
//! - `<tag>_pkts.bin`: length-prefixed (`u32` LE) MACE packets from the MOV.
//! - `<tag>_ref.s16`: interleaved s16le decoded reference.
//!
//! Provenance: `surge-1-8-MAC3.mov`, `surge-2-8-MAC3.mov`,
//! `surge-1-8-MAC6.mov`, `surge-2-8-MAC6.mov` from the FATE suite
//! (`fate-suite.ffmpeg.org/qt-surge-suite/`). The checked-in fixtures hold the
//! first 64 packets of each (the whole files were verified sample-exact
//! during development); MACE has no extradata.
//!
//! MACE is pure integer, so the comparison is exact.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MACE3, AV_CODEC_ID_MACE6};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::mace::MaceDecoder;
use rustmpeg_util::{AV_SAMPLE_FMT_S16P, AVPacket};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mace")
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(data_dir().join(name)).unwrap_or_else(|e| panic!("missing fixture {name}: {e}"))
}

fn packets(bytes: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 4 <= bytes.len() {
        let len = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        off += 4;
        out.push(&bytes[off..off + len]);
        off += len;
    }
    out
}

fn run(tag: &str, codec_id: i32, channels: usize) {
    let pkt_file = read(&format!("{tag}_pkts.bin"));
    let ref_bytes = read(&format!("{tag}_ref.s16"));
    let pkts = packets(&pkt_file);

    let mut par = AVCodecParameters::new(1, codec_id);
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout {
        mask: if channels == 2 { 0x3 } else { 0x4 },
        nb_channels: channels as i32,
    };
    let mut dec = MaceDecoder::new(codec_id);
    dec.open(&par).unwrap();

    let mut got: Vec<Vec<u8>> = vec![Vec::new(); channels];
    for (n, pkt) in pkts.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(frame.format, AV_SAMPLE_FMT_S16P, "{tag} packet {n}");
        assert_eq!(frame.channels as usize, channels, "{tag} packet {n}");
        for ch in 0..channels {
            got[ch].extend_from_slice(frame.plane(ch));
        }
    }

    // Deinterleave the reference and compare sample-exact.
    let ref_samples: Vec<i16> = ref_bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    for ch in 0..channels {
        let want: Vec<i16> = ref_samples
            .iter()
            .skip(ch)
            .step_by(channels)
            .copied()
            .collect();
        let have: Vec<i16> = got[ch]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(have.len(), want.len(), "{tag} ch{ch} sample count");
        let mut max_err = 0i32;
        for (i, (a, b)) in have.iter().zip(want.iter()).enumerate() {
            let e = (*a as i32 - *b as i32).abs();
            max_err = max_err.max(e);
            assert_eq!(a, b, "{tag} ch{ch} sample {i}: got {a} want {b}");
        }
        assert_eq!(max_err, 0, "{tag} ch{ch} max error");
    }
}

#[test]
fn mace3_mono_sample_exact() {
    run("mac3_mono", AV_CODEC_ID_MACE3, 1);
}

#[test]
fn mace3_stereo_sample_exact() {
    run("mac3_stereo", AV_CODEC_ID_MACE3, 2);
}

#[test]
fn mace6_mono_sample_exact() {
    run("mac6_mono", AV_CODEC_ID_MACE6, 1);
}

#[test]
fn mace6_stereo_sample_exact() {
    run("mac6_stereo", AV_CODEC_ID_MACE6, 2);
}
