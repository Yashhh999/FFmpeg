//! IMC oracle test: FATE `imc/imc.avi` audio packets decoded by system
//! FFmpeg 9.1 with `-cpuflags 0` (portable C av_tx MDCT path, which this port
//! implements bit-exactly; the AVX2 codelets round differently).
//!
//! Fixtures:
//! - `imc_pkts.bin`: raw 64-byte IMC packets (mono, 11025 Hz).
//! - `imc_ref.f32`: the decoder output (`ffmpeg -cpuflags 0 -i imc.avi
//!   -f f32le`), 256 samples per packet.
//!
//! Comparison is bit-exact on f32 (`max error == 0`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_IMC, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::imc::ImcDecoder;
use rustmpeg_util::{AV_SAMPLE_FMT_FLTP, AVPacket};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("imc")
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(data_dir().join(name)).unwrap_or_else(|e| panic!("missing fixture {name}: {e}"))
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn imc_fate_sample_exact() {
    let pkt_bytes = read("imc_pkts.bin");
    let want = f32s(&read("imc_ref.f32"));

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_IMC);
    par.sample_rate = 11025;
    par.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
        mask: 0x4,
        nb_channels: 1,
    };

    let mut dec = ImcDecoder::new(AV_CODEC_ID_IMC);
    dec.open(&par).expect("open");

    let mut got: Vec<f32> = Vec::new();
    for (n, pkt) in pkt_bytes.chunks_exact(64).enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt)))
            .expect("send_packet");
        let frame = dec.receive_frame().expect("receive_frame");
        assert_eq!(frame.format, AV_SAMPLE_FMT_FLTP, "packet {n}");
        assert_eq!(frame.nb_samples, 256, "packet {n}");
        let plane = frame.plane(0);
        got.extend(
            plane
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
    }

    assert_eq!(got.len(), want.len(), "sample count");
    let mut max_err = 0f32;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let e = (g - w).abs();
        max_err = max_err.max(e);
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "sample {i}: got {g} ({:#010x}) want {w} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
    assert_eq!(max_err, 0.0, "max error");
}
