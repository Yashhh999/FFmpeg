//! Batch 18 oracle tests: MetaSound (`metasound.c` + shared `twinvq.c`) and
//! WMA Voice (`wmavoice.c`).
//!
//! Fixtures are embedded, so the tests never invoke ffmpeg.
//!
//! * MetaSound: `asf-wmv/Saolin.audio_0x75-VoxwareMetaSound.V4CC_MP42.asf`
//!   from samples.ffmpeg.org. `pkts.bin` holds the ASF demuxer packets,
//!   `extradata.bin` the 16-byte `VOX.`/`VOxk` (16 kHz mono, 16 kbps) config and
//!   `ref.f32` the `ffmpeg -cpuflags 0 -i saolin.asf -f f32le` decode.
//!   All 628 frames (643072 samples) compare exactly.
//!
//! * WMA Voice: `wmavoice/streaming_CBR-11K.wma` from the FATE suite (8 kHz
//!   mono, block_align 300, 46-byte extradata). `pkts.bin` holds the ASF
//!   demuxer packets and `ref_noapf.f32` the decode of
//!   `ffmpeg -cpuflags 0 -i streaming_CBR-11K_noapf.wma -f f32le`, where the
//!   averaging-projection-filter flag (extradata byte 18, bit 0) was cleared.
//!   This is the documented limit: the DCT-I/DST-I codelets used by the APF
//!   are ported structurally but their prime-factor FFT (lengths 63/65) is
//!   evaluated directly, so only the APF-disabled stream is bit-exact. All
//!   276 frames (132007 samples, including the final 7-sample drain frame)
//!   compare exactly.
//!
//! Truncation/garbage-input tests follow each codec's decoder tests.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_METASOUND, AV_CODEC_ID_WMAVOICE};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::metasound::MetaSoundDecoder;
use rustmpeg_codecs_audio::wmavoice::WmaVoiceDecoder;
use rustmpeg_util::AVPacket;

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

/* -------------------------------- MetaSound ------------------------------ */

fn metasound_decoder() -> MetaSoundDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_METASOUND);
    par.extradata = load("metasound", "extradata.bin");
    par.sample_rate = 16000;
    par.ch_layout.nb_channels = 1;
    let mut d = MetaSoundDecoder::new();
    d.open(&par).unwrap();
    d
}

#[test]
fn metasound_voxk_mono_sample_exact() {
    let pkts = packets(&load("metasound", "pkts.bin"));
    let want = f32s(&load("metasound", "ref.f32"));

    let mut d = metasound_decoder();
    let mut got: Vec<f32> = Vec::new();
    for p in &pkts {
        let _ = d.send_packet(Some(&AVPacket::new(p)));
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, 1024);
            assert_eq!(f.channels, 1);
            got.extend(f32s(f.plane(0)));
        }
    }
    let _ = d.send_packet(None);
    while let Ok(f) = d.receive_frame() {
        got.extend(f32s(f.plane(0)));
    }
    assert_f32_exact(&got, &want, "metasound");
}

#[test]
fn metasound_truncation_never_panics() {
    let pkts = packets(&load("metasound", "pkts.bin"));
    for p in pkts.iter().take(6) {
        for cut in [0usize, 1, 2, 3, 4, 7, 16, 64, 127, 128, 129, p.len() / 2, p.len() - 1] {
            let cut = cut.min(p.len());
            let mut d = metasound_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
            let _ = d.send_packet(None);
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(53) {
            let mut q = p.clone();
            q[i] ^= 0x5A;
            let mut d = metasound_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
}

/* -------------------------------- WMA Voice ------------------------------ */

fn wmavoice_decoder() -> WmaVoiceDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_WMAVOICE);
    par.extradata = load("wmavoice", "extradata_noapf.bin");
    par.sample_rate = 8000;
    par.block_align = 300;
    par.ch_layout.nb_channels = 1;
    let mut d = WmaVoiceDecoder::new();
    d.open(&par).unwrap();
    d
}

#[test]
fn wmavoice_11k_sample_exact() {
    let pkts = packets(&load("wmavoice", "pkts.bin"));
    let want = f32s(&load("wmavoice", "ref_noapf.f32"));

    let mut d = wmavoice_decoder();
    let mut got: Vec<f32> = Vec::new();
    for p in &pkts {
        let _ = d.send_packet(Some(&AVPacket::new(p)));
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.channels, 1);
            got.extend(f32s(f.plane(0)));
        }
    }
    let _ = d.send_packet(None);
    while let Ok(f) = d.receive_frame() {
        got.extend(f32s(f.plane(0)));
    }
    assert_f32_exact(&got, &want, "wmavoice");
}

#[test]
fn wmavoice_truncation_never_panics() {
    let pkts = packets(&load("wmavoice", "pkts.bin"));
    for p in pkts.iter().take(5) {
        for cut in [0usize, 1, 2, 3, 4, 7, 16, 64, 150, 299] {
            let cut = cut.min(p.len());
            let mut d = wmavoice_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
            let _ = d.send_packet(None);
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(59) {
            let mut q = p.clone();
            q[i] ^= 0x5A;
            let mut d = wmavoice_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
}
