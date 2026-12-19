//! Batch 17 oracle tests: Cook (`cook.c`), On2AVC (`on2avc.c`) and Dolby E
//! (`dolby_e.c` + `dolby_e_parse.c`).
//!
//! Every fixture under `tests/<codec>/` was produced with the system
//! `FFmpeg` 9.1 binaries and is embedded, so the tests never invoke ffmpeg.
//! References are decoded with `-cpuflags 0` (portable C transform path,
//! required because the `av_tx` AVX2 codelets round differently).
//!
//! * Cook: `real/ra_cook.rm` from the FATE suite (joint stereo, 44.1 kHz,
//!   block_align 186). Packets were extracted with `-map 0:a:0 -c copy
//!   -f data` (the RM sample is truncated upstream, so the last packet is
//!   missing there too); the reference is `ffmpeg -cpuflags 0 -i ra_cook.rm
//!   -f f32le -acodec pcm_f32le`.
//! * On2AVC: `vp7/potter-40.vp7` (AV500 mono, 16 kHz, codec_tag 0x500).
//!   Packets and reference as above; all 1358 subframes compare exactly.
//! * Dolby E: `dolby_e/16-11` (S337M, 16-bit words, 6 channels, 44.8 kHz).
//!   The raw file is demuxed by the s337m demuxer into 7664-byte packets;
//!   the reference is the native FLTP output without resampling.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_COOK, AV_CODEC_ID_DOLBY_E, AV_CODEC_ID_ON2AVC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::cook::CookDecoder;
use rustmpeg_codecs_audio::dolby_e::DolbyEDecoder;
use rustmpeg_codecs_audio::on2avc::On2AvcDecoder;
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

/* ---------------------------------- Cook --------------------------------- */

const COOK_BLOCK_ALIGN: i32 = 186;
const COOK_RATE: i32 = 44100;

fn cook_decoder() -> CookDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_COOK);
    par.extradata = load("cook", "extradata.bin");
    par.sample_rate = COOK_RATE;
    par.block_align = COOK_BLOCK_ALIGN;
    par.ch_layout.nb_channels = 2;
    let mut d = CookDecoder::new();
    d.open(&par).unwrap();
    d
}

#[test]
fn cook_joint_stereo_sample_exact() {
    let pkts = packets(&load("cook", "pkts.bin"));
    let want = f32s(&load("cook", "ref.f32"));

    let mut d = cook_decoder();
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); 2];
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, 1024);
            assert_eq!(f.channels, 2);
            for (ch, plane) in planes.iter_mut().enumerate() {
                plane.extend(f32s(f.plane(ch)));
            }
        }
    }
    d.send_packet(None).unwrap();

    let frames = planes[0].len();
    assert_eq!(frames * 2, want.len(), "cook reference sample count");
    let mut inter = Vec::with_capacity(want.len());
    for i in 0..frames {
        inter.push(planes[0][i]);
        inter.push(planes[1][i]);
    }
    assert_f32_exact(&inter, &want, "cook");
}

#[test]
fn cook_truncation_never_panics() {
    let pkts = packets(&load("cook", "pkts.bin"));
    // Only the first few packets keep the test fast; the decoder state is
    // reset for every cut.
    for p in pkts.iter().take(6) {
        for cut in [0usize, 1, 3, 4, 5, 8, 16, 64, 128, p.len() / 2, p.len() - 1] {
            let cut = cut.min(p.len());
            let mut d = cook_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
            let _ = d.send_packet(None);
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(37) {
            let mut q = p.clone();
            q[i] ^= 0x5A;
            let mut d = cook_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
}

#[test]
fn cook_short_packet_is_consumed_without_frame() {
    let mut d = cook_decoder();
    d.send_packet(Some(&AVPacket::new(&[0u8; 10]))).unwrap();
    assert!(d.receive_frame().is_err());
}

/* ------------------------------- Dolby E -------------------------------- */

#[test]
fn dolby_e_16bit_sample_exact() {
    let pkts = packets(&load("dolby_e", "pkts.bin"));
    let want = f32s(&load("dolby_e", "ref.f32"));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DOLBY_E);
    par.sample_rate = 44800;
    par.ch_layout.nb_channels = 6;
    let mut d = DolbyEDecoder::new();
    d.open(&par).unwrap();
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); 6];
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, 1792);
            assert_eq!(f.channels, 6);
            for (ch, plane) in planes.iter_mut().enumerate() {
                plane.extend(f32s(f.plane(ch)));
            }
        }
    }

    let frames = planes[0].len();
    let mut inter = Vec::with_capacity(want.len());
    for i in 0..frames {
        for plane in planes.iter() {
            inter.push(plane[i]);
        }
    }
    assert_f32_exact(&inter, &want, "dolby_e");
}

#[test]
fn dolby_e_truncation_never_panics() {
    let pkts = packets(&load("dolby_e", "pkts.bin"));
    for p in pkts.iter().take(4) {
        for cut in [
            0usize,
            1,
            2,
            3,
            4,
            5,
            16,
            64,
            512,
            4096,
            p.len() / 2,
            p.len() - 1,
        ] {
            let cut = cut.min(p.len());
            let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DOLBY_E);
            par.sample_rate = 44800;
            par.ch_layout.nb_channels = 6;
            let mut d = DolbyEDecoder::new();
            d.open(&par).unwrap();
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
            let _ = d.send_packet(None);
            while d.receive_frame().is_ok() {}
        }
    }
}

/* -------------------------------- On2AVC -------------------------------- */

fn on2avc_decoder() -> On2AvcDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ON2AVC);
    par.sample_rate = 16000;
    par.ch_layout.nb_channels = 1;
    par.codec_tag = 0x500; // AV500: one raw subframe per packet
    let mut d = On2AvcDecoder::new();
    d.open(&par).unwrap();
    d
}

#[test]
fn on2avc_av500_mono_sample_exact() {
    let pkts = packets(&load("on2avc", "pkts.bin"));
    let want = f32s(&load("on2avc", "ref.f32"));

    let mut d = on2avc_decoder();
    let mut got = Vec::new();
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, 1024);
            assert_eq!(f.channels, 1);
            got.extend(f32s(f.plane(0)));
        }
    }
    assert_f32_exact(&got, &want, "on2avc");
}

#[test]
fn on2avc_truncation_never_panics() {
    let pkts = packets(&load("on2avc", "pkts.bin"));
    for p in pkts.iter().take(5) {
        for cut in [0usize, 1, 2, 3, 4, 5, 8, 32, 128, p.len() / 2, p.len() - 1] {
            let cut = cut.min(p.len());
            let mut d = on2avc_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&p[..cut])));
            while d.receive_frame().is_ok() {}
            let _ = d.send_packet(None);
            while d.receive_frame().is_ok() {}
        }
        for i in (0..p.len()).step_by(29) {
            let mut q = p.clone();
            q[i] ^= 0x5A;
            let mut d = on2avc_decoder();
            let _ = d.send_packet(Some(&AVPacket::new(&q)));
            while d.receive_frame().is_ok() {}
        }
    }
}
