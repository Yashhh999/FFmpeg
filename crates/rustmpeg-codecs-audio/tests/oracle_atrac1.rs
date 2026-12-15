//! ATRAC1 oracle test: synthetic sound units vs oracle decode (forced
//! atrac1 over WAV). Float comparison, RMS-gated (direct IMDCT).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::atrac1::Atrac1Decoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn atrac1_oracle_close() {
    let want_b = hex_bytes(include_str!("at1_ref.hex").trim());
    let want: Vec<f32> = want_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(want.len(), 1024);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC1);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    par.block_align = 212;
    let mut d = Atrac1Decoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("at1_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 512);
        got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    assert_eq!(got.len(), want.len());
    let mut maxerr = 0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        maxerr = maxerr.max((a - b).abs());
    }
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    eprintln!("atrac1 maxerr {maxerr} rms got {} want {}", rms(&got), rms(&want));
    assert!(rms(&want) > 0.0);
    eprintln!("got[:16] {:?}", &got[..16]);
    eprintln!("want[:16] {:?}", &want[..16]);
    for fr in 0..2 {
        let g = &got[fr*512..(fr+1)*512]; let w = &want[fr*512..(fr+1)*512];
        let rg = (g.iter().map(|x| x*x).sum::<f32>()/512.0).sqrt();
        let rw = (w.iter().map(|x| x*x).sum::<f32>()/512.0).sqrt();
        eprintln!("frame{fr} rms got {rg} want {rw} ratio {}", rg/rw);
    }
    let fd = got.iter().zip(want.iter()).position(|(a, b)| (a - b).abs() > 1e-9);
    eprintln!("firstdiff {:?}", fd);
    assert!((rms(&got) - rms(&want)).abs() / rms(&want) < 0.05, "rms mismatch");
    assert!(maxerr < 0.02, "maxerr {maxerr}");
}

#[test]
fn atrac1_too_small() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ATRAC1);
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    par.block_align = 212;
    let mut d = Atrac1Decoder::new();
    d.open(&par).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 100]))).is_err());
}
