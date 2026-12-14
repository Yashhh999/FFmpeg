//! TwinVQ oracle tests: synthetic VQF frames (mode 11 kHz/8 kbps/ch)
//! decoded by oracle FFmpeg 9.1 vs crate decoder. Packets are the
//! demuxer-framed bytes ([skip][lastbits][payload...]). The direct f64
//! half-IMDCT reproduces av_tx to float precision (maxerr < 1e-5).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TWINVQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::twinvq::TwinVqDecoder;
use rustmpeg_util::AVPacket;

fn params(channels_minus1: u32, kbps: u32, block_align: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TWINVQ);
    par.extradata = vec![
        0, 0, 0, channels_minus1 as u8,
        0, 0, 0, kbps as u8,
        0, 0, 0, 11,
    ];
    par.sample_rate = 11025;
    par.block_align = block_align;
    par
}

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

fn run_mono(pkts_hex: &str, ref_hex: &str) -> (Vec<f32>, Vec<f32>) {
    let want_b = hex_bytes(ref_hex.trim());
    let want: Vec<f32> = want_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut d = TwinVqDecoder::new();
    d.open(&params(0, 8, 48)).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in pkts_hex.lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        if let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, 512);
            got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        }
    }
    d.send_packet(None).unwrap();
    assert_eq!(got.len(), want.len(), "got {} want {}", got.len(), want.len());
    (got, want)
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    let mut maxerr = 0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        maxerr = maxerr.max((a - b).abs());
    }
    eprintln!("{name} maxerr {maxerr}");
    assert!(maxerr < 1e-3, "{name} maxerr {maxerr}");
}

#[test]
fn twinvq_short_oracle() {
    let (got, want) = run_mono(include_str!("twinvq_pkts.hex"), include_str!("twinvq_ref.hex"));
    check("short", &got, &want);
}

#[test]
fn twinvq_medium_oracle() {
    let (got, want) = run_mono(include_str!("twinvq_med_pkts.hex"), include_str!("twinvq_med_ref.hex"));
    check("medium", &got, &want);
}

#[test]
fn twinvq_long_oracle() {
    let (got, want) = run_mono(include_str!("twinvq_long_pkts.hex"), include_str!("twinvq_long_ref.hex"));
    check("long", &got, &want);
}

#[test]
fn twinvq_stereo_oracle() {
    // Oracle f32le is packed interleaved; deinterleave to planar.
    let want_b = hex_bytes(include_str!("twinvq_st_ref.hex").trim());
    let packed: Vec<f32> = want_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut want: Vec<f32> = Vec::with_capacity(packed.len());
    for ch in 0..2 {
        want.extend(packed.iter().skip(ch).step_by(2));
    }
    let mut d = TwinVqDecoder::new();
    d.open(&params(1, 16, 94)).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("twinvq_st_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        if let Ok(f) = d.receive_frame() {
            for ch in 0..2 {
                got.extend(f.plane(ch).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }
        }
    }
    d.send_packet(None).unwrap();
    assert_eq!(got.len(), want.len(), "got {} want {}", got.len(), want.len());
    // got layout is frame-major (L frame, R frame, ...); want is plane-major.
    // Reorder got to plane-major for comparison.
    let nframes = want.len() / 2 / 512;
    let mut got_planar: Vec<f32> = Vec::with_capacity(got.len());
    for ch in 0..2 {
        for fr in 0..nframes {
            let base = (fr * 2 + ch) * 512;
            got_planar.extend_from_slice(&got[base..base + 512]);
        }
    }
    check("stereo", &got_planar, &want);
}

#[test]
fn twinvq_bad_extradata() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TWINVQ);
    par.extradata = vec![0; 4];
    let mut d = TwinVqDecoder::new();
    assert!(d.open(&par).is_err());
}

#[test]
fn twinvq_bad_window_type() {
    let mut d = TwinVqDecoder::new();
    d.open(&params(0, 8, 48)).unwrap();
    // skip byte 8, skip 8 bits, then window type 15 (invalid)
    let mut pkt = vec![8u8, 0u8, 0xF0];
    pkt.resize(49, 0);
    assert!(d.send_packet(Some(&AVPacket::new(&pkt))).is_err());
}
