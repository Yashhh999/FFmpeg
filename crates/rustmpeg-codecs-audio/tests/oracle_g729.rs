//! G.729 oracle test: synthetic 8 kbit/s packets vs oracle FFmpeg (raw g729
//! demuxer). Fixed-point codec: comparison is sample-exact.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G729;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::g729::G729Decoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn g729_8k_oracle_exact() {
    let want_b = hex_bytes(include_str!("g729_ref.hex").trim());
    let want: Vec<i16> = want_b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(want.len(), 480);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_G729);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    let mut d = G729Decoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<i16> = Vec::new();
    for line in include_str!("g729_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 80);
        got.extend(f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
    }
    assert_eq!(got.len(), want.len());
    let mut maxerr = 0i32;
    let mut maxi = 0usize;
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        let e = (*a as i32 - *b as i32).abs();
        if e > maxerr {
            maxerr = e;
            maxi = i;
        }
    }
    eprintln!("g729 maxerr {maxerr} at {maxi} got {} want {}", got[maxi], want[maxi]);
    assert_eq!(maxerr, 0, "maxerr {maxerr} at {maxi}: got {} want {}", got[maxi], want[maxi]);
}

#[test]
fn g729_erasure_frame() {
    // all-zero packet -> frame erasure path, still produces 80 samples
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_G729);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    let mut d = G729Decoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&[0u8; 10]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 80);
}

#[test]
fn g729_bad_packet_size() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_G729);
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    let mut d = G729Decoder::new();
    d.open(&par).unwrap();
    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 7]))).is_err());
}
