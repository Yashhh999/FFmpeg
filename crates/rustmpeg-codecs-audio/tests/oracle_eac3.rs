//! E-AC-3 oracle test: mono 48kHz tone.encode frames (768B each) vs
//! oracle raw decode. 16 frames x 1536 samples = 24576; ref trims to
//! 24000 (0.5s), so compare the overlapping prefix.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EAC3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::ac3::Ac3Decoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn eac3_oracle_tone() {
    let ref_b = hex_bytes(include_str!("eac3_ref.hex").trim());
    let want: Vec<f32> = ref_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_EAC3);
    par.sample_rate = 48000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    let mut d = Ac3Decoder::new_eac3();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("eac3_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 1536);
        got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    eprintln!("eac3 got {} want {}", got.len(), want.len());
    // oracle ref starts at the first real sample: our block 0 is the
    // zero-delay priming block, so compare got[256..] vs want[..]
    let off = 256usize;
    let n = (got.len() - off).min(want.len());
    let maxerr = got[off..off + n].iter().zip(want[..n].iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let rms = (got[off..off + n].iter().zip(want[..n].iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / n as f32).sqrt();
    let wrms = (want[..n].iter().map(|b| b * b).sum::<f32>() / n as f32).sqrt();
    eprintln!("eac3 off256 maxerr={maxerr} rms={rms} ref_rms={wrms}");
    eprintln!("got[256..264]={:?}", &got[off..off + 8]);
    eprintln!("want[:8]={:?}", &want[..8]);
    assert!(maxerr <= 1e-3, "sample mismatch maxerr {maxerr} rms {rms} ref {wrms}");
}
