//! TAK oracle test: hand-crafted frames vs oracle decode (sample-exact).
//! Packets are single TAK frames (header + data), extracted from crafted
//! .tak files decoded by the oracle.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TAK;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::tak::TakDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

fn run(pkt_hex: &str, ref_hex: &str, channels: i32) {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TAK);
    par.sample_rate = 44100;
    par.bits_per_coded_sample = 16;
    par.ch_layout.nb_channels = channels;
    par.ch_layout.mask = if channels == 2 { 0x3 } else { 0x4 };
    let mut d = TakDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&hex_bytes(pkt_hex.trim())))).unwrap();
    let f = d.receive_frame().unwrap();
    let want = hex_bytes(ref_hex.trim());
    // oracle s16le reference is interleaved; decoder output is planar
    let nch = channels as usize;
    let frame_pairs = want.len() / (2 * nch);
    for ch in 0..nch {
        let mut plane = Vec::with_capacity(frame_pairs * 2);
        for i in 0..frame_pairs {
            let off = (i * nch + ch) * 2;
            plane.extend_from_slice(&want[off..off + 2]);
        }
        assert_eq!(f.plane(ch), plane.as_slice(), "channel {ch} mismatch");
    }
}

#[test]
fn tak_mono_silence() {
    run(include_str!("takA_pkts.hex"), include_str!("takA_ref.hex"), 1);
}

#[test]
fn tak_last_frame_raw() {
    run(include_str!("takB_pkts.hex"), include_str!("takB_ref.hex"), 1);
}

#[test]
fn tak_stereo_silence() {
    run(include_str!("takC_pkts.hex"), include_str!("takC_ref.hex"), 2);
}

#[test]
fn tak_lpc_subframe() {
    run(include_str!("takD_pkts.hex"), include_str!("takD_ref.hex"), 1);
}
