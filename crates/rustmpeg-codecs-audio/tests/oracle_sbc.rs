//! SBC oracle test: oracle-encoded sine, sample-exact vs oracle decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SBC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::sbc::SbcDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn sbc_oracle_sample_exact() {
    let all_hex = include_str!("sbc_all.hex");
    let data: Vec<u8> = (0..all_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(all_hex.get(i..i + 2)?, 16).ok()).collect();
    let ref_hex = include_str!("sbc_ref.hex");
    let want: Vec<u8> = (0..ref_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(ref_hex.get(i..i + 2)?, 16).ok()).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SBC);
    par.sample_rate = 44100;
    let mut d = SbcDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    loop {
        if pos >= data.len() {
            break;
        }
        let r = d.send_packet(Some(&AVPacket::new(&data[pos..])));
        match r {
            Ok(()) => {}
            Err(e) => panic!("send failed at pos {pos}: {e}"),
        }
        let f = d.receive_frame().unwrap();
        let n = f.nb_samples as usize;
        let chs = if f.buf[1].is_some() { 2 } else { 1 };
        for i in 0..n {
            for c in 0..chs {
                let p = f.plane(c);
                got.extend_from_slice(&p[i * 2..i * 2 + 2]);
            }
        }
        // advance by SBC frame length: consume via header formula
        let b1 = data[pos + 1];
        let mode = (b1 >> 2) & 3;
        let channels: usize = if mode == 0 { 1 } else { 2 };
        let subbands: usize = if b1 & 1 != 0 { 8 } else { 4 };
        let joint_bytes: usize = if mode == 3 { 1 } else { 0 };
        let scale_bytes = channels * subbands / 2;
        // audio bits = bitpool * blocks; total bits:
        let blocks: usize = (4 * (((b1 >> 4) & 3) as usize) + 4);
        let bitpool = data[pos + 2] as usize;
        let total_bits = 32 + joint_bytes * 8 + scale_bytes * 8 + bitpool * blocks;
        let flen = (total_bits + 7) / 8;
        pos += flen;
    }
    assert_eq!(got.len(), want.len(), "len got {} want {}", got.len(), want.len());
    if got != want {
        let g: Vec<i16> = got.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let w: Vec<i16> = want.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
            if a != b {
                panic!("sample {i}: got {a} want {b}");
            }
        }
    }
}
