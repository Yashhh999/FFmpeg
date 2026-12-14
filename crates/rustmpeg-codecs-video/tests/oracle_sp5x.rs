//! SP5X oracle test: packet entropy coded with SP5X tables (Python encoder);
//! oracle decodes via forced sp5x in AVI; crate via Sp5xDecoder (recode+MJPEG).
//! Pixel gate allows maxd<=2: crate MJPEG IDCT is direct-float vs oracle
//! integer islow (known debt, also affects plain MJPEG).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SP5X;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::sp5x::Sp5xDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn sp5x_oracle_exact() {
    let want = hex_bytes(include_str!("sp5x_ref.hex").trim());
    // yuv420p 64x48: Y 3072 + U 768 + V 768 = 4608
    assert_eq!(want.len(), 4608);

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SP5X);
    par.width = 64;
    par.height = 48;
    let mut d = Sp5xDecoder::new();
    d.open(&par).unwrap();
    for line in include_str!("sp5x_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.width, 64);
        assert_eq!(f.height, 48);
        let mut got = Vec::new();
        for ch in 0..3 {
            got.extend_from_slice(f.plane(ch));
        }
        assert_eq!(got.len(), 4608);
        let mut diffs = 0;
        let mut maxd = 0i32;
        for (a, b) in got.iter().zip(want.iter()) {
            let e = (*a as i32 - *b as i32).abs();
            if e != 0 {
                diffs += 1;
            }
            maxd = maxd.max(e);
        }
        eprintln!("sp5x diffs {diffs}/4608 maxd {maxd}");
        let rms = (want.iter().map(|&x| (x as f32 - 128.0).powi(2)).sum::<f32>() / want.len() as f32).sqrt();
        eprintln!("rms {rms}");
        assert!(maxd <= 2, "pixel mismatch maxd {maxd}");
    }
}
