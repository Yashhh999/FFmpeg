//! Standalone oracle test for the H.261 encoder.
//!
//! Every expected elementary stream in `tests/h261_enc/` was produced with
//! system ffmpeg 9.1 from the embedded raw yuv420p frames (see the case
//! table below; the exact ffmpeg command is recorded per case).  Input
//! frames and expected bytes are embedded as hex, so no ffmpeg binary is
//! needed at test time.
//!
//! The encoder is expected to be *byte-identical* to ffmpeg's H.261
//! encoder: picture header, GOB headers, every macroblock (MBA/MTYPE/MV/
//! CBP/TCOEFF) and the final zero padding.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H261, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_codecs_video::h261::enc::H261Encoder;
use rustmpeg_codecs_video::h261::H261Decoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket};

fn unhex(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s.bytes().filter(|c| c.is_ascii_hexdigit()).collect();
    b.chunks(2)
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).unwrap() as u8;
            let lo = (c[1] as char).to_digit(16).unwrap() as u8;
            (hi << 4) | lo
        })
        .collect()
}

struct Case {
    name: &'static str,
    input: &'static str,
    width: usize,
    height: usize,
    gop: i32,
    qscale: Option<i32>,
    bit_rate: i64,
    expected: &'static str,
}

fn cases() -> Vec<Case> {
    vec![
        // ffmpeg -f rawvideo -pix_fmt yuv420p -s 176x144 -r 25 -i in_qcif \
        //   -c:v h261 -b:v 1M -f h261
        Case {
            name: "qcif_1m_inter_rc",
            input: include_str!("h261_enc/in_qcif.hex"),
            width: 176,
            height: 144,
            gop: 12,
            qscale: None,
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/qcif_1m.h261.hex"),
        },
        // ... -b:v 100k
        Case {
            name: "qcif_100k_inter_rc",
            input: include_str!("h261_enc/in_qcif.hex"),
            width: 176,
            height: 144,
            gop: 12,
            qscale: None,
            bit_rate: 100_000,
            expected: include_str!("h261_enc/qcif_100k.h261.hex"),
        },
        // ... -b:v 1M -g 1 (intra-only)
        Case {
            name: "qcif_g1_intra_rc",
            input: include_str!("h261_enc/in_qcif.hex"),
            width: 176,
            height: 144,
            gop: 1,
            qscale: None,
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/qcif_g1.h261.hex"),
        },
        // ... -q:v 2 -g 1 (fixed quantizer, intra-only)
        Case {
            name: "qcif_q2_g1_intra",
            input: include_str!("h261_enc/in_qcif.hex"),
            width: 176,
            height: 144,
            gop: 1,
            qscale: Some(2),
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/qcif_q2_g1.h261.hex"),
        },
        // ... -q:v 5 -g 12 (fixed quantizer, inter)
        Case {
            name: "qcif_q5_g12_inter",
            input: include_str!("h261_enc/in_qcif.hex"),
            width: 176,
            height: 144,
            gop: 12,
            qscale: Some(5),
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/qcif_g12_q5.h261.hex"),
        },
        // ffmpeg ... -s 352x288 ... -c:v h261 -b:v 1M
        Case {
            name: "cif_1m_inter_rc",
            input: include_str!("h261_enc/in_cif.hex"),
            width: 352,
            height: 288,
            gop: 12,
            qscale: None,
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/cif_1m.h261.hex"),
        },
        // ... -b:v 100k
        Case {
            name: "cif_100k_inter_rc",
            input: include_str!("h261_enc/in_cif.hex"),
            width: 352,
            height: 288,
            gop: 12,
            qscale: None,
            bit_rate: 100_000,
            expected: include_str!("h261_enc/cif_100k.h261.hex"),
        },
        // ... -b:v 1M -g 1
        Case {
            name: "cif_g1_intra_rc",
            input: include_str!("h261_enc/in_cif.hex"),
            width: 352,
            height: 288,
            gop: 1,
            qscale: None,
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/cif_g1.h261.hex"),
        },
        // ... -q:v 5 -g 12
        Case {
            name: "cif_q5_g12_inter",
            input: include_str!("h261_enc/in_cif.hex"),
            width: 352,
            height: 288,
            gop: 12,
            qscale: Some(5),
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/cif_g12_q5.h261.hex"),
        },
        // 15 frames so the second I frame (GOP refresh) is covered.
        Case {
            name: "qcif_long_1m_inter_rc",
            input: include_str!("h261_enc/in_qcif_long.hex"),
            width: 176,
            height: 144,
            gop: 12,
            qscale: None,
            bit_rate: 1_000_000,
            expected: include_str!("h261_enc/qcif_long_1m.h261.hex"),
        },
    ]
}

fn frame_from_yuv(data: &[u8], w: usize, h: usize, off: usize) -> AVFrame {
    let ysz = w * h;
    let csz = (w / 2) * (h / 2);
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = w as i32;
    f.height = h as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&data[off..off + ysz]));
    f.buf[1] = Some(AVBuffer::from_bytes(&data[off + ysz..off + ysz + csz]));
    f.buf[2] = Some(AVBuffer::from_bytes(&data[off + ysz + csz..off + ysz + 2 * csz]));
    f.linesize[0] = w as i32;
    f.linesize[1] = (w / 2) as i32;
    f.linesize[2] = (w / 2) as i32;
    f
}

fn encode(case: &Case) -> Vec<u8> {
    let data = unhex(case.input);
    let fsz = case.width * case.height * 3 / 2;
    assert_eq!(data.len() % fsz, 0, "{}: bad input size", case.name);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H261);
    par.width = case.width as i32;
    par.height = case.height as i32;
    par.format = AV_PIX_FMT_YUV420P;
    par.framerate = rustmpeg_util::AVRational::new(25, 1);
    par.bit_rate = case.bit_rate;

    let mut enc = H261Encoder::new()
        .with_gop_size(case.gop)
        .with_qscale(case.qscale);
    enc.open(&par).unwrap();

    let mut out = Vec::new();
    for i in 0..data.len() / fsz {
        let mut f = frame_from_yuv(&data, case.width, case.height, i * fsz);
        f.pts = i as i64;
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        out.extend_from_slice(pkt.data());
    }
    out
}

#[test]
fn h261_encoder_matches_ffmpeg_byte_exact() {
    for case in cases() {
        let want = unhex(case.expected);
        let got = encode(&case);
        let first = got.iter().zip(want.iter()).position(|(a, b)| a != b);
        assert_eq!(
            got.len(),
            want.len(),
            "{}: length {} != oracle {}",
            case.name,
            got.len(),
            want.len()
        );
        assert_eq!(
            first, None,
            "{}: first differing byte {:?}",
            case.name, first
        );
        assert_eq!(got, want, "{}: elementary stream differs", case.name);
    }
}

#[test]
fn h261_encoder_output_is_decodable() {
    let case = &cases()[0];
    let data = unhex(case.input);
    let fsz = case.width * case.height * 3 / 2;
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H261);
    par.width = case.width as i32;
    par.height = case.height as i32;
    par.format = AV_PIX_FMT_YUV420P;
    par.framerate = rustmpeg_util::AVRational::new(25, 1);
    par.bit_rate = case.bit_rate;

    let mut enc = H261Encoder::new().with_gop_size(case.gop);
    enc.open(&par).unwrap();
    let mut dec = H261Decoder::new();
    dec.open(&par).unwrap();
    for i in 0..data.len() / fsz {
        let mut f = frame_from_yuv(&data, case.width, case.height, i * fsz);
        f.pts = i as i64;
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        dec.send_packet(Some(&AVPacket::new(pkt.data()))).unwrap();
        let df = dec.receive_frame().unwrap();
        assert_eq!((df.width, df.height), (case.width as i32, case.height as i32));
    }
}

#[test]
fn h261_encoder_rejects_unsupported_parameters() {
    // Only 176x144 and 352x288 are valid H.261 sizes.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H261);
    par.width = 320;
    par.height = 240;
    par.format = AV_PIX_FMT_YUV420P;
    assert!(H261Encoder::new().open(&par).is_err());

    // Only yuv420p is accepted.
    par.width = 176;
    par.height = 144;
    par.format = AV_PIX_FMT_YUV422P;
    assert!(H261Encoder::new().open(&par).is_err());

    par.format = AV_PIX_FMT_YUV420P;
    assert!(H261Encoder::new().open(&par).is_ok());
}
