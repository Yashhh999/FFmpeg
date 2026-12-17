//! CAVS oracle test against the system FFmpeg 9.1 decoder.
//!
//! Source: FATE sample `cavs/cavs.mpg` (720x576, JiZhun profile), the only
//! CAVS sample used by the upstream FATE suite (`fate-cavs`). The elementary
//! stream was demuxed with `ffmpeg -i cavs.mpg -map 0:v -c copy -f cavsvideo`
//! and split into packets by the CAVS parser.
//!
//! Assets under `tests/cavs/`:
//! * `cavs_pkts.bin` - the first five packets (38721 bytes:
//!   sequence header + I, P, B, B, P pictures).
//! * `cavs_ref.yuv` - the first four display-order frames produced by
//!   `ffmpeg -f cavsvideo -i cavs.es -f rawvideo -pix_fmt yuv420p`
//!   (4 x 720x576 yuv420p).
//!
//! The complete sample (171 packets, 170 output frames) was validated
//! pixel-exactly against the same oracle during development; only a prefix
//! is embedded here to keep the repository small.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_CAVS, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Parser};
use rustmpeg_codecs_video::cavs::{CavsDecoder, CavsParser};
use rustmpeg_util::AVPacket;

const W: usize = 720;
const H: usize = 576;
/// Packet sizes of the embedded elementary-stream prefix.
const PKT_SIZES: [usize; 5] = [10820, 9955, 1583, 1273, 15090];

fn packets() -> &'static [u8] {
    include_bytes!("cavs/cavs_pkts.bin")
}

fn reference() -> &'static [u8] {
    include_bytes!("cavs/cavs_ref.yuv")
}

fn open() -> CavsDecoder {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_CAVS);
    let mut d = CavsDecoder::new();
    d.open(&par).unwrap();
    d
}

/// Pack a decoded frame into tightly packed yuv420p like the oracle dump.
fn frame_yuv(f: &rustmpeg_util::AVFrame) -> Vec<u8> {
    let mut out = Vec::with_capacity(W * H * 3 / 2);
    for p in 0..3 {
        let (pw, ph) = if p == 0 { (W, H) } else { (W / 2, H / 2) };
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        assert!(!plane.is_empty(), "plane {p} missing");
        for y in 0..ph {
            out.extend_from_slice(&plane[y * ls..y * ls + pw]);
        }
    }
    out
}

#[test]
fn cavs_fate_prefix_pixel_exact() {
    let blob = packets();
    let refyuv = reference();
    let frame_size = W * H * 3 / 2;
    assert_eq!(refyuv.len(), 4 * frame_size);

    let mut d = open();
    let mut frames = Vec::new();
    let mut pos = 0usize;
    for &sz in PKT_SIZES.iter() {
        let pkt = AVPacket::new(&blob[pos..pos + sz]);
        pos += sz;
        d.send_packet(Some(&pkt)).unwrap();
        while let Ok(f) = d.receive_frame() {
            frames.push(f);
        }
    }
    assert_eq!(pos, blob.len());
    assert_eq!(frames.len(), 4, "I, B, B, P display-order frames");

    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.width, W as i32);
        assert_eq!(f.height, H as i32);
        let got = frame_yuv(f);
        let want = &refyuv[i * frame_size..(i + 1) * frame_size];
        assert_eq!(got.len(), want.len());
        if got != want {
            let first = got.iter().zip(want.iter()).position(|(a, b)| a != b);
            let ndiff = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
            panic!("frame {i} mismatch: first={first:?} ndiff={ndiff}");
        }
    }

    // Flushing emits exactly the delayed picture held in the DPB.
    d.send_packet(None).unwrap();
    let extra = d.receive_frame().expect("delayed frame after flush");
    assert_eq!(extra.width, W as i32);
    assert!(d.receive_frame().is_err(), "flush must drain to EOF");
}

/// Every truncation of the embedded stream must decode (or fail) without
/// panicking.
#[test]
fn cavs_truncation_never_panics() {
    let blob = packets();
    let mut lens: Vec<usize> = (0..=300.min(blob.len())).collect();
    lens.extend((301..blob.len()).step_by(911));
    lens.push(blob.len());
    for len in lens {
        let mut d = open();
        let _ = d.send_packet(Some(&AVPacket::new(&blob[..len])));
        let _ = d.receive_frame();
        let _ = d.send_packet(None);
        let _ = d.receive_frame();
    }
}

/// Random garbage (with occasional CAVS start codes and a valid-looking
/// sequence header for the embedded dimensions) must never panic.
#[test]
fn cavs_garbage_never_panics() {
    let mut state = 0x1234_5678u32;
    let mut rnd = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state
    };
    for case in 0..64 {
        let n = 64 + (rnd() as usize % 2048);
        let mut buf = Vec::with_capacity(n + 32);
        if case % 2 == 0 {
            // start code + sequence header claiming 32x32 (JiZhun profile)
            buf.extend_from_slice(&[0, 0, 1, 0xB0, 0x20, 0x00, 0x01, 0x00, 0x02, 0x00]);
            buf.extend_from_slice(&[0u8; 10]);
        }
        for _ in 0..n {
            buf.push(rnd() as u8);
        }
        // sprinkle picture start codes
        buf.extend_from_slice(&[0, 0, 1, 0xB3]);
        buf.extend_from_slice(&[0, 0, 1, 0xB6]);
        for _ in 0..32 {
            buf.push(rnd() as u8);
        }
        let mut d = open();
        let _ = d.send_packet(Some(&AVPacket::new(&buf)));
        let _ = d.receive_frame();
        let _ = d.send_packet(None);
        let _ = d.receive_frame();
    }
}

/// The CAVS parser must recover exactly the packet boundaries produced by
/// the FFmpeg `cavsvideo` demuxer for the embedded stream prefix.
#[test]
fn cavs_parser_recovers_packets() {
    let blob = packets();
    let mut p = CavsParser::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut feed = |p: &mut CavsParser, data: &[u8], sizes: &mut Vec<usize>| {
        let mut rest = data;
        loop {
            let (consumed, pkt) = p.parse(rest).unwrap();
            if let Some(pk) = pkt {
                sizes.push(pk.size());
            }
            if consumed == 0 || consumed >= rest.len() {
                break;
            }
            rest = &rest[consumed..];
        }
    };
    for chunk in blob.chunks(777) {
        feed(&mut p, chunk, &mut sizes);
    }
    // flush the buffered tail
    loop {
        let (consumed, pkt) = p.parse(&[]).unwrap();
        if let Some(pk) = pkt {
            sizes.push(pk.size());
        }
        if consumed == 0 {
            break;
        }
    }
    assert_eq!(sizes, PKT_SIZES.to_vec());
}
