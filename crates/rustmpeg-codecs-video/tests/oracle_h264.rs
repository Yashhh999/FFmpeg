//! H.264 oracle tests.
//!
//! Every fixture was produced with the system FFmpeg 9.1 (libx264 encoder)
//! and the reference frames were decoded by the same FFmpeg with
//! `-cpuflags 0` (the pure C decoder) to `yuv420p`. Streams and reference
//! planes are embedded as hex so the test is standalone.
//!
//! Covered: baseline I-only with deblocking, baseline I/P without
//! deblocking (multi reference), baseline I/P with deblocking, sub-8x8 P
//! partitions (4MV), odd 62x46 cropping, AVCC extradata with length-prefixed
//! NAL units, 37-byte packetized feeding, and truncation robustness.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::AVPacket;

#[path = "../src/h264.rs"]
mod h264;

use h264::H264Decoder;

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// One decoded frame: (width, height, packed yuv420p planes).
struct Frame {
    width: i32,
    height: i32,
    data: Vec<u8>,
}

fn decode(extradata: &[u8], stream: &[u8], chunk: usize) -> Vec<Frame> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = extradata.to_vec();
    let mut d = H264Decoder::new();
    d.open(&par).unwrap();
    if chunk == 0 {
        d.send_packet(Some(&AVPacket::new(stream))).unwrap();
    } else {
        for part in stream.chunks(chunk) {
            d.send_packet(Some(&AVPacket::new(part))).unwrap();
        }
    }
    d.send_packet(None).unwrap();
    let mut out = Vec::new();
    while let Ok(f) = d.receive_frame() {
        let w = f.width as usize;
        let h = f.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut data = Vec::new();
        for (p, (pw, ph)) in [(0usize, (w, h)), (1, (cw, ch)), (2, (cw, ch))] {
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                data.extend_from_slice(&plane[y * ls..y * ls + pw]);
            }
        }
        out.push(Frame { width: f.width, height: f.height, data });
    }
    out
}

/// Decode and compare with the oracle; returns (maxdiff, ndiff) of the
/// first frame that differs.
fn check(name: &str, extradata_hex: &str, pkt_hex: &str, ref_hex: &str, chunk: usize) -> (i32, usize) {
    let extradata = hex_bytes(extradata_hex);
    let stream = hex_bytes(pkt_hex);
    let reference = hex_bytes(ref_hex);
    let frames = decode(&extradata, &stream, chunk);
    assert!(!frames.is_empty(), "{name}: no frames decoded");
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    let fsize = w * h + 2 * w.div_ceil(2) * h.div_ceil(2);
    assert_eq!(reference.len() % fsize, 0, "{name}: reference size");
    assert_eq!(frames.len(), reference.len() / fsize, "{name}: frame count");
    let mut worst = (0i32, 0usize);
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.width as usize, w);
        assert_eq!(f.height as usize, h);
        let exp = &reference[i * fsize..(i + 1) * fsize];
        assert_eq!(f.data.len(), fsize);
        let mut md = 0i32;
        let mut nd = 0usize;
        for k in 0..fsize {
            let d = (f.data[k] as i32 - exp[k] as i32).abs();
            if d > 0 {
                nd += 1;
            }
            md = md.max(d);
        }
        if md > worst.0 {
            worst = (md, nd);
        }
    }
    worst
}

const BASELINE_I_PKT: &str = include_str!("h264_baseline_i_pkt.hex");
const BASELINE_I_REF: &str = include_str!("h264_baseline_i_ref.hex");
const BASELINE_IP_PKT: &str = include_str!("h264_baseline_ip_pkt.hex");
const BASELINE_IP_REF: &str = include_str!("h264_baseline_ip_ref.hex");
const MV4_PKT: &str = include_str!("h264_mv4_pkt.hex");
const MV4_REF: &str = include_str!("h264_mv4_ref.hex");
const ODD_PKT: &str = include_str!("h264_odd_pkt.hex");
const ODD_REF: &str = include_str!("h264_odd_ref.hex");
const AVCC_PKT: &str = include_str!("h264_avcc_pkt.hex");
const AVCC_REF: &str = include_str!("h264_avcc_ref.hex");
const AVCC_EXTRADATA: &str = include_str!("h264_avcc_extradata.hex");
const DEBLOCK_IP_PKT: &str = include_str!("h264_deblock_ip_pkt.hex");
const DEBLOCK_IP_REF: &str = include_str!("h264_deblock_ip_ref.hex");
const DEBLOCK_PREF_PKT: &str = include_str!("h264_deblock_pref_pkt.hex");
const DEBLOCK_PREF_REF: &str = include_str!("h264_deblock_pref_ref.hex");
const DEBLOCK_PODD_PKT: &str = include_str!("h264_deblock_podd_pkt.hex");
const DEBLOCK_PODD_REF: &str = include_str!("h264_deblock_podd_ref.hex");

/// Baseline profile, I-only slice with the deblocking filter enabled.
#[test]
fn baseline_i_only_deblock_on() {
    let (md, nd) = check("baseline_i", "", BASELINE_I_PKT, BASELINE_I_REF, 0);
    assert_eq!((md, nd), (0, 0), "baseline I-only must be pixel exact");
}

/// Baseline I/P with the deblocking filter disabled in the slice header
/// (multi-reference, 5 frames).
#[test]
fn baseline_ip_no_deblock() {
    let (md, nd) = check("baseline_ip", "", BASELINE_IP_PKT, BASELINE_IP_REF, 0);
    assert_eq!((md, nd), (0, 0), "baseline I/P must be pixel exact");
}

/// P macroblocks using 16x16/16x8/8x16/8x8 and sub-8x8 partitions.
#[test]
fn sub_mb_partitions_4mv() {
    let (md, nd) = check("mv4", "", MV4_PKT, MV4_REF, 0);
    assert_eq!((md, nd), (0, 0), "sub-partition stream must be pixel exact");
}

/// Non-multiple-of-16 picture (62x46) exercising SPS frame cropping.
#[test]
fn odd_62x46_crop() {
    let (md, nd) = check("odd", "", ODD_PKT, ODD_REF, 0);
    assert_eq!((md, nd), (0, 0), "cropped picture must be pixel exact");
}

/// AVCC extradata (`avcC`) with 4-byte length-prefixed NAL units.
#[test]
fn avcc_extradata() {
    let (md, nd) = check("avcc", AVCC_EXTRADATA, AVCC_PKT, AVCC_REF, 0);
    assert_eq!((md, nd), (0, 0), "AVCC stream must be pixel exact");
}

/// Feeding the stream 37 bytes at a time (NAL units span packets).
#[test]
fn packetized_37_byte_feeding() {
    let (md, nd) = check("37byte", "", BASELINE_IP_PKT, BASELINE_IP_REF, 37);
    assert_eq!((md, nd), (0, 0), "chunked feeding must be pixel exact");
}

/// Truncated and corrupted input must never panic.
#[test]
fn truncated_and_garbage_never_panics() {
    let stream = hex_bytes(BASELINE_IP_PKT);
    for cut in [1usize, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597] {
        if cut >= stream.len() {
            break;
        }
        let _ = decode(&[], &stream[..cut], 0);
        let _ = decode(&[], &stream[..cut], 7);
    }
    // Corrupted bytes sprinkled through the stream.
    let mut bad = stream.clone();
    for i in (0..bad.len()).step_by(97) {
        bad[i] ^= 0xA5;
    }
    let _ = decode(&[], &bad, 0);
    let _ = decode(&[], &bad, 11);
}

/// Baseline I/P with deblocking enabled: the inter MVs/references and the
/// intra/inter bS decisions of the loop filter must match the C decoder.
#[test]
fn deblock_inter_pictures() {
    let (md, nd) = check("deblock_ip", "", DEBLOCK_IP_PKT, DEBLOCK_IP_REF, 0);
    assert_eq!((md, nd), (0, 0), "deblocked I/P stream must be pixel exact");
}

/// Deblocked I/P with four reference frames: exercises the reference-index
/// comparison (`check_mv`) between neighbouring macroblocks.
#[test]
fn deblock_inter_multi_ref() {
    let (md, nd) = check("deblock_pref", "", DEBLOCK_PREF_PKT, DEBLOCK_PREF_REF, 0);
    assert_eq!((md, nd), (0, 0), "multi-reference deblocked stream must be pixel exact");
}

/// Deblocked I/P at 62x46 (SPS cropping with odd MB edges).
#[test]
fn deblock_inter_odd_62x46() {
    let (md, nd) = check("deblock_podd", "", DEBLOCK_PODD_PKT, DEBLOCK_PODD_REF, 0);
    assert_eq!((md, nd), (0, 0), "cropped deblocked stream must be pixel exact");
}
