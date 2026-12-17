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

/// One decoded frame: (width, height, packed yuv planes as 16-bit samples).
struct Frame {
    width: i32,
    height: i32,
    data: Vec<u16>,
}

/// Bytes per sample for the frame's pixel format (8-bit formats are the
/// planar ones with id 0/4/5).
fn bytes_per_sample(format: i32) -> usize {
    if matches!(format, 0 | 4 | 5) { 1 } else { 2 }
}

fn decode(extradata: &[u8], stream: &[u8], chunk: usize) -> Vec<Frame> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.extradata = extradata.to_vec();
    let mut d = H264Decoder::new();
    d.open(&par).unwrap();
    if chunk == 0 {
        let _ = d.send_packet(Some(&AVPacket::new(stream)));
    } else {
        for part in stream.chunks(chunk) {
            let _ = d.send_packet(Some(&AVPacket::new(part)));
        }
    }
    let _ = d.send_packet(None);
    let mut out = Vec::new();
    while let Ok(f) = d.receive_frame() {
        let w = f.width as usize;
        let h = f.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let bps = bytes_per_sample(f.format);
        let mut data = Vec::new();
        for (p, (pw, ph)) in [(0usize, (w, h)), (1, (cw, ch)), (2, (cw, ch))] {
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                for x in 0..pw {
                    let o = y * ls + x * bps;
                    data.push(if bps == 1 {
                        plane[o] as u16
                    } else {
                        u16::from_le_bytes([plane[o], plane[o + 1]])
                    });
                }
            }
        }
        out.push(Frame { width: f.width, height: f.height, data });
    }
    out
}

/// Decode and compare with the oracle; returns (maxdiff, ndiff) of the
/// first frame that differs. `bps` is the reference's bytes per sample.
fn check(name: &str, extradata_hex: &str, pkt_hex: &str, ref_hex: &str, chunk: usize, bps: usize) -> (i32, usize) {
    let extradata = hex_bytes(extradata_hex);
    let stream = hex_bytes(pkt_hex);
    let reference = hex_bytes(ref_hex);
    let frames = decode(&extradata, &stream, chunk);
    assert!(!frames.is_empty(), "{name}: no frames decoded");
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    let fsize = w * h + 2 * w.div_ceil(2) * h.div_ceil(2);
    assert_eq!(reference.len() % (fsize * bps), 0, "{name}: reference size");
    assert_eq!(frames.len(), reference.len() / (fsize * bps), "{name}: frame count");
    let exp_at = |i: usize, k: usize| -> i32 {
        if bps == 1 {
            reference[i * fsize + k] as i32
        } else {
            let o = (i * fsize + k) * 2;
            u16::from_le_bytes([reference[o], reference[o + 1]]) as i32
        }
    };
    let mut worst = (0i32, 0usize);
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.width as usize, w);
        assert_eq!(f.height as usize, h);
        assert_eq!(f.data.len(), fsize);
        let mut md = 0i32;
        let mut nd = 0usize;
        for k in 0..fsize {
            let d = (f.data[k] as i32 - exp_at(i, k)).abs();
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

// CABAC, B slices and High profile fixtures (h264/ subdirectory).
const CABAC_IP_PKT: &str = include_str!("h264/h264_cabac_ip_pkt.hex");
const CABAC_IP_REF: &str = include_str!("h264/h264_cabac_ip_ref.hex");
const CABAC_B_PKT: &str = include_str!("h264/h264_cabac_b_pkt.hex");
const CABAC_B_REF: &str = include_str!("h264/h264_cabac_b_ref.hex");
const CABAC_B_ODD_PKT: &str = include_str!("h264/h264_cabac_b_odd_pkt.hex");
const CABAC_B_ODD_REF: &str = include_str!("h264/h264_cabac_b_odd_ref.hex");
const CAVLC_B_PKT: &str = include_str!("h264/h264_cavlc_b_pkt.hex");
const CAVLC_B_REF: &str = include_str!("h264/h264_cavlc_b_ref.hex");
const CABAC_B_WEIGHT_PKT: &str = include_str!("h264/h264_cabac_b_weight_pkt.hex");
const CABAC_B_WEIGHT_REF: &str = include_str!("h264/h264_cabac_b_weight_ref.hex");
const HIGH_CABAC_B_PKT: &str = include_str!("h264/h264_high_cabac_b_pkt.hex");
const HIGH_CABAC_B_REF: &str = include_str!("h264/h264_high_cabac_b_ref.hex");
const HIGH_CABAC_IP_PKT: &str = include_str!("h264/h264_high_cabac_ip_pkt.hex");
const HIGH_CABAC_IP_REF: &str = include_str!("h264/h264_high_cabac_ip_ref.hex");
const HIGH_CABAC_I_PKT: &str = include_str!("h264/h264_high_cabac_i_pkt.hex");
const HIGH_CABAC_I_REF: &str = include_str!("h264/h264_high_cabac_i_ref.hex");
const CABAC_I_HIGHQP_PKT: &str = include_str!("h264/h264_cabac_i_highqp_pkt.hex");
const CABAC_I_HIGHQP_REF: &str = include_str!("h264/h264_cabac_i_highqp_ref.hex");
// Temporal direct, 320x192 multi-reference B, and 10-bit fixtures.
const TEMPORAL_B_PKT: &str = include_str!("h264/h264_temporal_b_pkt.hex");
const TEMPORAL_B_REF: &str = include_str!("h264/h264_temporal_b_ref.hex");
const BIGREF_B_PKT: &str = include_str!("h264/h264_bigref_b_pkt.hex");
const BIGREF_B_REF: &str = include_str!("h264/h264_bigref_b_ref.hex");
const HI10_B_PKT: &str = include_str!("h264/h264_hi10_b_pkt.hex");
const HI10_B_REF: &str = include_str!("h264/h264_hi10_b_ref.hex");

/// Baseline profile, I-only slice with the deblocking filter enabled.
#[test]
fn baseline_i_only_deblock_on() {
    let (md, nd) = check("baseline_i", "", BASELINE_I_PKT, BASELINE_I_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "baseline I-only must be pixel exact");
}

/// Baseline I/P with the deblocking filter disabled in the slice header
/// (multi-reference, 5 frames).
#[test]
fn baseline_ip_no_deblock() {
    let (md, nd) = check("baseline_ip", "", BASELINE_IP_PKT, BASELINE_IP_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "baseline I/P must be pixel exact");
}

/// P macroblocks using 16x16/16x8/8x16/8x8 and sub-8x8 partitions.
#[test]
fn sub_mb_partitions_4mv() {
    let (md, nd) = check("mv4", "", MV4_PKT, MV4_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "sub-partition stream must be pixel exact");
}

/// Non-multiple-of-16 picture (62x46) exercising SPS frame cropping.
#[test]
fn odd_62x46_crop() {
    let (md, nd) = check("odd", "", ODD_PKT, ODD_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "cropped picture must be pixel exact");
}

/// AVCC extradata (`avcC`) with 4-byte length-prefixed NAL units.
#[test]
fn avcc_extradata() {
    let (md, nd) = check("avcc", AVCC_EXTRADATA, AVCC_PKT, AVCC_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "AVCC stream must be pixel exact");
}

/// Feeding the stream 37 bytes at a time (NAL units span packets).
#[test]
fn packetized_37_byte_feeding() {
    let (md, nd) = check("37byte", "", BASELINE_IP_PKT, BASELINE_IP_REF, 37, 1);
    assert_eq!((md, nd), (0, 0), "chunked feeding must be pixel exact");
}

/// Truncated and corrupted input must never panic.
#[test]
fn truncated_and_garbage_never_panics() {
    for pk in [CABAC_B_PKT, CABAC_IP_PKT, HIGH_CABAC_B_PKT] {
        let st = hex_bytes(pk);
        for cut in [1usize, 2, 4, 7, 11, 19, 31, 47, 64, 100, 160, 256, 400, 700, 1000] {
            if cut >= st.len() {
                break;
            }
            let _ = decode(&[], &st[..cut], 0);
            let _ = decode(&[], &st[..cut], 13);
        }
        let mut bad = st.clone();
        for i in (0..bad.len()).step_by(53) {
            bad[i] ^= 0x5A;
        }
        let _ = decode(&[], &bad, 0);
        let _ = decode(&[], &bad, 9);
    }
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
    let (md, nd) = check("deblock_ip", "", DEBLOCK_IP_PKT, DEBLOCK_IP_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "deblocked I/P stream must be pixel exact");
}

/// Deblocked I/P with four reference frames: exercises the reference-index
/// comparison (`check_mv`) between neighbouring macroblocks.
#[test]
fn deblock_inter_multi_ref() {
    let (md, nd) = check("deblock_pref", "", DEBLOCK_PREF_PKT, DEBLOCK_PREF_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "multi-reference deblocked stream must be pixel exact");
}

/// Deblocked I/P at 62x46 (SPS cropping with odd MB edges).
#[test]
fn deblock_inter_odd_62x46() {
    let (md, nd) = check("deblock_podd", "", DEBLOCK_PODD_PKT, DEBLOCK_PODD_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "cropped deblocked stream must be pixel exact");
}

/// Main profile, CABAC, I/P slices (no B frames).
#[test]
fn cabac_ip() {
    let (md, nd) = check("cabac_ip", "", CABAC_IP_PKT, CABAC_IP_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "CABAC I/P must be pixel exact");
}

/// Main profile, CABAC, B frames (bframes=3, ref=3).
#[test]
fn cabac_b_frames() {
    let (md, nd) = check("cabac_b", "", CABAC_B_PKT, CABAC_B_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "CABAC B frames must be pixel exact");
}

/// Main profile, CABAC, B frames at 66x50 (SPS cropping).
#[test]
fn cabac_b_frames_odd_66x50() {
    let (md, nd) = check("cabac_b_odd", "", CABAC_B_ODD_PKT, CABAC_B_ODD_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "cropped CABAC B frames must be pixel exact");
}

/// Main profile, CAVLC, B frames (B macroblock parsing without CABAC).
#[test]
fn cavlc_b_frames() {
    let (md, nd) = check("cavlc_b", "", CAVLC_B_PKT, CAVLC_B_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "CAVLC B frames must be pixel exact");
}

/// Main profile, CABAC, B frames with weighted prediction.
#[test]
fn cabac_b_weighted() {
    let (md, nd) = check("cabac_b_weight", "", CABAC_B_WEIGHT_PKT, CABAC_B_WEIGHT_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "weighted CABAC B frames must be pixel exact");
}

/// High profile, CABAC, B frames with the 8x8 transform.
#[test]
fn high_cabac_b() {
    let (md, nd) = check("high_cabac_b", "", HIGH_CABAC_B_PKT, HIGH_CABAC_B_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "High profile CABAC B frames must be pixel exact");
}

/// High profile, CABAC, I/P with inter 8x8 DCT blocks.
#[test]
fn high_cabac_ip() {
    let (md, nd) = check("high_cabac_ip", "", HIGH_CABAC_IP_PKT, HIGH_CABAC_IP_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "High profile inter 8x8 DCT must be pixel exact");
}

/// High profile, CABAC, all-intra with I8x8 8x8 DCT blocks.
#[test]
fn high_cabac_i_8x8dct() {
    let (md, nd) = check("high_cabac_i", "", HIGH_CABAC_I_PKT, HIGH_CABAC_I_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "High profile I8x8 8x8 DCT must be pixel exact");
}

/// CABAC at QP 42: coefficient level escapes (prefix/suffix bypass path).
#[test]
fn cabac_high_qp_escapes() {
    let (md, nd) = check("cabac_i_highqp", "", CABAC_I_HIGHQP_PKT, CABAC_I_HIGHQP_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "high-QP CABAC escapes must be pixel exact");
}

/// B frames with temporal direct prediction (bframes=3): the colocated
/// reference mapping must use the per-list reference POCs.
#[test]
fn temporal_direct_b_frames() {
    let (md, nd) = check("temporal_b", "", TEMPORAL_B_PKT, TEMPORAL_B_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "temporal direct B frames must be pixel exact");
}

/// 320x192 multi-reference B stream: the neighbour MVD/ref caches of a
/// directed sub-block must be stored even when the block does not use that
/// list (otherwise later blocks read stale values).
#[test]
fn multi_ref_b_320x192() {
    let (md, nd) = check("bigref_b", "", BIGREF_B_PKT, BIGREF_B_REF, 0, 1);
    assert_eq!((md, nd), (0, 0), "multi-reference B stream must be pixel exact");
}

/// High 10 profile, 10-bit 4:2:0, CABAC with B frames: the whole pixel
/// pipeline (IDCT, prediction, MC, deblock, weighted prediction) must run at
/// the SPS bit depth.
#[test]
fn high10_bit_cabac_b() {
    let (md, nd) = check("hi10_b", "", HI10_B_PKT, HI10_B_REF, 0, 2);
    assert_eq!((md, nd), (0, 0), "10-bit CABAC B frames must be pixel exact");
}
