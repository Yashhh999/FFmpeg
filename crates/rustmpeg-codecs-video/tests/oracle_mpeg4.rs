//! MPEG-4 Part 2 oracle test: oracle-encoded testsrc (64x48) vs oracle decode.
//!
//! `mpeg4.rs` is not registered in the crate's `lib.rs` (this wave's
//! instructions forbid editing `lib.rs`), so the module is compiled in by
//! path here. Once it is registered, `use rustmpeg_codecs_video::mpeg4::...`
//! works the same way.

#[path = "../src/mpeg4.rs"]
mod mpeg4;

use mpeg4::Mpeg4Decoder;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG4};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_util::{AVPacket, AVERROR_EOF};

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn decode_fixture(w: usize, h: usize, pkts_hex: &str, ref_hex: &str, maxdiff_expected: i32) {
    let fsize = w * h * 3 / 2;
    let want_raw = hex_bytes(ref_hex.trim());
    assert_eq!(want_raw.len() % fsize, 0);
    let nframes = want_raw.len() / fsize;
    let pkts: Vec<Vec<u8>> = pkts_hex
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| hex_bytes(l.trim()))
        .collect();
    assert_eq!(pkts.len(), nframes);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG4);
    par.width = w as i32;
    par.height = h as i32;
    let mut d = Mpeg4Decoder::new();
    d.open(&par).unwrap();

    let mut ours_raw: Vec<u8> = Vec::new();
    for pkt in &pkts {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        loop {
            match d.receive_frame() {
                Ok(f) => {
                    for p in 0..3 {
                        let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
                        let ls = f.linesize[p] as usize;
                        let plane = f.plane(p);
                        for y in 0..ph {
                            ours_raw.extend_from_slice(&plane[y * ls..y * ls + pw]);
                        }
                    }
                }
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("decode error {e}"),
            }
        }
    }
    d.send_packet(None).unwrap();
    loop {
        match d.receive_frame() {
            Ok(f) => {
                for p in 0..3 {
                    let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
                    let ls = f.linesize[p] as usize;
                    let plane = f.plane(p);
                    for y in 0..ph {
                        ours_raw.extend_from_slice(&plane[y * ls..y * ls + pw]);
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }

    assert_eq!(ours_raw.len(), want_raw.len());
    let mut maxdiff = 0i32;
    let mut ndiff = 0usize;
    let mut first_bad = None;
    for i in 0..want_raw.len() {
        let dd = (ours_raw[i] as i32 - want_raw[i] as i32).abs();
        if dd > maxdiff {
            maxdiff = dd;
        }
        if dd != 0 {
            ndiff += 1;
            if first_bad.is_none() {
                first_bad = Some((i, ours_raw[i], want_raw[i]));
            }
        }
    }
    eprintln!("mpeg4: maxdiff={maxdiff} ndiff={ndiff} first_bad={first_bad:?}");
    assert!(
        maxdiff <= maxdiff_expected,
        "maxdiff {maxdiff} > {maxdiff_expected}"
    );
}

#[test]
fn mpeg4_oracle_simple() {
    decode_fixture(
        64,
        48,
        include_str!("mpeg4_pkts.hex"),
        include_str!("mpeg4_ref.hex"),
        0,
    );
}

#[test]
fn mpeg4_oracle_bframes() {
    decode_fixture(
        64,
        48,
        include_str!("mpeg4_bf_pkts.hex"),
        include_str!("mpeg4_bf_ref.hex"),
        0,
    );
}

/// MPEG-2 style quantization + 4MV + B-frames.
#[test]
fn mpeg4_oracle_mpeg_quant_4mv_bframes() {
    decode_fixture(
        64,
        48,
        include_str!("mpeg4_mq_pkts.hex"),
        include_str!("mpeg4_mq_ref.hex"),
        0,
    );
}

/// Video packet resync markers (`-ps 100`): exercises the resync header,
/// `ff_mpeg4_clean_buffers` and the slice restart path.
#[test]
fn mpeg4_oracle_video_packets() {
    decode_fixture(
        64,
        48,
        include_str!("mpeg4_rs_pkts.hex"),
        include_str!("mpeg4_rs_ref.hex"),
        0,
    );
}
