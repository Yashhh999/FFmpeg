//! Batch 19 oracle tests: ACELP pitch-delay/gain decoding
//! (`acelp_pitch_delay.c`) and MLZ dictionary decompression (`mlz.c`).
//!
//! Both entries are codec *components* (CELP speech decoders; DTS-HD XLL),
//! not standalone FFmpeg codecs, so the oracle is the real upstream C file
//! compiled with gcc (x86-64, `-O2`) and linked against the same shipped
//! helpers (`ff_log2_q15` with the default `tab_log2`, `scalarproduct_int16_c`,
//! `ff_scalarproduct_float_c`). The embedded goldens under
//! `tests/acelp_pitch_delay/` and `tests/mlz/` are that harness's exact output:
//! every printed value must match bit for bit (floats compared by bit
//! pattern).
//!
//! For `mlz` the golden input streams are a hand-written stream, 400 random
//! bit-noise buffers and 120 structured streams emitted as valid MLZ codes
//! (literals, dictionary repeats, FLUSH/FREEZE, dictionary growth), so the
//! dictionary-copy paths are covered as well.
//!
//! Truncation/garbage-input tests follow each goldens test.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TAK;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::tak::TakDecoder;
use rustmpeg_codecs_audio::tak_parser::TakParser;
use rustmpeg_util::AVPacket;
use rustmpeg_codecs_audio::acelp_pitch_delay as apd;
use rustmpeg_codecs_audio::mlz::Mlz;

/* ------------------------------- helpers -------------------------------- */

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// `fnv()` from the C harness: FNV-1a over the 4 LE bytes of an int32.
fn fnv_i32(mut h: u32, v: i32) -> u32 {
    let u = v as u32;
    for i in 0..4 {
        h ^= (u >> (8 * i)) & 0xff;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// FNV-1a over a byte slice (matches the C harness).
fn fnv_bytes(mut h: u32, p: &[u8]) -> u32 {
    for &b in p {
        h ^= u32::from(b);
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/* --------------------------- ACELP pitch delay --------------------------- */

fn acelp_hash_pitch_lag() -> u32 {
    let mut h = 2_166_136_261u32;
    for resolution in [4, 5, 6, 8] {
        for subframe in 0..4 {
            for third_as_first in [false, true] {
                for pitch_index in 0..=511 {
                    for prev_lag_int in 0..=160 {
                        let (li, lf) = apd::decode_pitch_lag(
                            pitch_index,
                            prev_lag_int,
                            subframe,
                            third_as_first,
                            resolution,
                        );
                        h = fnv_i32(h, li);
                        h = fnv_i32(h, lf);
                    }
                }
            }
        }
    }
    h
}

fn acelp_hash_delay_helpers() -> u32 {
    let mut h = 2_166_136_261u32;
    for a in 0..=255 {
        h = fnv_i32(h, apd::decode_8bit_to_1st_delay3(a));
    }
    for a in 0..=63 {
        for m in 0..=200 {
            h = fnv_i32(h, apd::decode_5_6_bit_to_2nd_delay3(a, m));
        }
    }
    for a in 0..=15 {
        for m in 0..=200 {
            h = fnv_i32(h, apd::decode_4bit_to_2nd_delay3(a, m));
        }
    }
    for a in 0..=511 {
        h = fnv_i32(h, apd::decode_9bit_to_1st_delay6(a));
    }
    for a in 0..=63 {
        for m in 0..=200 {
            h = fnv_i32(h, apd::decode_6bit_to_2nd_delay6(a, m));
        }
    }
    h
}

#[test]
fn acelp_pitch_delay_matches_upstream_c() {
    let text = include_str!("acelp_pitch_delay/goldens.txt");
    let mut seen = 0usize;
    for line in text.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.is_empty() {
            continue;
        }
        match t[0] {
            "PITCHLAGHASH" => {
                let want = u32::from_str_radix(t[1], 16).unwrap();
                assert_eq!(acelp_hash_pitch_lag(), want, "pitch lag exhaustive hash");
                seen += 1;
            }
            "DELAYHASH" => {
                let want = u32::from_str_radix(t[1], 16).unwrap();
                assert_eq!(
                    acelp_hash_delay_helpers(),
                    want,
                    "delay helper exhaustive hash"
                );
                seen += 1;
            }
            "UPG" => {
                let order: i32 = t[1].parse().unwrap();
                let erasure: i32 = t[2].parse().unwrap();
                let gain: i32 = t[3].parse().unwrap();
                let mut q = [0i16; 4];
                for i in 0..4 {
                    q[i] = t[4 + i].parse().unwrap();
                }
                assert_eq!(t[8], "->");
                apd::update_past_gain(&mut q, gain, order, erasure != 0);
                for i in 0..4 {
                    let want: i16 = t[9 + i].parse().unwrap();
                    assert_eq!(q[i], want, "update_past_gain order={order} gain={gain} [{i}]");
                }
                seen += 1;
            }
            "DGC" => {
                let gain: i32 = t[1].parse().unwrap();
                let mr_energy: i32 = t[2].parse().unwrap();
                let size: usize = t[3].parse().unwrap();
                let mut q = [0i16; 4];
                for i in 0..4 {
                    q[i] = t[4 + i].parse().unwrap();
                }
                let mut pred = [0i16; 4];
                for i in 0..4 {
                    pred[i] = t[8 + i].parse().unwrap();
                }
                let mut fc = vec![0i16; size];
                for i in 0..size {
                    fc[i] = t[12 + i].parse().unwrap();
                }
                assert_eq!(t[12 + size], "->");
                let want: i16 = t[13 + size].parse().unwrap();
                let got = apd::decode_gain_code(gain, &fc, mr_energy, &q, &pred, size, 4);
                assert_eq!(got, want, "decode_gain_code gain={gain} mr={mr_energy}");
                seen += 1;
            }
            "AMR" => {
                let fgf = f32::from_bits(u32::from_str_radix(t[1], 16).unwrap());
                let fme = f32::from_bits(u32::from_str_radix(t[2], 16).unwrap());
                let em = f32::from_bits(u32::from_str_radix(t[3], 16).unwrap());
                let mut pe = [0f32; 4];
                let mut pt = [0f32; 4];
                for i in 0..4 {
                    pe[i] = f32::from_bits(u32::from_str_radix(t[4 + i], 16).unwrap());
                    pt[i] = f32::from_bits(u32::from_str_radix(t[8 + i], 16).unwrap());
                }
                assert_eq!(t[12], "->");
                let want = f32::from_bits(u32::from_str_radix(t[13], 16).unwrap());
                let got = apd::amr_set_fixed_gain(fgf, fme, &mut pe, em, &pt);
                assert_eq!(got.to_bits(), want.to_bits(), "amr_set_fixed_gain value");
                for i in 0..4 {
                    let want = f32::from_bits(u32::from_str_radix(t[14 + i], 16).unwrap());
                    assert_eq!(pe[i].to_bits(), want.to_bits(), "amr prediction_error[{i}]");
                }
                seen += 1;
            }
            other => panic!("unknown golden line {other}"),
        }
    }
    assert_eq!(seen, 370, "golden lines consumed");
}

#[test]
fn acelp_pitch_delay_never_panics() {
    // Extreme pitch lag inputs.
    for &pi in &[i32::MIN, -1, 0, 1, 196, 197, 255, 256, 511, 1 << 20, i32::MAX] {
        for &prev in &[i32::MIN, -1000, -1, 0, 20, 143, 1000, i32::MAX] {
            for subframe in [-1, 0, 1, 2, 3, 4, i32::MAX] {
                for resolution in [0, 4, 5, 6, 8, -1, i32::MAX] {
                    let _ = apd::decode_pitch_lag(pi, prev, subframe, true, resolution);
                }
            }
        }
    }
    let _ = apd::decode_pitch_lag(i32::MIN, i32::MAX, 0, false, 4);

    // Gain decoding with degenerate vectors.
    let q = [i16::MIN, i16::MAX, -1, 1];
    let pred = [i16::MIN, i16::MAX, 0, 0];
    let _ = apd::decode_gain_code(0, &[], 0, &q, &pred, 0, 4);
    for size in [0usize, 1, 2, 40, 79] {
        let fc = vec![100i16; size];
        let _ = apd::decode_gain_code(i32::MAX, &fc, i32::MAX, &q, &pred, size, 4);
        let _ = apd::decode_gain_code(i32::MIN, &fc, i32::MIN, &q, &pred, size, 4);
        let _ = apd::decode_gain_code_bitexact(i32::MAX, &fc, i32::MAX, &q, &pred, size, 4);
        let _ = apd::decode_gain_code_bitexact(i32::MIN, &fc, i32::MIN, &q, &pred, size, 4);
    }
    // ma_pred_order larger than the coefficient slice.
    let fc = vec![1i16; 8];
    let _ = apd::decode_gain_code(1, &fc, 1, &q, &[], 8, 1000);

    // Past-gain update with extreme orders.
    for order in [-1, 0, 1, 2, 3, 30] {
        let mut q = [i16::MIN, i16::MAX, 0, -1];
        apd::update_past_gain(&mut q, i32::MAX, order, false);
        apd::update_past_gain(&mut q, i32::MIN, order, true);
        apd::update_past_gain_bitexact(&mut q, i32::MAX, order, false);
    }

    // Float gain with non-finite inputs.
    let mut pe = [f32::NAN, f32::INFINITY, -0.0, 1.0];
    let pt = [1.0f32, -1.0, 0.5, 0.0];
    let _ = apd::amr_set_fixed_gain(f32::NAN, f32::INFINITY, &mut pe, f32::NEG_INFINITY, &pt);
    let _ = apd::amr_set_fixed_gain(0.0, 0.0, &mut pe, 0.0, &pt);
}

/* ----------------------------------- MLZ --------------------------------- */

fn run_mlz(data: &[u8], out_size: usize) -> (usize, Vec<u8>) {
    let mut m = Mlz::new();
    m.flush_dict();
    let mut gb = GetBitContext::init_get_bits(data);
    let mut out = vec![0xAAu8; 2048];
    let ret = m.decompression(&mut gb, out_size, &mut out);
    (ret, out)
}

#[test]
fn mlz_matches_upstream_c() {
    let text = include_str!("mlz/goldens.txt");
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    let mut cases = 0usize;
    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("FIXED ") {
            let mut it = rest.split_whitespace();
            let want_ret: usize = it.next().unwrap().parse().unwrap();
            let want_hash =
                u32::from_str_radix(it.next().unwrap(), 16).unwrap();
            // The hand-written stream from the C harness.
            let data: [u8; 48] = [
                0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c,
                0xff, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa,
                0x0f, 0x1e, 0x2d, 0x3c, 0x4b, 0x5a, 0x69, 0x78, 0x87, 0x96, 0xa5, 0xb4,
                0xc3, 0xd2, 0xe1, 0xf0, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0,
            ];
            let (ret, out) = run_mlz(&data, 700);
            assert_eq!(ret, want_ret, "fixed case return");
            assert_eq!(fnv_bytes(2_166_136_261, &out[..ret]), want_hash, "fixed hash");
            i += 1;
            while i < lines.len() {
                if let Some(bytes) = lines[i].strip_prefix("FIXEDBYTE ") {
                    let mut it = bytes.split_whitespace();
                    let idx: usize = it.next().unwrap().parse().unwrap();
                    let val: u8 = it.next().unwrap().parse().unwrap();
                    assert_eq!(out[idx], val, "fixed byte {idx}");
                    i += 1;
                } else {
                    break;
                }
            }
            cases += 1;
        } else if let Some(rest) = line.strip_prefix("CASE ") {
            let mut it = rest.split_whitespace();
            let kind = it.next().unwrap();
            let out_size: usize = it.next().unwrap().parse().unwrap();
            assert_eq!(it.next(), Some("->"));
            let want_ret: usize = it.next().unwrap().parse().unwrap();
            let want_hash = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
            i += 1;
            let data = hex_bytes(lines[i].strip_prefix("IN ").expect("IN line"));
            let (ret, out) = run_mlz(&data, out_size);
            assert_eq!(ret, want_ret, "{kind} case {cases} return");
            assert_eq!(
                fnv_bytes(2_166_136_261, &out[..ret]),
                want_hash,
                "{kind} case {cases} hash"
            );
            cases += 1;
            i += 1;
        } else {
            i += 1;
        }
    }
    assert_eq!(cases, 521, "golden cases consumed");
}

#[test]
fn mlz_truncation_never_panics() {
    let text = include_str!("mlz/goldens.txt");
    let ins: Vec<Vec<u8>> = text
        .lines()
        .filter_map(|l| l.strip_prefix("IN "))
        .map(hex_bytes)
        .collect();
    for data in ins.iter().take(40) {
        for cut in [0usize, 1, 2, 3, 5, 8, 13, data.len() / 2, data.len().saturating_sub(1)] {
            let cut = cut.min(data.len());
            let _ = run_mlz(&data[..cut], 1024);
        }
    }
    // Garbage and degenerate sizes.
    for len in [0usize, 1, 2, 7, 64] {
        let junk: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(37)).collect();
        for out_size in [0usize, 1, 2048, usize::MAX / 2] {
            let (ret, _) = run_mlz(&junk, out_size.min(2048));
            assert!(ret <= 2048);
        }
    }
}
/* ----------------------------------- TAK --------------------------------- */

fn tak_decode_planes(pkt: &[u8], channels: i32) -> Vec<Vec<u8>> {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_TAK);
    par.sample_rate = 44100;
    par.bits_per_coded_sample = 16;
    par.ch_layout.nb_channels = channels;
    par.ch_layout.mask = if channels == 2 { 0x3 } else { 0x4 };
    let mut d = TakDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    (0..channels as usize).map(|ch| f.plane(ch).to_vec()).collect()
}

/// Parse a 3-frame stream built from `frame`, then decode every parsed frame
/// and compare the interleaved s16 output with the embedded oracle reference.
fn check_tak_parse_and_decode(frame_hex: &str, ref_hex: &str, channels: i32) {
    let frame = hex_bytes(frame_hex);
    let want = hex_bytes(ref_hex);
    let mut stream = Vec::new();
    for _ in 0..3 {
        stream.extend_from_slice(&frame);
    }

    let mut parser = TakParser::new();
    let mut pos = 0usize;
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 200, "parser driver did not terminate");
        let r = parser.parse(&stream[pos.min(stream.len())..], 0);
        let had_out = matches!(&r.out, Some(o) if !o.is_empty());
        if let Some(out) = r.out {
            if out.is_empty() {
                break;
            }
            frames.push(out);
        }
        if pos < stream.len() {
            pos += r.consumed.max(0) as usize;
        } else if !had_out {
            break;
        }
    }
    assert_eq!(frames.len(), 3, "parsed frame count");
    for f in &frames {
        assert_eq!(f, &frame, "parsed frame is not byte-identical to the source frame");
        let planes = tak_decode_planes(f, channels);
        let nch = channels as usize;
        let n = planes[0].len() / 2;
        assert_eq!(want.len(), n * nch * 2, "reference size");
        let mut got = Vec::with_capacity(want.len());
        for i in 0..n {
            for plane in planes.iter().take(nch) {
                got.push(plane[2 * i]);
                got.push(plane[2 * i + 1]);
            }
        }
        assert_eq!(got, want, "decoded samples");
    }
}

#[test]
fn tak_parser_mono_silence() {
    check_tak_parse_and_decode(include_str!("takA_pkts.hex"), include_str!("takA_ref.hex"), 1);
}

#[test]
fn tak_parser_last_frame_raw() {
    check_tak_parse_and_decode(include_str!("takB_pkts.hex"), include_str!("takB_ref.hex"), 1);
}

#[test]
fn tak_parser_stereo_silence() {
    check_tak_parse_and_decode(include_str!("takC_pkts.hex"), include_str!("takC_ref.hex"), 2);
}

#[test]
fn tak_parser_lpc_subframe() {
    check_tak_parse_and_decode(include_str!("takD_pkts.hex"), include_str!("takD_ref.hex"), 1);
}

#[test]
fn tak_parser_complete_frames_and_truncation() {
    let frame = hex_bytes(include_str!("takA_pkts.hex"));
    // PARSER_FLAG_COMPLETE_FRAMES passes the packet through and sets duration.
    let mut p = TakParser::new();
    let r = p.parse(&frame, 2);
    assert_eq!(r.out.as_deref(), Some(frame.as_slice()));
    assert_eq!(r.consumed, frame.len() as i32);
    // Trap (literal C port): the complete-frames path parses into a local
    // TAKStreamInfo but reads t->ti for the duration, so a fresh parser
    // reports 0.
    assert_eq!(p.duration, 0);

    // Every truncation and every flipped byte must terminate without panic.
    for cut in 0..=frame.len() {
        let mut p = TakParser::new();
        let mut data = frame[..cut].to_vec();
        let _ = p.parse(&data, 0);
        let _ = p.parse(&[], 0);
        if cut > 0 {
            data[cut - 1] ^= 0xA5;
            let mut p = TakParser::new();
            let _ = p.parse(&data, 0);
            let _ = p.parse(&[], 0);
        }
    }
}
