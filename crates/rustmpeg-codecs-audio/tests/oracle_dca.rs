//! DTS core oracle tests: every reference below was produced by the system
//! ffmpeg 9.1 with `-cpuflags 0` (portable C paths only) and
//! `-flags2 skip_manual` (no initial padding trimming), so the assertion is
//! SAMPLE-EXACT: the maximum absolute difference must be 0 for every sample
//! of every frame.
//!
//! Float references (`-f f32le`, decoder output AV_SAMPLE_FMT_FLTP):
//! - `fate_core0`/`fate_core1`: FATE `dts/dcadec-suite/core_51_24_48_768_{0,1}`
//!   (pure DTS core, 5.1, 48 kHz, 24-bit source).
//! - `x96`/`xch`/`xxch`/`xbr`: FATE dcadec-suite streams carrying core
//!   extensions/EXSS. This decoder implements the core substream only, so the
//!   reference is the oracle with `-core_only 1` (C: extensions ignored).
//! - `enc_*`: native DCA encoder output (`ffmpeg -c:a dca -strict -2`) for
//!   mono, stereo 44.1 kHz, quad, 5.0 and 5.1.
//! - `flip_*`: `filter_perfect` and/or the sum/difference header flags
//!   flipped in `fate_core0`, decoded by the oracle with those flags (covers
//!   the perfect QMF window and the sum/diff steering paths).
//!
//! Fixed references (`-flags +bitexact -f s32le`, decoder output
//! AV_SAMPLE_FMT_S32P): `fate_core0`/`fate_core1`, plus stereo downmix
//! (`-downmix stereo`, core1) in both float and fixed output.
//!
//! The fixtures live in `tests/dca/`; packets are hex lines, references are
//! raw little-endian samples.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Parser};
use rustmpeg_codecs_audio::dca::{DcaDecoder, DcaParser};
use rustmpeg_util::{
    AVPacket, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S32P, AVERROR_EOF,
};

const MASK_STEREO: u64 = 0x3;
const MASK_MONO: u64 = 0x4;
const MASK_QUAD_SIDE: u64 = 0x603;
const MASK_51_SIDE: u64 = 0x60F;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn packets(pkts_hex: &str) -> Vec<Vec<u8>> {
    pkts_hex
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| hex_bytes(l.trim()))
        .collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn open_decoder(nch: usize, mask: u64) -> DcaDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DTS);
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(mask);
    let mut d = DcaDecoder::new();
    d.open(&par).unwrap();
    let _ = nch;
    d
}

/// Decode every packet and return per-channel planar float samples.
fn decode_float(pkts: &[Vec<u8>], nch: usize, mask: u64, downmix: Option<u64>) -> Vec<Vec<f32>> {
    let mut d = open_decoder(nch, mask);
    if let Some(dm) = downmix {
        d.set_downmix_layout(dm);
    }
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); nch];
    for p in pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_FLTP, "sample format");
        assert_eq!(f.channels as usize, nch, "channels");
        assert_eq!(f.channel_layout, mask, "channel layout");
        for ch in 0..nch {
            out[ch].extend(f32s(f.plane(ch)));
        }
    }
    assert_eq!(d.receive_frame().err(), Some(-11)); // AVERROR_EAGAIN
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().err(), Some(AVERROR_EOF));
    out
}

/// Decode every packet and return per-channel planar int32 samples.
fn decode_fixed(pkts: &[Vec<u8>], nch: usize, mask: u64, downmix: Option<u64>) -> Vec<Vec<i32>> {
    let mut d = open_decoder(nch, mask);
    d.set_bitexact(true);
    if let Some(dm) = downmix {
        d.set_downmix_layout(dm);
    }
    let mut out: Vec<Vec<i32>> = vec![Vec::new(); nch];
    for p in pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_S32P, "sample format");
        assert_eq!(f.channels as usize, nch, "channels");
        for ch in 0..nch {
            out[ch].extend(i32s(f.plane(ch)));
        }
    }
    out
}

fn check_float(name: &str, pkts_hex: &str, ref_bytes: &[u8], nch: usize, mask: u64) {
    let pkts = packets(pkts_hex);
    let want = f32s(ref_bytes);
    let got = decode_float(&pkts, nch, mask, None);
    let n = got[0].len();
    assert_eq!(n * nch, want.len(), "{name}: sample count");
    let mut maxerr = 0f32;
    for i in 0..n {
        for ch in 0..nch {
            let e = (got[ch][i] - want[nch * i + ch]).abs();
            maxerr = maxerr.max(e);
        }
    }
    eprintln!("{name}: samples/ch={n} nch={nch} maxerr={maxerr:e}");
    assert_eq!(maxerr, 0.0, "{name}: not sample-exact");
}

fn check_fixed(name: &str, pkts_hex: &str, ref_bytes: &[u8], nch: usize, mask: u64, downmix: Option<u64>) {
    let pkts = packets(pkts_hex);
    let want = i32s(ref_bytes);
    let got = decode_fixed(&pkts, nch, mask, downmix);
    let n = got[0].len();
    assert_eq!(n * nch, want.len(), "{name}: sample count");
    let mut maxerr = 0i64;
    for i in 0..n {
        for ch in 0..nch {
            let e = (got[ch][i] as i64 - want[nch * i + ch] as i64).abs();
            maxerr = maxerr.max(e);
        }
    }
    eprintln!("{name}: samples/ch={n} nch={nch} maxerr={maxerr}");
    assert_eq!(maxerr, 0, "{name}: not fixed-point exact");
}

#[test]
fn fate_core0_float() {
    check_float(
        "fate_core0",
        include_str!("dca/fate_core0_pkts.hex"),
        include_bytes!("dca/fate_core0_ref.f32"),
        6,
        MASK_51_SIDE,
    );
}

#[test]
fn fate_core0_fixed() {
    check_fixed(
        "fate_core0_fixed",
        include_str!("dca/fate_core0_pkts.hex"),
        include_bytes!("dca/fate_core0_ref_fixed.s32"),
        6,
        MASK_51_SIDE,
        None,
    );
}

#[test]
fn fate_core1_float_and_downmix() {
    check_float(
        "fate_core1",
        include_str!("dca/fate_core1_pkts.hex"),
        include_bytes!("dca/fate_core1_ref.f32"),
        6,
        MASK_51_SIDE,
    );
    // -downmix stereo
    let pkts = packets(include_str!("dca/fate_core1_pkts.hex"));
    let want = f32s(include_bytes!("dca/fate_core1_dmix2.f32"));
    let got = decode_float(&pkts, 2, MASK_STEREO, Some(MASK_STEREO));
    let n = got[0].len();
    assert_eq!(n * 2, want.len());
    let mut maxerr = 0f32;
    for i in 0..n {
        for ch in 0..2 {
            maxerr = maxerr.max((got[ch][i] - want[2 * i + ch]).abs());
        }
    }
    eprintln!("fate_core1_dmix2: samples/ch={n} maxerr={maxerr:e}");
    assert_eq!(maxerr, 0.0, "fate_core1_dmix2: not sample-exact");
}

#[test]
fn fate_core1_fixed_and_downmix() {
    check_fixed(
        "fate_core1_fixed",
        include_str!("dca/fate_core1_pkts.hex"),
        include_bytes!("dca/fate_core1_ref_fixed.s32"),
        6,
        MASK_51_SIDE,
        None,
    );
    // -downmix stereo -flags +bitexact
    let pkts = packets(include_str!("dca/fate_core1_pkts.hex"));
    let want = i32s(include_bytes!("dca/fate_core1_dmix2_fixed.s32"));
    let got = decode_fixed(&pkts, 2, MASK_STEREO, Some(MASK_STEREO));
    let n = got[0].len();
    assert_eq!(n * 2, want.len());
    let mut maxerr = 0i64;
    for i in 0..n {
        for ch in 0..2 {
            maxerr = maxerr.max((got[ch][i] as i64 - want[2 * i + ch] as i64).abs());
        }
    }
    eprintln!("fate_core1_dmix2_fixed: samples/ch={n} maxerr={maxerr}");
    assert_eq!(maxerr, 0, "fate_core1_dmix2_fixed: not fixed-point exact");
}

#[test]
fn fate_extension_streams_core_only() {
    // Reference: oracle with -core_only 1 (this decoder ignores core
    // extensions and EXSS, like the C decoder's core_only mode).
    check_float(
        "x96_coreonly",
        include_str!("dca/x96_coreonly_pkts.hex"),
        include_bytes!("dca/x96_coreonly_ref.f32"),
        6,
        MASK_51_SIDE,
    );
    check_float(
        "xch_coreonly",
        include_str!("dca/xch_coreonly_pkts.hex"),
        include_bytes!("dca/xch_coreonly_ref.f32"),
        6,
        MASK_51_SIDE,
    );
    check_float(
        "xxch_coreonly",
        include_str!("dca/xxch_coreonly_pkts.hex"),
        include_bytes!("dca/xxch_coreonly_ref.f32"),
        6,
        MASK_51_SIDE,
    );
    check_float(
        "xbr_coreonly",
        include_str!("dca/xbr_coreonly_pkts.hex"),
        include_bytes!("dca/xbr_coreonly_ref.f32"),
        6,
        MASK_51_SIDE,
    );
}

#[test]
fn encoder_matrix_float() {
    check_float(
        "enc_mono",
        include_str!("dca/enc_mono_pkts.hex"),
        include_bytes!("dca/enc_mono_ref.f32"),
        1,
        MASK_MONO,
    );
    check_float(
        "enc_st441",
        include_str!("dca/enc_st441_pkts.hex"),
        include_bytes!("dca/enc_st441_ref.f32"),
        2,
        MASK_STEREO,
    );
    check_float(
        "enc_quad",
        include_str!("dca/enc_quad_pkts.hex"),
        include_bytes!("dca/enc_quad_ref.f32"),
        4,
        MASK_QUAD_SIDE,
    );
    check_float(
        "enc_50",
        include_str!("dca/enc_50_pkts.hex"),
        include_bytes!("dca/enc_50_ref.f32"),
        5,
        0x607, // 5.0(side)
    );
    check_float(
        "enc_51",
        include_str!("dca/enc_51_pkts.hex"),
        include_bytes!("dca/enc_51_ref.f32"),
        6,
        MASK_51_SIDE,
    );
}

#[test]
fn flipped_header_features() {
    // `filter_perfect` and the sum/difference flags flipped in a real stream;
    // the oracle decodes the modified stream with the same flags, covering
    // the perfect QMF window and the sum/diff steering paths.
    check_float(
        "flip_perfect",
        include_str!("dca/flip_perfect_pkts.hex"),
        include_bytes!("dca/flip_perfect_ref.f32"),
        6,
        MASK_51_SIDE,
    );
    check_float(
        "flip_sumdiff",
        include_str!("dca/flip_sumdiff_pkts.hex"),
        include_bytes!("dca/flip_sumdiff_ref.f32"),
        6,
        MASK_51_SIDE,
    );
    check_float(
        "flip_perfect_sumdiff",
        include_str!("dca/flip_perfect_sumdiff_pkts.hex"),
        include_bytes!("dca/flip_perfect_sumdiff_ref.f32"),
        6,
        MASK_51_SIDE,
    );
}

#[test]
fn parser_splits_core_packets() {
    let want = packets(include_str!("dca/fate_core0_pkts.hex"));
    let mut stream = Vec::new();
    for p in &want {
        stream.extend_from_slice(p);
    }
    let mut parser = DcaParser::new();
    let mut got: Vec<Vec<u8>> = Vec::new();
    // Feed in irregular chunks to exercise cross-chunk frame detection.
    let chunks = [1usize, 7, 100, 3, 1000, 55];
    let mut ci = 0usize;
    let mut pos = 0usize;
    while pos < stream.len() {
        let n = chunks[ci % chunks.len()].min(stream.len() - pos);
        ci += 1;
        let (consumed, pkt) = parser.parse(&stream[pos..pos + n]).unwrap();
        pos += consumed;
        if let Some(p) = pkt {
            got.push(p.data().to_vec());
        }
        if consumed == 0 {
            break;
        }
    }
    while let Ok((_, Some(p))) = parser.parse(&[]) {
        got.push(p.data().to_vec());
    }
    assert_eq!(got, want);
    assert_eq!(parser.sample_rate(), 48000);
}

#[test]
fn garbage_and_truncation_never_panic() {
    let pkts = packets(include_str!("dca/fate_core0_pkts.hex"));
    let mut seed = 0x9e37_79b9u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        seed
    };
    for p in pkts.iter().take(2) {
        for len in 16..p.len() {
            let mut d = DcaDecoder::new();
            let _ = d.send_packet(Some(&AVPacket::new(&p[..len])));
            let _ = d.receive_frame();
        }
        for _ in 0..200 {
            let mut v = p.clone();
            let pos = (rnd() as usize) % v.len();
            v[pos] ^= 1 << ((rnd() as usize) % 8);
            let mut d = DcaDecoder::new();
            let _ = d.send_packet(Some(&AVPacket::new(&v)));
            let _ = d.receive_frame();
        }
        for _ in 0..100 {
            let len = 16 + (rnd() as usize) % 2048;
            let mut v = vec![0u8; len];
            for b in v.iter_mut() {
                *b = (rnd() >> 8) as u8;
            }
            v[..4].copy_from_slice(&0x7FFE8001u32.to_be_bytes());
            let mut d = DcaDecoder::new();
            let _ = d.send_packet(Some(&AVPacket::new(&v)));
            let _ = d.receive_frame();
        }
    }
}
