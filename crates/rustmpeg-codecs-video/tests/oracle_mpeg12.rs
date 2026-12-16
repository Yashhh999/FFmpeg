//! MPEG-1/2 oracle tests: streams encoded with the system FFmpeg 9.1
//! `mpeg1video` / `mpeg2video` encoders and reference-decoded by the same
//! FFmpeg to raw yuv, embedded as hex fixtures.
//!
//! Covered: MPEG-1 and MPEG-2 with I/P/B pictures (delayed output
//! reordering), interlaced MPEG-2 (interlaced DCT, field prediction),
//! 4:2:2 chroma, alternate scan + MPEG-2 intra VLC, non-linear quantiser
//! scale (q_scale_type patched to 1), and odd (non-multiple-of-16)
//! dimensions.
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::AVPacket;

#[path = "../src/mpeg12.rs"]
mod mpeg12;

use mpeg12::Mpeg12Decoder;

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn decode_all(codec_id: i32, stream: &[u8]) -> Vec<Vec<u8>> {
    decode_all_chunked(codec_id, stream, 0)
}

/// Feed the elementary stream in packets of `chunk` bytes (0 = one packet) to
/// exercise the parser state carried across `send_packet` calls.
fn decode_all_chunked(codec_id: i32, stream: &[u8], chunk: usize) -> Vec<Vec<u8>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec_id);
    // MPEG video dimensions come from the sequence header, not from par.
    par.width = 0;
    par.height = 0;
    let mut d = Mpeg12Decoder::new();
    d.open(&par).unwrap();
    feed_and_drain(&mut d, stream, chunk)
}

fn feed_and_drain(d: &mut Mpeg12Decoder, stream: &[u8], chunk: usize) -> Vec<Vec<u8>> {
    if chunk == 0 {
        d.send_packet(Some(&AVPacket::new(stream))).unwrap();
    } else {
        for part in stream.chunks(chunk) {
            d.send_packet(Some(&AVPacket::new(part))).unwrap();
        }
    }
    d.send_packet(None).unwrap();
    let mut frames = Vec::new();
    while let Ok(f) = d.receive_frame() {
        let w = f.width as usize;
        let h = f.height as usize;
        let (sx, sy) = match f.format {
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P => (1usize, 0usize),
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P => (0, 0),
            _ => (1, 1),
        };
        let mut out = Vec::new();
        for p in 0..3 {
            let (pw, ph) = if p == 0 {
                (w, h)
            } else {
                ((w + (1 << sx) - 1) >> sx, (h + (1 << sy) - 1) >> sy)
            };
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                out.extend_from_slice(&plane[y * ls..y * ls + pw]);
            }
        }
        frames.push(out);
    }
    frames
}

/// `chroma` = (log2 horizontal subsampling, log2 vertical subsampling).
fn check(
    name: &str,
    codec_id: i32,
    pkts_hex: &str,
    ref_hex: &str,
    w: usize,
    h: usize,
    chroma: (usize, usize),
) {
    let stream = hex_bytes(pkts_hex);
    let want = hex_bytes(ref_hex);
    let fsize = w * h
        + 2 * ((w + (1 << chroma.0) - 1) >> chroma.0) * ((h + (1 << chroma.1) - 1) >> chroma.1);
    assert_eq!(want.len() % fsize, 0, "{name}: fixture size");
    let nframes = want.len() / fsize;

    let got = decode_all(codec_id, &stream);
    eprintln!("{name}: decoded {} frames, expected {nframes}", got.len());
    assert_eq!(got.len(), nframes, "{name}: frame count");


    let mut worst = 0i32;
    for (fi, frame) in got.iter().enumerate() {
        assert_eq!(frame.len(), fsize);
        let exp = &want[fi * fsize..(fi + 1) * fsize];
        let mut maxdiff = 0i32;
        let mut ndiff = 0usize;
        let mut first_bad = None;
        for i in 0..fsize {
            let dd = (frame[i] as i32 - exp[i] as i32).abs();
            if dd > 0 {
                ndiff += 1;
                if first_bad.is_none() {
                    first_bad = Some((i, frame[i], exp[i]));
                }
            }
            maxdiff = maxdiff.max(dd);
        }
        eprintln!("{name} frame {fi}: maxdiff={maxdiff} ndiff={ndiff} first_bad={first_bad:?}");
        worst = worst.max(maxdiff);
    }
    assert_eq!(worst, 0, "{name}: worst maxdiff {worst}");

    // Same stream fed in small packets: parser state must carry across calls.
    for chunk in [37usize, 4096] {
        if chunk >= stream.len() {
            continue;
        }
        let got2 = decode_all_chunked(codec_id, &stream, chunk);
        assert_eq!(got2.len(), nframes, "{name}: chunked frame count (chunk {chunk})");
        for (fi, frame) in got2.iter().enumerate() {
            assert_eq!(
                frame,
                &want[fi * fsize..(fi + 1) * fsize],
                "{name}: chunked frame {fi} (chunk {chunk})"
            );
        }
    }
}

#[test]
fn mpeg2_oracle_64x48_ipb() {
    check(
        "mpeg2",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2b_pkts.hex"),
        include_str!("mpeg2b_ref.hex"),
        64,
        48,
        (1, 1),
    );
}

#[test]
fn mpeg1_oracle_64x48_ipb() {
    check(
        "mpeg1",
        AV_CODEC_ID_MPEG1VIDEO,
        include_str!("mpeg1b_pkts.hex"),
        include_str!("mpeg1b_ref.hex"),
        64,
        48,
        (1, 1),
    );
}

#[test]
fn mpeg2_oracle_64x48_interlaced() {
    check(
        "mpeg2i",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2i_pkts.hex"),
        include_str!("mpeg2i_ref.hex"),
        64,
        48,
        (1, 1),
    );
}

#[test]
fn mpeg2_oracle_64x48_422() {
    check(
        "mpeg2_422",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2_422_pkts.hex"),
        include_str!("mpeg2_422_ref.hex"),
        64,
        48,
        (1, 0),
    );
}

#[test]
fn mpeg2_oracle_64x48_intra_vlc_alt_scan() {
    check(
        "mpeg2vlc",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2vlc_pkts.hex"),
        include_str!("mpeg2vlc_ref.hex"),
        64,
        48,
        (1, 1),
    );
}

#[test]
fn mpeg2_oracle_64x48_q31() {
    check(
        "mpeg2q31",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2q31_pkts.hex"),
        include_str!("mpeg2q31_ref.hex"),
        64,
        48,
        (1, 1),
    );
}

/// q_scale_type forced to 1 (non-linear quantiser scale) by patching one bit
/// in every picture coding extension of the interlaced fixture.
#[test]
fn mpeg2_oracle_64x48_nonlinear_qscale() {
    check(
        "mpeg2q_alt",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2q_alt_pkts.hex"),
        include_str!("mpeg2q_alt_ref.hex"),
        64,
        48,
        (1, 1),
    );
}



/// Hand-crafted MPEG-2 field-picture stream (the FFmpeg encoder only emits
/// frame pictures): two field pictures (top then bottom) with DC-only intra
/// macroblocks; top field luma DC 160, bottom field 96.
#[test]
fn mpeg2_oracle_64x48_field_pictures() {
    check(
        "mpeg2field",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2field_pkts.hex"),
        include_str!("mpeg2field_ref.hex"),
        64,
        48,
        (1, 1),
    );
}

/// Hand-crafted MPEG-2 frame pictures with interlaced motion types: an I
/// picture followed by a P picture whose MB rows 0-1 use dual-prime
/// (MT_DMV) and rows 2-3 use field prediction (MT_FIELD).
#[test]
fn mpeg2_oracle_64x48_frame_field_motion() {
    check(
        "mpeg2frame",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2frame_pkts.hex"),
        include_str!("mpeg2frame_ref.hex"),
        64,
        48,
        (1, 1),
    );
}

#[test]
fn mpeg2_oracle_62x46_odd_size() {
    check(
        "mpeg2odd",
        AV_CODEC_ID_MPEG2VIDEO,
        include_str!("mpeg2odd_pkts.hex"),
        include_str!("mpeg2odd_ref.hex"),
        62,
        46,
        (1, 1),
    );
}

/// Malformed input must never panic: truncations, byte flips and random data.
#[test]
fn mpeg12_never_panics() {    let stream = hex_bytes(include_str!("mpeg2i_pkts.hex"));
    let mut cases: Vec<Vec<u8>> = Vec::new();
    for cut in [0, 1, 4, 32, 100, 400, 1000, 1500, stream.len() - 1] {
        cases.push(stream[..cut.min(stream.len())].to_vec());
    }
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for _ in 0..8 {
        let mut s = stream.clone();
        for _ in 0..8 {
            let i = (rnd() as usize) % s.len();
            s[i] ^= (rnd() >> 24) as u8;
        }
        cases.push(s);
    }
    for len in [16usize, 64, 256, 1024] {
        let v: Vec<u8> = (0..len).map(|_| (rnd() >> 16) as u8).collect();
        cases.push(v);
    }
    for (ci, data) in cases.iter().enumerate() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO);
        par.width = 0;
        par.height = 0;
        let mut d = Mpeg12Decoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(data)));
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
        eprintln!("case {ci} ({} bytes) survived", data.len());
    }
}

/// `flush()` must fully reset the decoder: re-decoding the same stream after a
/// flush reproduces the same frames.
#[test]
fn mpeg2_flush_and_redecode() {
    let stream = hex_bytes(include_str!("mpeg2b_pkts.hex"));
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO);
    par.width = 0;
    par.height = 0;
    let mut d = Mpeg12Decoder::new();
    d.open(&par).unwrap();
    let first = feed_and_drain(&mut d, &stream, 0);
    d.flush();
    let second = feed_and_drain(&mut d, &stream, 0);
    assert!(!first.is_empty());
    assert_eq!(first, second);
}
