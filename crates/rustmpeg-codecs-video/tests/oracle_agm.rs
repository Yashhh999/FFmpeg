//! Oracle tests for the AGM decoder.
//!
//! There are no public AGM samples: the FATE suite has no `agm/` directory
//! and samples.ffmpeg.org lists none, and AGM has no encoder.  Each fixture
//! under `tests/agm/<name>/` is therefore a *crafted* AGM packet stream,
//! muxed into AVI (`in.avi`) and decoded with system ffmpeg 9.1:
//!
//!   ffmpeg -i in.avi -f rawvideo -pix_fmt <yuv420p|bgr24> ref.bin
//!
//! `pktNNNN.hex` holds the exact packets, `meta.txt` the stream parameters
//! and per-packet key flags, `ref.bin` the concatenated oracle frames.
//! No ffmpeg binary is needed at test time.
//!
//! Covered paths:
//! - `raw_yuv`  AGM5: predictive raw YUV intra + run-length inter
//! - `rgb`      AGM4: predictive raw BGR24 intra + run-length RGB inter
//! - `dct_intra` AGM0: per-block IDCT intra, then `flags&1` wblocks intra
//! - `dct_plus` AGM3: `plus` variant (no 1024 DC offset)
//! - `dct_inter` AGM2: key frame then inter frames with flags 0, 1, 2 and 3
//!   (motion vectors, map/IDCT add, idct_put)
//! - `huffman`  AGM2: Huffman payload (`header != 0`), both lens layouts
//!
//! References were produced with `-cpuflags 0`: the x86 SIMD simple IDCT is
//! not bit-exact with the C IDCT for AGM's unclamped coefficient ranges, and
//! this decoder follows the C code (as does FATE's software-only runs).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
#![allow(clippy::doc_markdown, clippy::trivially_copy_pass_by_ref)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AGM, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder as _};
use rustmpeg_codecs_video::AgmDecoder;
use rustmpeg_util::{AVERROR_EOF, AVFrame, AVPacket, pkt_flag};

fn data_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/agm")
}

fn load_hex(name: &str) -> Vec<u8> {
    let s = std::fs::read_to_string(data_dir().join(name)).unwrap();
    let s: String = s.chars().filter(char::is_ascii_hexdigit).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

#[derive(Clone)]
struct Meta {
    width: i32,
    height: i32,
    tag: u32,
    pix_fmt: String,
    keys: Vec<bool>,
}

fn parse_meta(name: &str) -> Meta {
    let txt = std::fs::read_to_string(data_dir().join(name).join("meta.txt")).unwrap();
    let mut m = Meta {
        width: 0,
        height: 0,
        tag: 0,
        pix_fmt: String::new(),
        keys: Vec::new(),
    };
    for line in txt.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k {
            "width" => m.width = v.parse().unwrap(),
            "height" => m.height = v.parse().unwrap(),
            "tag" => {
                let b = v.as_bytes();
                m.tag = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            "pix_fmt" => m.pix_fmt = v.to_string(),
            "key" => m.keys = v.bytes().map(|c| c == b'1').collect(),
            _ => {}
        }
    }
    m
}

fn packets(name: &str) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for i in 0.. {
        let p = data_dir().join(format!("{name}/pkt{i:04}.hex"));
        if !p.exists() {
            break;
        }
        out.push(load_hex(&format!("{name}/pkt{i:04}.hex")));
    }
    out
}

fn params(m: &Meta) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AGM);
    par.width = m.width;
    par.height = m.height;
    par.codec_tag = m.tag;
    par
}

fn decode(name: &str) -> Result<Vec<AVFrame>, i32> {
    let m = parse_meta(name);
    let mut dec = AgmDecoder::new();
    dec.open(&params(&m))?;
    let pkts = packets(name);
    let mut frames = Vec::new();
    for (i, data) in pkts.iter().enumerate() {
        let mut pkt = AVPacket::new(data);
        if m.keys.get(i).copied().unwrap_or(false) {
            pkt.flags |= pkt_flag::KEY;
        }
        dec.send_packet(Some(&pkt))?;
        loop {
            match dec.receive_frame() {
                Ok(f) => frames.push(f),
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => return Err(e),
            }
        }
    }
    dec.send_packet(None)?;
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    Ok(frames)
}

fn assert_plane_eq(got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: size");
    if got != want {
        let pos = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
        let lo = pos.saturating_sub(8);
        let hi = (pos + 16).min(got.len());
        panic!(
            "{what}: first mismatch at {pos}: got {:?} want {:?}",
            &got[lo..hi],
            &want[lo..hi]
        );
    }
}

fn check_fixture(name: &str) {
    let m = parse_meta(name);
    let frames = decode(name).unwrap_or_else(|e| panic!("{name}: decode error {e}"));
    let raw = std::fs::read(data_dir().join(name).join("ref.bin")).unwrap();
    let w = m.width as usize;
    let h = m.height as usize;
    let rgb = m.pix_fmt == "bgr24";
    let fsz = if rgb {
        w * h * 3
    } else {
        w * h + 2 * w.div_ceil(2) * h.div_ceil(2)
    };
    assert_eq!(raw.len() % fsz, 0, "{name}: ref size");
    let n = raw.len() / fsz;
    assert_eq!(frames.len(), n, "{name}: frame count");
    for (i, f) in frames.iter().enumerate() {
        let expect = &raw[i * fsz..(i + 1) * fsz];
        assert_eq!(f.width, m.width, "{name} frame {i}: width");
        assert_eq!(f.height, m.height, "{name} frame {i}: height");
        let planes: &[&[u8]] = if rgb { &[expect] } else { &[&[], &[], &[]] };
        let _ = planes;
        if rgb {
            assert_eq!(
                f.format,
                rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24,
                "{name} frame {i}: format"
            );
            let got = f.plane(0);
            assert_eq!(got.len(), fsz, "{name} frame {i}: plane size");
            assert_plane_eq(got, expect, &format!("{name} frame {i}"));
        } else {
            assert_eq!(
                f.format,
                rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P,
                "{name} frame {i}: format"
            );
            let cw = w.div_ceil(2);
            let ch = h.div_ceil(2);
            let sizes = [w * h, cw * ch, cw * ch];
            let mut off = 0;
            for p in 0..3 {
                let got = f.plane(p);
                assert_eq!(got.len(), sizes[p], "{name} frame {i} plane {p}: size");
                assert_plane_eq(
                    got,
                    &expect[off..off + sizes[p]],
                    &format!("{name} frame {i} plane {p}"),
                );
                off += sizes[p];
            }
        }
    }
}

#[test]
fn raw_yuv_all_frames_pixel_exact() {
    check_fixture("raw_yuv");
}

#[test]
fn rgb_all_frames_pixel_exact() {
    check_fixture("rgb");
}

#[test]
fn dct_intra_all_frames_pixel_exact() {
    check_fixture("dct_intra");
}

#[test]
fn dct_plus_all_frames_pixel_exact() {
    check_fixture("dct_plus");
}

#[test]
fn dct_inter_all_frames_pixel_exact() {
    check_fixture("dct_inter");
}

#[test]
fn huffman_all_frames_pixel_exact() {
    check_fixture("huffman");
}

// ---------------------------------------------------------------------------
// never-panic robustness
// ---------------------------------------------------------------------------

/// Deterministic LCG (no rand dependency).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 33) as u8
    }
}

fn try_decode_packet(m: &Meta, data: &[u8], key: bool) {
    let mut dec = AgmDecoder::new();
    if dec.open(&params(m)).is_err() {
        return;
    }
    let mut pkt = AVPacket::new(data);
    if key {
        pkt.flags |= pkt_flag::KEY;
    }
    // Errors are expected; only a panic would fail the test.
    let _ = dec.send_packet(Some(&pkt));
    while dec.receive_frame().is_ok() {}
}

#[test]
fn never_panics_on_truncated_and_corrupted_input() {
    let tags = [
        b"AGM0", b"AGM1", b"AGM2", b"AGM3", b"AGM4", b"AGM5", b"AGM6", b"AGM7",
    ];
    let mut rng = Lcg(0x5EED_1234);
    for name in [
        "raw_yuv",
        "rgb",
        "dct_intra",
        "dct_plus",
        "dct_inter",
        "huffman",
    ] {
        let m0 = parse_meta(name);
        let pkts = packets(name);
        for tag in tags {
            let mut m = m0.clone();
            m.tag = u32::from_le_bytes(*tag);
            for (pi, pkt) in pkts.iter().enumerate() {
                let key = m.keys.get(pi).copied().unwrap_or(false);
                // truncations
                let cuts = [
                    0,
                    1,
                    2,
                    3,
                    4,
                    7,
                    8,
                    9,
                    12,
                    pkt.len() / 3,
                    pkt.len() / 2,
                    pkt.len().saturating_sub(1),
                ];
                for &c in &cuts {
                    try_decode_packet(&m, &pkt[..c.min(pkt.len())], key);
                    try_decode_packet(&m, &pkt[..c.min(pkt.len())], true);
                }
                // random corruption
                for _ in 0..3 {
                    let mut bad = pkt.clone();
                    let nmut = 1 + (rng.next() % 8) as usize;
                    for _ in 0..nmut {
                        if bad.is_empty() {
                            break;
                        }
                        let pos = (rng.next() as usize) % bad.len();
                        bad[pos] ^= rng.byte();
                    }
                    try_decode_packet(&m, &bad, key);
                    try_decode_packet(&m, &bad, true);
                }
            }
        }
    }
}

#[test]
fn never_panics_on_random_packets() {
    let mut rng = Lcg(0xC0FF_EE42);
    for tag in [b"AGM0", b"AGM2", b"AGM4", b"AGM5"] {
        let m = Meta {
            width: 32,
            height: 24,
            tag: u32::from_le_bytes(*tag),
            pix_fmt: String::new(),
            keys: Vec::new(),
        };
        for len in [0usize, 1, 4, 8, 9, 16, 32, 33, 64, 200] {
            for _ in 0..8 {
                let data: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
                try_decode_packet(&m, &data, true);
                try_decode_packet(&m, &data, false);
            }
        }
    }
}

#[test]
fn degenerate_parameters_do_not_panic() {
    let dims = [(0, 0), (1, 1), (1, 2), (2, 1), (8, 8), (-4, 8), (16, -16)];
    let tags = [b"AGM0", b"AGM4", b"AGM5", b"AGM7"];
    for (w, h) in dims {
        for tag in tags {
            let m = Meta {
                width: w,
                height: h,
                tag: u32::from_le_bytes(*tag),
                pix_fmt: String::new(),
                keys: Vec::new(),
            };
            try_decode_packet(&m, &[0u8; 64], true);
            if let Ok(mut dec) = {
                let mut d = AgmDecoder::new();
                d.open(&params(&m)).map(|()| d)
            } {
                let _ = dec.send_packet(None);
                let _ = dec.receive_frame();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// exact error returns
// ---------------------------------------------------------------------------

fn open_with(tag: &[u8; 4], w: i32, h: i32) -> Result<AgmDecoder, i32> {
    let m = Meta {
        width: w,
        height: h,
        tag: u32::from_le_bytes(*tag),
        pix_fmt: String::new(),
        keys: Vec::new(),
    };
    let mut dec = AgmDecoder::new();
    dec.open(&params(&m)).map(|()| dec)
}

fn send_one(dec: &mut AgmDecoder, data: &[u8], key: bool) -> Result<Option<AVFrame>, i32> {
    let mut p = AVPacket::new(data);
    if key {
        p.flags |= pkt_flag::KEY;
    }
    dec.send_packet(Some(&p))?;
    match dec.receive_frame() {
        Ok(f) => Ok(Some(f)),
        Err(e) if e == AVERROR_EAGAIN => Ok(None),
        Err(e) => Err(e),
    }
}

fn dct_hdr(w: i32, h: i32, comp: i32, sizes: [i32; 3]) -> Vec<u8> {
    let mut v = vec![0u8; 8]; // header, fflags
    for x in [w, h, comp, sizes[0], sizes[1], sizes[2]] {
        v.extend_from_slice(&(x as u32).to_le_bytes());
    }
    v
}

#[test]
fn error_returns_match_c() {
    use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};

    // decode_init: odd dimensions only rejected for the non-DCT/non-RGB path
    assert_eq!(open_with(b"AGM5", 3, 4).unwrap_err(), AVERROR_INVALIDDATA);
    assert!(open_with(b"AGM4", 3, 3).is_ok());
    assert!(open_with(b"AGM0", 16, 16).is_ok());

    // AGM0/AGM1 reject the Huffman header path
    let mut dec = open_with(b"AGM0", 16, 16).unwrap();
    assert_eq!(
        send_one(&mut dec, &[1, 0, 0, 0, 0, 0, 0, 0], true).unwrap_err(),
        AVERROR_PATCHWELCOME
    );

    // non-key frame without a reference frame
    let mut dec = open_with(b"AGM2", 16, 16).unwrap();
    assert_eq!(
        send_one(&mut dec, &[0u8; 8], false).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // DCT header validation
    let mut dec = open_with(b"AGM2", 16, 16).unwrap();
    assert_eq!(
        send_one(&mut dec, &dct_hdr(8, 16, 50, [0; 3]), true).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        send_one(&mut dec, &dct_hdr(16, 16, 101, [0; 3]), true).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        send_one(&mut dec, &dct_hdr(16, 16, -1, [0; 3]), true).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        send_one(&mut dec, &dct_hdr(16, 16, 50, [100, 0, 0]), true).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        send_one(&mut dec, &dct_hdr(16, 16, 50, [i32::MIN, 0, 0]), true).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        send_one(&mut dec, &dct_hdr(i32::MIN, 16, 50, [0; 3]), true).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // w/h must be >= the visible dimensions and 8-aligned
    assert_eq!(
        send_one(&mut dec, &dct_hdr(16, 8, 50, [0; 3]), true).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // AGM4 raw RGB: not enough bytes for the declared frame
    let mut dec = open_with(b"AGM4", 16, 12).unwrap();
    assert_eq!(
        send_one(&mut dec, &[0u8; 12], true).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // empty packet decodes nothing; flush then drains to EOF
    let mut dec = open_with(b"AGM5", 2, 2).unwrap();
    assert!(send_one(&mut dec, &[], true).unwrap().is_none());
    let key = [0u8; 12]
        .iter()
        .copied()
        .chain([1u8, 2, 3, 4, 5, 6])
        .collect::<Vec<_>>();
    assert!(send_one(&mut dec, &key, true).unwrap().is_some());
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}
