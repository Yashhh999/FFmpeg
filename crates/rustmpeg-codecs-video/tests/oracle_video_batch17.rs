//! Oracle batch 17: self-contained `libavcodec` video codec modules.
//!
//! Oracle sources:
//!
//! - `prores_raw`: `prrf` packets generated from the ProRes RAW bitstream
//!   syntax (`prores_raw.c` / `proresdsp.c` codebooks, DC prediction, tile
//!   layout) with deterministic pseudo-random component payloads, then decoded
//!   with ffmpeg 9.1 (`-cpuflags 0`) into `bayer_rggb16le` rawvideo. The
//!   embedded `*_frames.md5` are MD5s of the packed visible plane (one per
//!   frame); `*_meta.txt` lists `width height` per packet.
//!
//! The tests never invoke C or ffmpeg.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::hashes::AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `u32 count`, `count` x `u32 size`, payload blob.
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4);
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::new();
    for sz in sizes {
        out.push(blob[off..off + sz].to_vec());
        off += sz;
    }
    assert_eq!(off, blob.len());
    out
}

/// Packs the visible part of every plane, matching the oracle rawvideo output.
fn pack_frame(f: &AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..h {
            let row = y * ls;
            out.extend_from_slice(&plane[row..row + w]);
        }
    }
    out
}

// --------------------------------------------------------------- prores_raw

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES_RAW;
use rustmpeg_codecs_video::prores_raw::ProResRawDecoder;

fn prores_dims() -> Vec<(usize, usize)> {
    String::from_utf8(asset("prores_raw", "prores_raw_meta.txt"))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace();
            (
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
            )
        })
        .collect()
}

fn prores_open() -> ProResRawDecoder {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_PRORES_RAW);
    par.codec_tag = rustmpeg_util::mktag(b'a', b'p', b'r', b'n') as u32;
    let mut dec = ProResRawDecoder::new();
    dec.open(&par).unwrap();
    dec
}

#[test]
fn prores_raw_frames_exact() {
    let packets = split_packets(&asset("prores_raw", "prores_raw_packets.bin"));
    let dims = prores_dims();
    assert_eq!(dims.len(), packets.len());
    let expected: Vec<String> = String::from_utf8(asset("prores_raw", "prores_raw_frames.md5"))
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect();

    let mut dec = prores_open();
    let mut frames = Vec::new();
    for (pkt, &(w, h)) in packets.iter().zip(&dims) {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!(f.width as usize, w);
            assert_eq!(f.height as usize, h);
            frames.push(pack_frame(&f, &[(0, w * 2, h)]));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len(), "frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(&md5_hex(frame), want, "frame {i} md5");
    }
}

#[test]
fn prores_raw_truncated_never_panics() {
    let packets = split_packets(&asset("prores_raw", "prores_raw_packets.bin"));
    let mut dec = prores_open();
    for pkt in &packets {
        for cut in 0..pkt.len().min(64) {
            let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
            let _ = dec.receive_frame();
        }
        // every prefix at a coarse stride, plus bit flips in the header
        let mut cut = 0;
        while cut < pkt.len() {
            let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
            let _ = dec.receive_frame();
            cut += 17;
        }
        let mut flipped = pkt.clone();
        for (i, b) in flipped.iter_mut().enumerate().take(96) {
            *b ^= ((i * 37 + 1) & 0xff) as u8;
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&flipped)));
        let _ = dec.receive_frame();
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ---------------------------------------------------------------- mathtables

use rustmpeg_codecs_video::mathtables::{
    FF_CROP_TAB, FF_INVERSE, FF_LOG2_RUN, FF_SQRT_TAB, FF_SQUARE_TAB, FF_ZIGZAG_DIRECT,
    FF_ZIGZAG_SCAN, MAX_NEG_CROP,
};

fn nums<T: std::str::FromStr>(s: &str) -> Vec<T> {
    s.split_whitespace().map(|t| t.parse().ok().unwrap()).collect()
}

#[test]
fn mathtables_match_c() {
    let txt = String::from_utf8(asset("mathtables", "mathtables_golden.txt")).unwrap();
    let mut checked = 0usize;
    for line in txt.lines() {
        let (name, rest) = line.split_once(' ').unwrap();
        match name {
            "square" => {
                let want: Vec<u32> = nums(rest);
                assert_eq!(want.len(), 512);
                assert_eq!(&FF_SQUARE_TAB[..], &want[..]);
                checked += want.len();
            }
            "inverse" => {
                let want: Vec<u32> = nums(rest);
                assert_eq!(want.len(), 257);
                assert_eq!(&FF_INVERSE[..], &want[..]);
                checked += want.len();
            }
            "sqrt" => {
                let want: Vec<u8> = nums(rest);
                assert_eq!(want.len(), 256);
                assert_eq!(&FF_SQRT_TAB[..], &want[..]);
                checked += want.len();
            }
            "crop" => {
                let want: Vec<u8> = nums(rest);
                assert_eq!(want.len(), 256 + 2 * 1024);
                assert_eq!(&FF_CROP_TAB[..], &want[..]);
                checked += want.len();
            }
            "zigzag_direct" => {
                let want: Vec<u8> = nums(rest);
                assert_eq!(&FF_ZIGZAG_DIRECT[..], &want[..]);
                checked += want.len();
            }
            "zigzag_scan" => {
                let want: Vec<u8> = nums(rest);
                assert_eq!(&FF_ZIGZAG_SCAN[..], &want[..]);
                checked += want.len();
            }
            "log2_run" => {
                let want: Vec<u8> = nums(rest);
                assert_eq!(&FF_LOG2_RUN[..], &want[..]);
                checked += want.len();
            }
            other => panic!("unexpected golden table {other}"),
        }
    }
    assert_eq!(checked, 512 + 257 + 256 + 256 + 2048 + 64 + 17 + 41);
}

#[test]
fn mathtables_properties() {
    // ff_crop_tab[i] == av_clip_uint8(i - MAX_NEG_CROP)
    for (i, &v) in FF_CROP_TAB.iter().enumerate() {
        let x = i as i32 - MAX_NEG_CROP as i32;
        let want = x.clamp(0, 255) as u8;
        assert_eq!(v, want, "crop {i}");
    }
    // a * ff_inverse[b] >> 32 == a / b in the documented range.
    for b in 2u64..=256 {
        for a in [0u64, 1, 2, 3, 16909558, 1234567, b * 977] {
            let got = (a.wrapping_mul(u64::from(FF_INVERSE[b as usize])) >> 32) as u64;
            assert_eq!(got, a / b, "inverse a={a} b={b}");
        }
    }
    // ff_sqrt_tab is a monotone approximation of 16*sqrt(i) (the C table
    // rounds up in places, so the exact formula is not reproducible).
    for i in 1..FF_SQRT_TAB.len() {
        assert!(FF_SQRT_TAB[i] >= FF_SQRT_TAB[i - 1], "sqrt monotone {i}");
    }
    assert_eq!(FF_SQRT_TAB[255], 255);
    // ff_square_tab is symmetric around 256.
    for i in 0..256 {
        if i > 0 { assert_eq!(FF_SQUARE_TAB[i], FF_SQUARE_TAB[512 - i]); }
        assert_eq!(FF_SQUARE_TAB[i], ((256 - i as i64) * (256 - i as i64)) as u32);
    }
}

// ------------------------------------------------------------- reverse table

#[test]
fn reverse_matches_c() {
    use rustmpeg_codecs_video::reverse::FF_REVERSE;
    let txt = String::from_utf8(asset("reverse", "reverse_golden.txt")).unwrap();
    let want: Vec<u8> = nums(&txt);
    assert_eq!(want.len(), 256);
    assert_eq!(&FF_REVERSE[..], &want[..]);
    for (i, &v) in FF_REVERSE.iter().enumerate() {
        assert_eq!(v, (i as u8).reverse_bits());
    }
}

// ---------------------------------------------------------------- h2645data

#[test]
fn h2645data_matches_c() {
    use rustmpeg_codecs_video::h2645data::FF_H2645_PIXEL_ASPECT;
    let txt = String::from_utf8(asset("h2645data", "h2645data_golden.txt")).unwrap();
    let want: Vec<u32> = nums(&txt);
    assert_eq!(want.len(), 34);
    for i in 0..17 {
        assert_eq!(FF_H2645_PIXEL_ASPECT[i].num, want[2 * i] as i32, "aspect {i} num");
        assert_eq!(FF_H2645_PIXEL_ASPECT[i].den, want[2 * i + 1] as i32, "aspect {i} den");
    }
}
