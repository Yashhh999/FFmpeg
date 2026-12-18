//! Oracle batch 6: `dsicinvideo`, `cllc`, `eatqi` and `truemotion1`
//! decoders against system FFmpeg 9.1 (`-cpuflags 0`) on FATE samples.
//!
//! Assets live under `tests/<codec>/`:
//! - `<name>_packets.bin`: `u32 count`, `count` x `u32 size`, raw packet bytes
//!   (the exact payloads the demuxer fed the decoder).
//! - `<name>_ref.bin.z`: zlib-compressed concatenation of the oracle's
//!   rawvideo frames (`ffmpeg -cpuflags 0 -i sample -map 0:v:0 -f rawvideo`).
//!   PAL8 frames are `width*height` index bytes followed by the 1024-byte
//!   palette plane.
//! - `meta.txt`: sample provenance and the ffprobe stream parameters.
//!
//! Prefixes are limited to the first N frames of each sample to keep the
//! repository small; the prefix length is asserted against the asset:
//!
//! | test        | FATE sample                              | format        | frames |
//! |-------------|------------------------------------------|---------------|--------|
//! | dsicin      | `delphine-cin/LOGO-partial.CIN`           | 320x160 pal8  | 92 (all) |
//! | cllc argb   | `cllc/sample-cllc-argb.avi`               | 1280x720 argb | 2      |
//! | cllc rgb    | `cllc/sample-cllc-rgb.avi`                | 640x480 rgb24 | 2      |
//! | cllc yuy2   | `cllc/sample-cllc-yuy2-noblock.avi`       | 640x480 yuv422p | 2    |
//! | eatqi       | `ea-wve/networkBackbone-partial.wve`      | 400x192 yuv420p | 26   |
//! | tm1 phant   | `duck/phant2-940.duk`                     | 320x168 rgb555 | 6     |
//! | tm1 sonic   | `duck/sonic3dblast_intro-partial.avi`     | 144x160 bgr0  | 6      |

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_CLLC, AV_CODEC_ID_DSICINVIDEO, AV_CODEC_ID_TQI, AV_CODEC_ID_TRUEMOTION1,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::{CllcDecoder, DsicinVideoDecoder, EatqiDecoder, TrueMotion1Decoder};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_ARGB, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB555, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P,
};
use rustmpeg_util::{AVERROR_EOF, AVPacket};

/// `AV_PIX_FMT_0RGB32` on a little-endian host (`AV_PIX_FMT_BGR0`).
const AV_PIX_FMT_BGR0: i32 = 121;

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Split `u32 count`, `count` x `u32 size`, payload blob.
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4, "packet blob too short");
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    assert!(blob.len() >= 4 + 4 * count, "packet blob truncated");
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::with_capacity(count);
    for s in sizes {
        assert!(off + s <= blob.len(), "packet payload truncated");
        out.push(blob[off..off + s].to_vec());
        off += s;
    }
    assert_eq!(off, blob.len(), "trailing packet bytes");
    out
}

fn inflate(z: &[u8]) -> Vec<u8> {
    inflate_zlib(z).expect("zlib reference data")
}

fn assert_bytes_eq(what: &str, ours: &[u8], reference: &[u8]) {
    if ours != reference {
        let mism: Vec<usize> = ours
            .iter()
            .zip(reference.iter())
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        let pos = mism.first().copied().unwrap_or(0);
        let shown: Vec<String> = mism
            .iter()
            .take(24)
            .map(|&i| format!("{i}:{}/{}", ours[i], reference[i]))
            .collect();
        panic!(
            "{what}: {} mismatches, first {shown:?} (our@pos={} ref@pos={})",
            mism.len(),
            ours.get(pos).copied().unwrap_or(0),
            reference.get(pos).copied().unwrap_or(0),
        );
    }
}

fn par(codec_id: i32, w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(0, codec_id);
    p.width = w;
    p.height = h;
    p
}

// -------------------------------------------------------------- dsicinvideo

#[test]
fn dsicin_logo_prefix_is_pixel_exact() {
    const W: usize = 320;
    const H: usize = 160;
    const FRAME: usize = W * H + 1024;
    let packets = split_packets(&asset("dsicin", "dsicin_logo_packets.bin"));
    let reference = inflate(&asset("dsicin", "dsicin_logo_ref.bin.z"));
    assert_eq!(packets.len(), 92);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = DsicinVideoDecoder::new();
    dec.open(&par(AV_CODEC_ID_DSICINVIDEO, W as i32, H as i32))
        .unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "frame {i} format");
        assert_eq!((f.width, f.height), (W as i32, H as i32), "frame {i} dims");
        assert_eq!(f.plane(1).len(), 1024, "frame {i} palette size");
        let mut got = Vec::with_capacity(FRAME);
        got.extend_from_slice(f.plane(0));
        got.extend_from_slice(f.plane(1));
        assert_bytes_eq(
            &format!("dsicin frame {i}"),
            &got,
            &reference[i * FRAME..(i + 1) * FRAME],
        );
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

// --------------------------------------------------------------------- cllc

fn check_cllc(
    name: &str,
    w: usize,
    h: usize,
    fmt: i32,
    plane_dims: &[(usize, usize)],
    packets_file: &str,
    ref_file: &str,
) {
    let packets = split_packets(&asset("cllc", packets_file));
    let reference = inflate(&asset("cllc", ref_file));
    let frame_size: usize = plane_dims.iter().map(|&(pw, ph)| pw * ph).sum();
    assert_eq!(packets.len(), 2, "{name}: packet count");
    assert_eq!(
        reference.len(),
        packets.len() * frame_size,
        "{name}: ref size"
    );

    let mut dec = CllcDecoder::new();
    dec.open(&par(AV_CODEC_ID_CLLC, w as i32, h as i32))
        .unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, fmt, "{name}: frame {i} format");
        assert_eq!(
            (f.width, f.height),
            (w as i32, h as i32),
            "{name}: frame {i} dims"
        );
        let mut got = Vec::with_capacity(frame_size);
        for (p, &(pw, ph)) in plane_dims.iter().enumerate() {
            let stride = f.linesize[p] as usize;
            for row in 0..ph {
                got.extend_from_slice(&f.plane(p)[row * stride..row * stride + pw]);
            }
        }
        assert_bytes_eq(
            &format!("{name} frame {i}"),
            &got,
            &reference[i * frame_size..(i + 1) * frame_size],
        );
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn cllc_argb_prefix_is_pixel_exact() {
    check_cllc(
        "cllc argb",
        1280,
        720,
        AV_PIX_FMT_ARGB,
        &[(1280 * 4, 720)],
        "cllc_argb_packets.bin",
        "cllc_argb_ref.bin.z",
    );
}

#[test]
fn cllc_rgb24_prefix_is_pixel_exact() {
    check_cllc(
        "cllc rgb24",
        640,
        480,
        AV_PIX_FMT_RGB24,
        &[(640 * 3, 480)],
        "cllc_rgb_packets.bin",
        "cllc_rgb_ref.bin.z",
    );
}

#[test]
fn cllc_yuv422_prefix_is_pixel_exact() {
    check_cllc(
        "cllc yuv422",
        640,
        480,
        AV_PIX_FMT_YUV422P,
        &[(640, 480), (320, 480), (320, 480)],
        "cllc_yuy2_packets.bin",
        "cllc_yuy2_ref.bin.z",
    );
}

// -------------------------------------------------------------------- eatqi

#[test]
fn eatqi_wve_prefix_is_pixel_exact() {
    const W: usize = 400;
    const H: usize = 192;
    const CW: usize = 200;
    const CH: usize = 96;
    const FRAME: usize = W * H + 2 * CW * CH;
    let packets = split_packets(&asset("eatqi", "eatqi_wve_packets.bin"));
    let reference = inflate(&asset("eatqi", "eatqi_wve_ref.bin.z"));
    assert_eq!(packets.len(), 26);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = EatqiDecoder::new();
    dec.open(&par(AV_CODEC_ID_TQI, W as i32, H as i32)).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV420P, "frame {i} format");
        assert_eq!((f.width, f.height), (W as i32, H as i32), "frame {i} dims");
        let mut got = Vec::with_capacity(FRAME);
        for (p, &(pw, ph)) in [(W, H), (CW, CH), (CW, CH)].iter().enumerate() {
            let stride = f.linesize[p] as usize;
            for row in 0..ph {
                got.extend_from_slice(&f.plane(p)[row * stride..row * stride + pw]);
            }
        }
        assert_bytes_eq(
            &format!("eatqi frame {i}"),
            &got,
            &reference[i * FRAME..(i + 1) * FRAME],
        );
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

// ------------------------------------------------ never-panic (truncation)

fn truncation_lengths(full: usize) -> Vec<usize> {
    let mut v = vec![
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100,
    ];
    v.push(full / 2);
    v.push(full.saturating_sub(2));
    v.push(full.saturating_sub(1));
    v.push(full);
    v.retain(|&n| n <= full);
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn batch6_truncated_inputs_never_panic() {
    // dsicinvideo: every truncation of the first packets.
    let packets = split_packets(&asset("dsicin", "dsicin_logo_packets.bin"));
    for pkt in packets.iter().take(4) {
        for len in truncation_lengths(pkt.len()) {
            let mut dec = DsicinVideoDecoder::new();
            dec.open(&par(AV_CODEC_ID_DSICINVIDEO, 320, 160)).unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..len])));
            let _ = dec.receive_frame();
            let _ = dec.send_packet(None);
            let _ = dec.receive_frame();
        }
    }

    // cllc: truncations of every format's first packet.
    for (packets_file, w, h) in [
        ("cllc_argb_packets.bin", 1280, 720),
        ("cllc_rgb_packets.bin", 640, 480),
        ("cllc_yuy2_packets.bin", 640, 480),
    ] {
        let packets = split_packets(&asset("cllc", packets_file));
        for len in truncation_lengths(packets[0].len()) {
            let mut dec = CllcDecoder::new();
            dec.open(&par(AV_CODEC_ID_CLLC, w, h)).unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&packets[0][..len])));
            let _ = dec.receive_frame();
        }
        // Garbage that still has a valid INFO header is handled too.
        let mut garbage = packets[0].clone();
        for b in garbage.iter_mut().skip(8) {
            *b = 0xA5;
        }
        let mut dec = CllcDecoder::new();
        dec.open(&par(AV_CODEC_ID_CLLC, w, h)).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&garbage)));
        let _ = dec.receive_frame();
    }

    // eatqi: truncations of the first packets.
    let packets = split_packets(&asset("eatqi", "eatqi_wve_packets.bin"));
    for pkt in packets.iter().take(3) {
        for len in truncation_lengths(pkt.len()) {
            let mut dec = EatqiDecoder::new();
            dec.open(&par(AV_CODEC_ID_TQI, 400, 192)).unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..len])));
            let _ = dec.receive_frame();
        }
    }
}

#[test]
fn batch6_open_rejects_bad_dimensions() {
    assert_eq!(
        DsicinVideoDecoder::new()
            .open(&par(AV_CODEC_ID_DSICINVIDEO, 0, 160))
            .unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
    assert_eq!(
        CllcDecoder::new()
            .open(&par(AV_CODEC_ID_CLLC, 640, 0))
            .unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

// -------------------------------------------------------------- truemotion1

fn check_truemotion1(
    name: &str,
    w: usize,
    h: usize,
    fmt: i32,
    bpp: usize,
    packets_file: &str,
    ref_file: &str,
) {
    let packets = split_packets(&asset("truemotion1", packets_file));
    let reference = inflate(&asset("truemotion1", ref_file));
    let frame_size = w * bpp * h;
    assert_eq!(packets.len(), 6, "{name}: packet count");
    assert_eq!(
        reference.len(),
        packets.len() * frame_size,
        "{name}: ref size"
    );

    let mut p = par(AV_CODEC_ID_TRUEMOTION1, w as i32, h as i32);
    p.format = fmt;
    let mut dec = TrueMotion1Decoder::new();
    dec.open(&p).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, fmt, "{name}: frame {i} format");
        assert_eq!(
            (f.width, f.height),
            (w as i32, h as i32),
            "{name}: frame {i} dims"
        );
        let stride = f.linesize[0] as usize;
        assert!(stride >= w * bpp, "{name}: stride {stride}");
        let mut got = Vec::with_capacity(frame_size);
        for row in 0..h {
            got.extend_from_slice(&f.plane(0)[row * stride..row * stride + w * bpp]);
        }
        assert_bytes_eq(
            &format!("{name} frame {i}"),
            &got,
            &reference[i * frame_size..(i + 1) * frame_size],
        );
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn truemotion1_phant2_16bit_prefix_is_pixel_exact() {
    check_truemotion1(
        "tm1 phant2",
        320,
        168,
        AV_PIX_FMT_RGB555,
        2,
        "tm1_phant_packets.bin",
        "tm1_phant_ref.bin.z",
    );
}

#[test]
fn truemotion1_sonic_24bit_prefix_is_pixel_exact() {
    check_truemotion1(
        "tm1 sonic",
        144,
        160,
        AV_PIX_FMT_BGR0,
        4,
        "tm1_sonic_packets.bin",
        "tm1_sonic_ref.bin.z",
    );
}

#[test]
fn truemotion1_truncated_inputs_never_panic() {
    for (packets_file, w, h, fmt) in [
        ("tm1_phant_packets.bin", 320, 168, AV_PIX_FMT_RGB555),
        ("tm1_sonic_packets.bin", 144, 160, AV_PIX_FMT_BGR0),
    ] {
        let packets = split_packets(&asset("truemotion1", packets_file));
        for pkt in packets.iter().take(3) {
            for len in truncation_lengths(pkt.len()) {
                let mut p = par(AV_CODEC_ID_TRUEMOTION1, w, h);
                p.format = fmt;
                let mut dec = TrueMotion1Decoder::new();
                dec.open(&p).unwrap();
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..len])));
                let _ = dec.receive_frame();
            }
        }
    }
}
