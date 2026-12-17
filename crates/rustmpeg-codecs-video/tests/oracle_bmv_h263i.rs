//! Oracle tests for the BMV video (`bmvvideo.c`) and Intel H.263
//! (`intelh263dec.c`) decoders against system ffmpeg 9.1.
//!
//! BMV sample: FATE `bmv/SURFING-partial.BMV` (Discworld II), 640x429 PAL8.
//! The FATE file is truncated mid-packet after 21 complete frames; this test
//! covers the first 3 frames (documented prefix) to keep the fixture small.
//! (All 21 complete frames were verified pixel-exact locally during
//! development.) In those frames the packet type exercises the audio-blob
//! skip, the palette and the intra (`scr_off = -640`) / zero-offset screen
//! copies. `BMV_SCROLL` (and thus the backward-direction RLE path) and
//! `BMV_COMMAND` never occur in this sample - they are ported but not
//! oracle-covered.
//!
//! H.263i sample: the FATE suite has no h263i sample (fate-suite.ffmpeg.org
//! checked Dec 2026), so `samples.ffmpeg.org/V-codecs/I263/i263.avi`
//! (352x240, 200 packets) is used instead. The first 12 packets are
//! embedded: 6 real frames plus the 8-byte dummy frames the Intel header
//! parser skips (`FRAME_SKIPPED`). The real frames are P pictures in
//! PB-frame mode (Annex G/M), so the PB macroblock path is exercised.
//! The reference is the oracle's raw decode of those 6 frames. (All 100
//! frames of the sample were verified pixel-exact locally during
//! development.)
//!
//! Reference files are the oracle output in the codec's native pixel format
//! (`-pix_fmt pal8` / `yuv420p -f rawvideo`, `-fps_mode passthrough`), so the
//! comparison is byte-exact per plane.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_BMV_VIDEO, AV_CODEC_ID_H263I, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::bmvvideo::BmvDecoder;
use rustmpeg_codecs_video::intelh263dec::H263iDecoder;
use rustmpeg_util::{pixfmt::AV_PIX_FMT_PAL8, AVPacket};

const BMV_W: usize = 640;
const BMV_H: usize = 429;

fn bmv_packets() -> [&'static [u8]; 3] {
    [
        include_bytes!("bmv/pkt0.bin"),
        include_bytes!("bmv/pkt1.bin"),
        include_bytes!("bmv/pkt2.bin"),
    ]
}

fn h263i_packets() -> [&'static [u8]; 12] {
    [
        include_bytes!("h263i/pkt0.bin"),
        include_bytes!("h263i/pkt1.bin"),
        include_bytes!("h263i/pkt2.bin"),
        include_bytes!("h263i/pkt3.bin"),
        include_bytes!("h263i/pkt4.bin"),
        include_bytes!("h263i/pkt5.bin"),
        include_bytes!("h263i/pkt6.bin"),
        include_bytes!("h263i/pkt7.bin"),
        include_bytes!("h263i/pkt8.bin"),
        include_bytes!("h263i/pkt9.bin"),
        include_bytes!("h263i/pkt10.bin"),
        include_bytes!("h263i/pkt11.bin"),
    ]
}

/// BMV oracle: 3 frames, pixel plane + palette, byte-exact.
#[test]
fn bmv_fate_prefix_pixel_exact() {
    let want = include_bytes!("bmv/ref_pal8.raw");
    let frame_size = BMV_W * BMV_H + 1024;
    assert_eq!(want.len(), 3 * frame_size);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BMV_VIDEO);
    par.width = BMV_W as i32;
    par.height = BMV_H as i32;
    par.format = AV_PIX_FMT_PAL8;
    let mut d = BmvDecoder::new();
    d.open(&par).unwrap();

    for (fi, pkt) in bmv_packets().iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!((f.width, f.height), (BMV_W as i32, BMV_H as i32));

        let wf = &want[fi * frame_size..(fi + 1) * frame_size];
        let (want_pix, want_pal) = wf.split_at(BMV_W * BMV_H);

        let ls = f.linesize[0] as usize;
        let plane = f.plane(0);
        assert!(ls >= BMV_W);
        for y in 0..BMV_H {
            assert_eq!(
                &plane[y * ls..y * ls + BMV_W],
                &want_pix[y * BMV_W..(y + 1) * BMV_W],
                "frame {fi} luma row {y}"
            );
        }
        assert_eq!(f.plane(1), want_pal, "frame {fi} palette");
    }
}

/// H.263i oracle: first 12 packets of i263.avi -> 6 frames, yuv420p exact.
#[test]
fn h263i_i263_prefix_pixel_exact() {
    let want = include_bytes!("h263i/ref_yuv420p.raw");
    let w = 352usize;
    let h = 240usize;
    let frame_size = w * h * 3 / 2;
    assert_eq!(want.len(), 6 * frame_size);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H263I);
    par.width = w as i32;
    par.height = h as i32;
    let mut d = H263iDecoder::new();
    d.open(&par).unwrap();

    let mut nframes = 0usize;
    for pkt in h263i_packets() {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let Ok(f) = d.receive_frame() else { continue };
        assert_eq!((f.width, f.height), (w as i32, h as i32));
        let want_frame = &want[nframes * frame_size..(nframes + 1) * frame_size];
        let mut out = Vec::with_capacity(frame_size);
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                out.extend_from_slice(&plane[y * ls..y * ls + pw]);
            }
        }
        let mut first_bad = None;
        for (i, (&a, &b)) in out.iter().zip(want_frame.iter()).enumerate() {
            if a != b {
                first_bad = Some((i, a, b));
                break;
            }
        }
        assert_eq!(
            first_bad, None,
            "h263i frame {nframes} differs at {:?}",
            first_bad
        );
        nframes += 1;
    }
    assert_eq!(nframes, 6);
}

/// The `format < 6` header path: for those formats the Intel picture header
/// is bit-identical to the ITU-T H.263 one, so an ordinary H.263 QCIF stream
/// decodes to the same picture through `H263iDecoder`. The reference is the
/// existing oracle-verified H.263 decode of the same packets.
#[test]
fn h263i_v1_header_matches_h263() {
    fn hex_bytes(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
            .collect()
    }

    let w = 176usize;
    let h = 144usize;
    let fsize = w * h * 3 / 2;
    let want_raw = hex_bytes(include_str!("h263_ref.hex").trim());
    let pkts: Vec<Vec<u8>> = include_str!("h263_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| hex_bytes(l.trim()))
        .collect();
    assert_eq!(want_raw.len(), 3 * fsize);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H263I);
    par.width = w as i32;
    par.height = h as i32;
    let mut d = H263iDecoder::new();
    d.open(&par).unwrap();

    for (fi, pkt) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!((f.width as usize, f.height as usize), (w, h));
        let want = &want_raw[fi * fsize..(fi + 1) * fsize];
        let mut out = Vec::with_capacity(fsize);
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                out.extend_from_slice(&plane[y * ls..y * ls + pw]);
            }
        }
        assert_eq!(out, want, "h263i (v1 header) frame {fi}");
    }
}

/// Deterministic LCG for garbage input.
fn lcg(seed: &mut u64) -> u8 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) as u8
}

/// Truncated / garbage BMV packets must never panic (any Err is fine).
#[test]
fn bmv_truncated_garbage_never_panics() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BMV_VIDEO);
    par.width = BMV_W as i32;
    par.height = BMV_H as i32;
    let mut d = BmvDecoder::new();
    d.open(&par).unwrap();

    let full: &[u8] = include_bytes!("bmv/pkt0.bin");
    let mut lens: Vec<usize> = (0..=96).collect();
    lens.extend((97..full.len()).step_by(4093));
    lens.push(full.len() - 1);
    for l in lens {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..l])));
        let _ = d.receive_frame();
    }

    let mut seed = 0x1234_5678_9abc_def0u64;
    for len in 0..256 {
        let data: Vec<u8> = (0..len).map(|_| lcg(&mut seed)).collect();
        let _ = d.send_packet(Some(&AVPacket::new(&data)));
        let _ = d.receive_frame();
    }

    // Header fields pointing past the end (audio blobs / command / palette /
    // scroll offset) must be rejected, not panic.
    let mut seed = 0xdead_beef_cafe_babeu64;
    for len in 1..64 {
        let mut data: Vec<u8> = (0..len).map(|_| lcg(&mut seed)).collect();
        data[0] = 0x3f; // audio | palette | command | scroll | intra bits
        let _ = d.send_packet(Some(&AVPacket::new(&data)));
        let _ = d.receive_frame();
    }
}

/// Truncated / garbage H.263i packets must never panic (any Err is fine).
#[test]
fn h263i_truncated_garbage_never_panics() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H263I);
    par.width = 352;
    par.height = 240;
    let mut d = H263iDecoder::new();
    d.open(&par).unwrap();

    let full: &[u8] = include_bytes!("h263i/pkt0.bin");
    let mut lens: Vec<usize> = (0..=128).collect();
    lens.extend((129..full.len()).step_by(257));
    lens.push(full.len() - 1);
    for l in lens {
        let _ = d.send_packet(Some(&AVPacket::new(&full[..l])));
        let _ = d.receive_frame();
    }

    let mut seed = 0x0bad_5eed_0bad_5eedu64;
    for len in 0..256 {
        let data: Vec<u8> = (0..len).map(|_| lcg(&mut seed)).collect();
        let _ = d.send_packet(Some(&AVPacket::new(&data)));
        let _ = d.receive_frame();
    }

    // 8-byte dummy frame marker followed by half a dummy frame.
    let dummy = [0u8; 8];
    let _ = d.send_packet(Some(&AVPacket::new(&dummy)));
    let _ = d.receive_frame();
    let _ = d.send_packet(Some(&AVPacket::new(&dummy[..4])));
    let _ = d.receive_frame();
}
