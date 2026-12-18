//! Oracle batch 10: `rtv1` (and the other batch-10 codecs below) against
//! system FFmpeg 9.1 (`-cpuflags 0`).
//!
//! RTV1 has no encoder in FFmpeg, so the fixtures in `tests/rtv1/` are
//! handcrafted packets wrapped in a minimal AVI (`RTV1` fourcc) and decoded
//! with ffmpeg 9.1; the reference frames are its packed `rawvideo` output.
//! `-cpuflags 0` disables every SIMD path in the oracle.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};

fn md5_hex(data: &[u8]) -> String {
    AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn inflate(z: &[u8]) -> Vec<u8> {
    inflate_zlib(z).expect("zlib reference data")
}

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn asset_text(dir: &str, name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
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

/// Packs the visible part of every plane (row-major, no stride padding),
/// matching the oracle's `rawvideo` muxer output.
fn pack_frame(f: &AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..h {
            let row = if ls == 0 { 0 } else { y * ls };
            out.extend_from_slice(&plane[row..row + w]);
        }
    }
    out
}

fn assert_eq_bytes(name: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let lo = i.saturating_sub(8);
        let hi = (i + 8).min(got.len());
        panic!(
            "{name}: first mismatch at {i}: got {:?} want {:?}\n got[{lo}..{hi}]={:?}\nwant[{lo}..{hi}]={:?}",
            got[i], want[i], &got[lo..hi], &want[lo..hi]
        );
    }
}

// -------------------------------------------------------------------- RTV1

#[test]
fn rtv1_handcrafted_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RTV1;
    use rustmpeg_codecs_video::Rtv1Decoder;

    let packets = split_packets(&asset("rtv1", "rtv1_packets.bin"));
    assert_eq!(packets.len(), 4);
    let expected = hex_bytes(&asset_text("rtv1", "rtv1_frames_16x12.hex"));
    let expected_odd = hex_bytes(&asset_text("rtv1", "rtv1_frame_10x6.hex"));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_RTV1);
    par.width = 16;
    par.height = 12;
    let mut dec = Rtv1Decoder::new();
    dec.open(&par).unwrap();

    let mut got = Vec::new();
    for pkt in &packets[..3] {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (16, 12));
        got.extend(pack_frame(&f, &[(0, 16 * 4, 12)]));
    }
    assert_eq_bytes("16x12 frames", &got, &expected);

    dec.send_packet(Some(&AVPacket::new(&packets[3]))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (10, 6));
    assert_eq_bytes("10x6 frame", &pack_frame(&f, &[(0, 10 * 4, 6)]), &expected_odd);

    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn rtv1_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RTV1;
    use rustmpeg_codecs_video::Rtv1Decoder;

    let packets = split_packets(&asset("rtv1", "rtv1_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_RTV1);
    par.width = 16;
    par.height = 12;
    let mut dec = Rtv1Decoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 4, 8, 15, 16, 17, 21, 22, 23, 24, 40, 64, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

#[test]
fn rtv1_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RTV1;
    use rustmpeg_codecs_video::Rtv1Decoder;

    let mut state = 0x9E37_79B9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_RTV1);
    par.width = 16;
    par.height = 12;
    let mut dec = Rtv1Decoder::new();
    dec.open(&par).unwrap();
    for round in 0..300 {
        let len = (next() % 300) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        if round % 3 == 0 && pkt.len() >= 16 {
            pkt[0..4].copy_from_slice(b"DXT1");
            pkt[8] = 16;
            pkt[12] = 12;
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

// ---------------------------------------------------------------------- DV

/// Decodes one embedded DV fixture and checks every frame against the
/// oracle MD5 (packed `rawvideo`, no stride padding) plus a byte prefix of
/// the first frame for diagnostics.
fn dv_case(name: &str, width: i32, height: i32, planes: &[(usize, usize, usize)], frame_size: usize) {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
    use rustmpeg_codecs_video::DvDecoder;

    let packets = split_packets(&inflate(&asset("dv", &format!("{name}_packets.bin.z"))));
    let expected: Vec<String> = asset_text("dv", &format!("{name}_frames.md5"))
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let prefix = hex_bytes(&asset_text("dv", &format!("{name}_ref_prefix.hex")));
    assert_eq!(packets.len(), expected.len(), "{name}: packet count");

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
    par.width = width;
    par.height = height;
    let mut dec = DvDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width, f.height), (width, height));
            frames.push(pack_frame(&f, planes));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len(), "{name}: frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(frame.len(), frame_size, "{name}: frame {i} size");
        assert_eq!(&md5_hex(frame), want, "{name}: frame {i} md5");
    }
    assert_eq!(&frames[0][..prefix.len()], prefix.as_slice(), "{name}: prefix");
}

#[test]
fn dv_ntsc_411_exact() {
    dv_case("ntsc_411", 720, 480, &[(0, 720, 480), (1, 180, 480), (2, 180, 480)], 720 * 480 + 2 * 180 * 480);
}

#[test]
fn dv_pal_420_exact() {
    dv_case("pal_420", 720, 576, &[(0, 720, 576), (1, 360, 288), (2, 360, 288)], 720 * 576 + 2 * 360 * 288);
}

#[test]
fn dv_pal_411_exact() {
    dv_case("pal_411", 720, 576, &[(0, 720, 576), (1, 180, 576), (2, 180, 576)], 720 * 576 + 2 * 180 * 576);
}

#[test]
fn dv_ntsc_422_exact() {
    dv_case("ntsc_422", 720, 480, &[(0, 720, 480), (1, 360, 480), (2, 360, 480)], 720 * 480 + 2 * 360 * 480);
}

#[test]
fn dv_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
    use rustmpeg_codecs_video::DvDecoder;

    let packets = split_packets(&inflate(&asset("dv", "ntsc_411_packets.bin.z")));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
    par.width = 720;
    par.height = 480;
    let mut dec = DvDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 79, 80, 479, 480, 481, 1000, 11999, 60000, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

#[test]
fn dv_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
    use rustmpeg_codecs_video::DvDecoder;

    let mut state = 0x1357_9BDFu32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_DVVIDEO);
    par.width = 720;
    par.height = 480;
    let mut dec = DvDecoder::new();
    dec.open(&par).unwrap();
    for round in 0..40 {
        let len = 1 + (next() % 130000) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        // Occasionally make a random-but-valid looking DV header.
        if round % 4 == 0 && pkt.len() > 480 {
            pkt[3] &= 0x7f;
            pkt[80 * 5 + 48 + 3] &= 0x1f;
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

// ------------------------------------------------------------------- SHEER

#[test]
fn sheer_ybyr_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
    use rustmpeg_codecs_video::SheerVideoDecoder;

    const W: usize = 320;
    const H: usize = 240;
    let cw = W / 2;
    let frame_size = W * H + 2 * cw * H;

    let packets = split_packets(&inflate(&asset("sheer", "ybyr_packets.bin.z")));
    let expected: Vec<String> = asset_text("sheer", "ybyr_frames.md5")
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let prefix = hex_bytes(&asset_text("sheer", "ybyr_ref_prefix.hex"));
    assert_eq!(packets.len(), expected.len());

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = SheerVideoDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (W, H));
            frames.push(pack_frame(&f, &[(0, W, H), (1, cw, H), (2, cw, H)]));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len());
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(frame.len(), frame_size, "sheer frame {i} size");
        assert_eq!(&md5_hex(frame), want, "sheer frame {i} md5");
    }
    assert_eq!(&frames[0][..prefix.len()], prefix.as_slice(), "sheer prefix");
}

#[test]
fn sheer_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
    use rustmpeg_codecs_video::SheerVideoDecoder;

    let packets = split_packets(&inflate(&asset("sheer", "ybyr_packets.bin.z")));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
    par.width = 320;
    par.height = 240;
    let mut dec = SheerVideoDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 4, 16, 20, 21, 22, 100, 1000, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

#[test]
fn sheer_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
    use rustmpeg_codecs_video::SheerVideoDecoder;

    let mut state = 0x2468_ACE0u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
    par.width = 320;
    par.height = 240;
    let mut dec = SheerVideoDecoder::new();
    dec.open(&par).unwrap();
    for round in 0..200 {
        let len = (next() % 5000) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        if round % 3 == 0 && pkt.len() >= 20 {
            pkt[0..4].copy_from_slice(b"Shir");
            pkt[16..20].copy_from_slice(b"YbYr");
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

#[test]
fn sheer_unsupported_format_declined() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
    use rustmpeg_codecs_video::SheerVideoDecoder;

    let mut pkt = vec![0u8; 64];
    pkt[0..4].copy_from_slice(b"Shir");
    pkt[16..20].copy_from_slice(b"RGB ");
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
    par.width = 16;
    par.height = 16;
    let mut dec = SheerVideoDecoder::new();
    dec.open(&par).unwrap();
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap_err(),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );
}
