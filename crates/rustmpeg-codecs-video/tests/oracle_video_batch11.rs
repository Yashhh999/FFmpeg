//! Oracle batch 11: `vp5`, `vp6`/`vp6f`, and `mjpegb` against system FFmpeg
//! 9.1 (`-cpuflags 0`; `-idct simple` for the MJPEG-B references, whose
//! scan decoder this port's IDCT mirrors).
//!
//! Fixtures under `tests/<codec>/` were produced once from the FATE samples
//! with the system ffmpeg; the tests themselves never invoke ffmpeg.
//! `packets.bin` is `u32 count`, `count` x `u32 size`, then the payload blob;
//! `frames.md5` is one MD5 per decoded frame of the packed planes.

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

// --------------------------------------------------------------------- VP5

#[test]
fn vp5_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP5;
    use rustmpeg_codecs_video::Vp5Decoder;

    let packets = split_packets(&asset("vp5", "packets.bin"));
    let expected: Vec<String> = asset_text("vp5", "frames.md5")
        .split_whitespace()
        .map(str::to_owned)
        .collect();

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VP5);
    par.width = 512;
    par.height = 304;
    let mut dec = Vp5Decoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width, f.height), (512, 304));
            frames.push(pack_frame(
                &f,
                &[(0, 512, 304), (1, 256, 152), (2, 256, 152)],
            ));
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
fn vp5_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP5;
    use rustmpeg_codecs_video::Vp5Decoder;

    let packets = split_packets(&asset("vp5", "packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VP5);
    par.width = 512;
    par.height = 304;
    let mut dec = Vp5Decoder::new();
    dec.open(&par).unwrap();
    for pkt in packets.iter().step_by(17) {
        for cut in [0usize, 1, 4, 8, 16, 32, 100, pkt.len() / 2, pkt.len() - 1] {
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
fn vp5_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP5;
    use rustmpeg_codecs_video::Vp5Decoder;

    let mut state = 0x5EED_1234u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VP5);
    par.width = 64;
    par.height = 64;
    let mut dec = Vp5Decoder::new();
    dec.open(&par).unwrap();
    for _round in 0..300 {
        let len = (next() % 400) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

// --------------------------------------------------------------------- VP6

fn vp6_case(dir: &str, w: usize, h: usize, extradata: &[u8], flash: bool) {
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_VP6, AV_CODEC_ID_VP6F};
    use rustmpeg_codecs_video::Vp6Decoder;

    let packets = split_packets(&asset(dir, "packets.bin"));
    let expected: Vec<String> = asset_text(dir, "frames.md5")
        .split_whitespace()
        .map(str::to_owned)
        .collect();

    let mut par = AVCodecParameters::new(0, if flash { AV_CODEC_ID_VP6F } else { AV_CODEC_ID_VP6 });
    par.width = w as i32;
    par.height = h as i32;
    par.extradata = extradata.to_vec();
    let mut dec = if flash { Vp6Decoder::new_flash() } else { Vp6Decoder::new() };
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (w, h));
            frames.push(pack_frame(
                &f,
                &[(0, w, h), (1, w / 2, h / 2), (2, w / 2, h / 2)],
            ));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    assert_eq!(frames.len(), expected.len(), "{dir}: frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(&md5_hex(frame), want, "{dir}: frame {i} md5");
    }
}

#[test]
fn vp6_32x32_exact() {
    vp6_case("vp6_32x32", 32, 32, &[], false);
}

#[test]
fn vp6_32x64_exact() {
    vp6_case("vp6_32x64", 32, 64, &[], false);
}

#[test]
fn vp6f_flash_exact() {
    vp6_case("vp6f", 112, 80, &[0x00], true);
}

#[test]
fn vp6_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP6;
    use rustmpeg_codecs_video::Vp6Decoder;

    let packets = split_packets(&asset("vp6_32x32", "packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VP6);
    par.width = 32;
    par.height = 32;
    let mut dec = Vp6Decoder::new();
    dec.open(&par).unwrap();
    for pkt in packets.iter().step_by(7) {
        for cut in [0usize, 1, 2, 4, 6, 8, 12, pkt.len() / 2, pkt.len() - 1] {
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
fn vp6_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP6;
    use rustmpeg_codecs_video::Vp6Decoder;

    let mut state = 0xC0FF_EE00u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VP6);
    par.width = 32;
    par.height = 32;
    let mut dec = Vp6Decoder::new();
    dec.open(&par).unwrap();
    for _round in 0..300 {
        let len = (next() % 300) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

// ------------------------------------------------------------------ MJPEGB

#[test]
fn mjpegb_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEGB;
    use rustmpeg_codecs_video::MjpegBDecoder;

    let packets = split_packets(&asset("mjpegb", "packets.bin"));
    let expected: Vec<String> = asset_text("mjpegb", "frames.md5")
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    assert_eq!(packets.len(), expected.len());

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MJPEGB);
    par.width = 160;
    par.height = 120;
    let mut dec = MjpegBDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width, f.height), (160, 120));
            frames.push(pack_frame(&f, &[(0, 160, 120), (1, 80, 120), (2, 80, 120)]));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len(), "frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(frame.len(), 160 * 120 + 2 * 80 * 120, "frame {i} size");
        assert_eq!(&md5_hex(frame), want, "frame {i} md5");
    }
}

#[test]
fn mjpegb_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEGB;
    use rustmpeg_codecs_video::MjpegBDecoder;

    let packets = split_packets(&asset("mjpegb", "packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MJPEGB);
    par.width = 160;
    par.height = 120;
    let mut dec = MjpegBDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 4, 8, 36, 40, 48, 192, 627, 640, 641, 1000, pkt.len() / 2, pkt.len() - 1] {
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
fn mjpegb_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEGB;
    use rustmpeg_codecs_video::MjpegBDecoder;

    let mut state = 0xDEAD_BEEFu32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MJPEGB);
    par.width = 160;
    par.height = 120;
    let mut dec = MjpegBDecoder::new();
    dec.open(&par).unwrap();
    for round in 0..200 {
        let len = (next() % 2000) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        if round % 3 == 0 && pkt.len() >= 40 {
            pkt[4..8].copy_from_slice(b"mjpg");
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}


#[test]
fn vp6_ea_exact() {
    vp6_case("vp6_ea", 64, 64, &[], false);
}

#[test]
fn vp6_ea_g36_exact() {
    vp6_case("vp6_g36", 192, 192, &[], false);
}
