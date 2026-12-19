//! Oracle batch 12: `g2m` (Go2Meeting) and `cfhd` (CineForm HD) decoders -
//! and, further below, the small lossless encoders `zmbv` and `pdv`.
//!
//! Fixtures under `tests/<codec>/` were produced once with system FFmpeg 9.1
//! (`-cpuflags 0`); the tests themselves never invoke ffmpeg.
//! `packets.bin` is `u32 count`, `count` x `u32 size`, then the payload blob;
//! `frames.md5` is one MD5 per decoded frame of the packed planes, generated
//! with
//!
//!   ffmpeg -cpuflags 0 -i <sample> -map 0:v -fps_mode passthrough -f framemd5 -
//!
//! (`-fps_mode passthrough` matters: the default vsync drops or duplicates
//! frames with repeated timestamps). The lossless encoder packets were
//! validated by muxing them into AVI and decoding with FFmpeg 9.1; the
//! compressed bytes are not zlib-identical because both encoders substitute
//! the fixed-Huffman/stored deflate writer for zlib (see each module).

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF};

fn md5_hex(data: &[u8]) -> String {
    AvMd5::digest(data).iter().map(|b| format!("{b:02x}")).collect()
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

fn meta(dir: &str) -> (usize, usize) {
    let txt = asset_text(dir, "meta.txt");
    let mut w = 0;
    let mut h = 0;
    for line in txt.lines() {
        if let Some(v) = line.strip_prefix("w ") {
            w = v.trim().parse().unwrap();
        }
        if let Some(v) = line.strip_prefix("h ") {
            h = v.trim().parse().unwrap();
        }
    }
    (w, h)
}

// --------------------------------------------------------------------- G2M

fn g2m_case(dir: &str) {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G2M;
    use rustmpeg_codecs_video::G2mDecoder;

    let (w, h) = meta(dir);
    let packets = split_packets(&asset(dir, "packets.bin"));
    let expected: Vec<String> =
        asset_text(dir, "frames.md5").split_whitespace().map(str::to_owned).collect();

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_G2M);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = G2mDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (w, h), "{dir}: dimensions");
            let packed = pack_frame(&f, &[(0, w * 3, h)]);
            frames.push(packed);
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
fn g2m2_frames_exact() {
    g2m_case("g2m/g2m2");
}

#[test]
fn g2m3_frames_exact() {
    g2m_case("g2m/g2m3");
}

#[test]
fn g2m4_frames_exact() {
    g2m_case("g2m/g2m4");
}

#[test]
fn g2m_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G2M;
    use rustmpeg_codecs_video::G2mDecoder;

    let packets = split_packets(&asset("g2m/g2m2", "packets.bin"));
    let (w, h) = meta("g2m/g2m2");
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_G2M);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = G2mDecoder::new();
    dec.open(&par).unwrap();
    for pkt in packets.iter().step_by(13) {
        for cut in [0usize, 1, 4, 8, 11, 12, 16, 32, 64, 100, pkt.len() / 2, pkt.len() - 1] {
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
fn g2m_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G2M;
    use rustmpeg_codecs_video::G2mDecoder;

    let mut state = 0x600D_CAFEu32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_G2M);
    par.width = 64;
    par.height = 64;
    let mut dec = G2mDecoder::new();
    dec.open(&par).unwrap();
    for round in 0..300 {
        let len = (next() % 500) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        if round % 2 == 0 && pkt.len() >= 12 {
            pkt[0..4].copy_from_slice(b"G2M4");
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

// -------------------------------------------------------------------- CFHD

fn cfhd_case(dir: &str) {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CFHD;
    use rustmpeg_codecs_video::CfhdDecoder;

    let (w, h) = meta(dir);
    let pix = {
        let txt = asset_text(dir, "meta.txt");
        let mut p = String::new();
        for line in txt.lines() {
            if let Some(v) = line.strip_prefix("pix ") {
                p = v.trim().to_string();
            }
        }
        p
    };
    let planes: Vec<(usize, usize, usize)> = match pix.as_str() {
        "yuv422p10le" => vec![(0, w * 2, h), (1, w, h), (2, w, h)],
        "gbrp12le" => vec![(0, w * 2, h), (1, w * 2, h), (2, w * 2, h)],
        "gbrap12le" => vec![(0, w * 2, h), (1, w * 2, h), (2, w * 2, h), (3, w * 2, h)],
        other => panic!("{dir}: unhandled pix fmt {other}"),
    };
    let packets = split_packets(&asset(dir, "packets.bin"));
    let expected: Vec<String> =
        asset_text(dir, "frames.md5").split_whitespace().map(str::to_owned).collect();

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CFHD);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = CfhdDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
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
fn cfhd_422_frames_exact() {
    cfhd_case("cfhd/cfhd_422");
}

#[test]
fn cfhd_444_frames_exact() {
    cfhd_case("cfhd/cfhd_444");
}

#[test]
fn cfhd_odd_frames_exact() {
    cfhd_case("cfhd/cfhd_odd");
}
// ------------------------------------------------------- cfhd robustness

#[test]
fn cfhd_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CFHD;
    use rustmpeg_codecs_video::CfhdDecoder;

    let packets = split_packets(&asset("cfhd/cfhd_422", "packets.bin"));
    let (w, h) = meta("cfhd/cfhd_422");
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CFHD);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = CfhdDecoder::new();
    dec.open(&par).unwrap();
    for pkt in packets.iter().take(3) {
        for cut in [0usize, 1, 4, 8, 16, 32, 64, 256, 1024, pkt.len() / 2, pkt.len() - 1] {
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
fn cfhd_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CFHD;
    use rustmpeg_codecs_video::CfhdDecoder;

    let mut state = 0xCF_1D_5EEDu32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CFHD);
    par.width = 64;
    par.height = 64;
    let mut dec = CfhdDecoder::new();
    dec.open(&par).unwrap();
    for _round in 0..200 {
        let len = (next() % 600) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

// --------------------------------------------------------- lossless encoders

fn frame_from_raw(pix: i32, w: usize, h: usize, raw: &[u8], bpp: usize) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = pix;
    f.width = w as i32;
    f.height = h as i32;
    if pix == AV_PIX_FMT_PAL8 {
        let n = w * h;
        f.linesize[0] = w as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[..n]));
        f.linesize[1] = 1024;
        f.buf[1] = Some(AVBuffer::from_bytes(&raw[n..n + 1024]));
    } else if pix == AV_PIX_FMT_MONOBLACK {
        let row = w.div_ceil(8);
        f.linesize[0] = row as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[..row * h]));
    } else {
        f.linesize[0] = (w * bpp) as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[..w * h * bpp]));
    }
    f
}

#[test]
fn zmbv_encoder_roundtrip() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ZMBV;
    use rustmpeg_codecs_video::{ZmbvDecoder, ZmbvEncoder};

    for (name, pix, bpp) in [
        ("in_rgb555.raw", AV_PIX_FMT_RGB555LE, 2usize),
        ("in_rgb565.raw", AV_PIX_FMT_RGB565LE, 2),
        ("in_pal8.raw", AV_PIX_FMT_PAL8, 1),
    ] {
        let raw = asset("zmbv", name);
        let (w, h) = (64usize, 48usize);
        let fsz = if pix == AV_PIX_FMT_PAL8 { w * h + 1024 } else { w * h * bpp };
        let frames: Vec<&[u8]> = raw.chunks(fsz).collect();
        assert!(!frames.is_empty());

        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ZMBV);
        par.width = w as i32;
        par.height = h as i32;
        par.format = pix;
        let mut enc = ZmbvEncoder::new();
        enc.open(&par).unwrap();
        let mut dec = ZmbvDecoder::new();
        dec.open(&par).unwrap();

        for (n, fr) in frames.iter().enumerate() {
            let f = frame_from_raw(pix, w, h, fr, bpp);
            enc.send_frame(Some(&f)).unwrap();
            let pkt = enc.receive_packet().unwrap();
            if n == 0 {
                assert_eq!(pkt.flags & rustmpeg_util::pkt_flag::KEY, rustmpeg_util::pkt_flag::KEY);
            }
            dec.send_packet(Some(&AVPacket::new(pkt.data()))).unwrap();
            let out = dec.receive_frame().unwrap();
            let ls = out.linesize[0] as usize;
            let plane = out.plane(0);
            for y in 0..h {
                assert_eq!(
                    &plane[y * ls..y * ls + w * bpp],
                    &fr[y * w * bpp..(y + 1) * w * bpp],
                    "{name}: frame {n} row {y}"
                );
            }
        }
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    }
}

#[test]
fn pdv_encoder_roundtrip() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PDV;
    use rustmpeg_codecs_video::{PdvDecoder, PdvEncoder};

    let raw = asset("pdv", "in_monob.raw");
    let (w, h) = (64usize, 48usize);
    let row = w.div_ceil(8);
    let frames: Vec<&[u8]> = raw.chunks(row * h).collect();
    assert!(!frames.is_empty());

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_PDV);
    par.width = w as i32;
    par.height = h as i32;
    par.format = AV_PIX_FMT_MONOBLACK;
    let mut enc = PdvEncoder::new();
    enc.open(&par).unwrap();
    let mut dec = PdvDecoder::new();
    dec.open(&par).unwrap();

    for (n, fr) in frames.iter().enumerate() {
        let f = frame_from_raw(AV_PIX_FMT_MONOBLACK, w, h, fr, 1);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        if n == 0 {
            assert_eq!(pkt.flags & rustmpeg_util::pkt_flag::KEY, rustmpeg_util::pkt_flag::KEY);
        }
        dec.send_packet(Some(&AVPacket::new(pkt.data()))).unwrap();
        let out = dec.receive_frame().unwrap();
        let ls = out.linesize[0] as usize;
        let plane = out.plane(0);
        for y in 0..h {
            assert_eq!(
                &plane[y * ls..y * ls + row],
                &fr[y * row..(y + 1) * row],
                "pdv: frame {n} row {y}"
            );
        }
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}