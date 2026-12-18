//! Oracle batch 9: `imx`, `prosumer`, `cdtoons` and `mv30` decoders against
//! system FFmpeg 9.1 (`-cpuflags 0`).
//!
//! These codecs have no encoder in FFmpeg, so instead of FATE samples the
//! fixtures are handcrafted bitstreams that exercise every branch of the
//! decoders (see `tests/<codec>/meta.txt` for provenance). The oracle
//! reference was produced by decoding the same packets with ffmpeg 9.1 and
//! hashing its packed `rawvideo` output per frame.
//!
//! Assets live under `tests/<codec>/`:
//! - `<name>_packets.bin`: `u32 count`, `count` x `u32 size`, raw packet bytes.
//! - `<name>_frames.md5`: one MD5 per decoded frame of the oracle's packed
//!   `rawvideo` output (natural pixel format, no stride padding).
//! - `<name>_ref_prefix.bin.z`: zlib-compressed first N oracle frames.
//! - `meta.txt`: provenance, geometry and frame counts.
//!
//! `-cpuflags 0` disables every SIMD path in the oracle, so the comparison is
//! against the plain C decoder.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AVFrame, AVPacket};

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

fn inflate(z: &[u8]) -> Vec<u8> {
    inflate_zlib(z).expect("zlib reference data")
}

fn md5_hex(data: &[u8]) -> String {
    AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn md5_list(txt: &str) -> Vec<String> {
    txt.split_whitespace().map(str::to_owned).collect()
}

/// Packs the visible part of every plane (row-major, no stride padding),
/// matching the oracle's `rawvideo` muxer output.
fn pack_frame(f: &AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        assert!(
            ls * h <= plane.len() || w == ls,
            "plane {p} smaller than geometry"
        );
        for y in 0..h {
            let row = if ls == 0 { 0 } else { y * ls };
            out.extend_from_slice(&plane[row..row + w]);
        }
    }
    out
}

fn check_frames(
    name: &str,
    frames: &[Vec<u8>],
    prefix: &[u8],
    expected_md5: &[String],
    frame_size: usize,
) {
    assert_eq!(frames.len(), expected_md5.len(), "{name}: frame count");
    assert_eq!(
        prefix.len() % frame_size,
        0,
        "{name}: prefix not frame aligned"
    );
    let n = prefix.len() / frame_size;
    assert!(n <= frames.len());
    for (i, frame) in frames.iter().take(n).enumerate() {
        assert_eq!(frame.len(), frame_size, "{name}: frame {i} size");
        let want = &prefix[i * frame_size..(i + 1) * frame_size];
        if frame.as_slice() != want {
            let diffs: Vec<usize> = frame
                .iter()
                .zip(want)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, _)| i)
                .collect();
            panic!(
                "{name}: prefix frame {i}: {} differing bytes, first at offset {} (got {} want {})",
                diffs.len(),
                diffs[0],
                frame[diffs[0]],
                want[diffs[0]]
            );
        }
    }
    for (i, (frame, want)) in frames.iter().zip(expected_md5).enumerate() {
        assert_eq!(frame.len(), frame_size, "{name}: frame {i} size");
        assert_eq!(&md5_hex(frame), want, "{name}: frame {i} md5 mismatch");
    }
}

// -------------------------------------------------------------------- IMX

#[test]
fn imx_handcrafted_all_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SIMBIOSIS_IMX;
    use rustmpeg_codecs_video::ImxDecoder;

    const W: usize = 320;
    const H: usize = 160;
    let frame_size = W * H + 1024;

    let packets = split_packets(&asset("imx", "imx_packets.bin"));
    let expected = md5_list(&asset_text("imx", "imx_frames.md5"));
    let prefix = inflate(&asset("imx", "imx_ref_prefix.bin.z"));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SIMBIOSIS_IMX);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = ImxDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (W, H));
            let mut packed = pack_frame(&f, &[(0, W, H)]);
            packed.extend_from_slice(&f.plane(1)[..1024]);
            frames.push(packed);
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    check_frames("imx", &frames, &prefix, &expected, frame_size);
}

#[test]
fn imx_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SIMBIOSIS_IMX;
    use rustmpeg_codecs_video::ImxDecoder;

    let packets = split_packets(&asset("imx", "imx_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SIMBIOSIS_IMX);
    par.width = 320;
    par.height = 160;
    let mut dec = ImxDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [
            0usize,
            1,
            2,
            3,
            4,
            5,
            8,
            9,
            11,
            64,
            200,
            pkt.len() / 2,
            pkt.len() - 1,
        ] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// --------------------------------------------------------------- PROSUMER

#[test]
fn prosumer_handcrafted_all_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PROSUMER;
    use rustmpeg_codecs_video::ProsumerDecoder;

    const W: usize = 32;
    const H: usize = 16;
    let cw = W / 4;
    let planes = [(0usize, W, H), (1, cw, H), (2, cw, H)];
    let frame_size: usize = planes.iter().map(|&(_, pw, ph)| pw * ph).sum();

    let packets = split_packets(&asset("prosumer", "prosumer_packets.bin"));
    let expected = md5_list(&asset_text("prosumer", "prosumer_frames.md5"));
    let prefix = inflate(&asset("prosumer", "prosumer_ref_prefix.bin.z"));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_PROSUMER);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = ProsumerDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (W, H));
            frames.push(pack_frame(&f, &planes));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    check_frames("prosumer", &frames, &prefix, &expected, frame_size);
}

#[test]
fn prosumer_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PROSUMER;
    use rustmpeg_codecs_video::ProsumerDecoder;

    let packets = split_packets(&asset("prosumer", "prosumer_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_PROSUMER);
    par.width = 32;
    par.height = 16;
    let mut dec = ProsumerDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [
            0usize,
            1,
            31,
            32,
            33,
            35,
            36,
            40,
            100,
            pkt.len() / 2,
            pkt.len() - 1,
        ] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ---------------------------------------------------------------- CDTOONS

#[test]
fn cdtoons_handcrafted_all_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CDTOONS;
    use rustmpeg_codecs_video::CdToonsDecoder;

    const W: usize = 320;
    const H: usize = 160;
    let frame_size = W * H + 1024;

    let packets = split_packets(&asset("cdtoons", "cdtoons_packets.bin"));
    let expected = md5_list(&asset_text("cdtoons", "cdtoons_frames.md5"));
    let prefix = inflate(&asset("cdtoons", "cdtoons_ref_prefix.bin.z"));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CDTOONS);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = CdToonsDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (W, H));
            let mut packed = pack_frame(&f, &[(0, W, H)]);
            packed.extend_from_slice(&f.plane(1)[..1024]);
            frames.push(packed);
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    check_frames("cdtoons", &frames, &prefix, &expected, frame_size);
}

#[test]
fn cdtoons_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CDTOONS;
    use rustmpeg_codecs_video::CdToonsDecoder;

    let packets = split_packets(&asset("cdtoons", "cdtoons_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CDTOONS);
    par.width = 320;
    par.height = 160;
    let mut dec = CdToonsDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [
            0usize,
            1,
            43,
            44,
            45,
            60,
            100,
            1000,
            5000,
            pkt.len() / 2,
            pkt.len() - 1,
        ] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ------------------------------------------------------------------- MV30

#[test]
fn mv30_sample_all_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MV30;
    use rustmpeg_codecs_video::Mv30Decoder;

    const W: usize = 320;
    const H: usize = 240;
    let cw = W / 2;
    let ch = H / 2;
    let planes = [(0usize, W, H), (1, cw, ch), (2, cw, ch)];
    let frame_size: usize = planes.iter().map(|&(_, pw, ph)| pw * ph).sum();

    let packets = split_packets(&asset("mv30", "mv30_packets.bin"));
    let expected = md5_list(&asset_text("mv30", "mv30_frames.md5"));
    let prefix = inflate(&asset("mv30", "mv30_ref_prefix.bin.z"));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MV30);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = Mv30Decoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (W, H));
            frames.push(pack_frame(&f, &planes));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    check_frames("mv30", &frames, &prefix, &expected, frame_size);
}

#[test]
fn mv30_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MV30;
    use rustmpeg_codecs_video::Mv30Decoder;

    let packets = split_packets(&asset("mv30", "mv30_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MV30);
    par.width = 320;
    par.height = 240;
    let mut dec = Mv30Decoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [
            0usize,
            1,
            2,
            5,
            6,
            7,
            8,
            9,
            12,
            64,
            1000,
            pkt.len() / 2,
            pkt.len() - 1,
        ] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

/// Deterministic garbage packets must never panic any batch-9 decoder.
#[test]
fn batch9_garbage_never_panics() {
    use rustmpeg_codec_core::codec_id::{
        AV_CODEC_ID_CDTOONS, AV_CODEC_ID_MV30, AV_CODEC_ID_PROSUMER, AV_CODEC_ID_SIMBIOSIS_IMX,
    };
    use rustmpeg_codecs_video::{CdToonsDecoder, ImxDecoder, Mv30Decoder, ProsumerDecoder};

    // xorshift32
    let mut state = 0x1234_5678u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };

    let mut imx = ImxDecoder::new();
    let mut pro = ProsumerDecoder::new();
    let mut cd = CdToonsDecoder::new();
    let mut mv = Mv30Decoder::new();
    imx.open(&AVCodecParameters::new(0, AV_CODEC_ID_SIMBIOSIS_IMX))
        .unwrap();
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_PROSUMER);
    par.width = 32;
    par.height = 16;
    pro.open(&par).unwrap();
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_CDTOONS);
    par.width = 320;
    par.height = 160;
    cd.open(&par).unwrap();
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MV30);
    par.width = 320;
    par.height = 240;
    mv.open(&par).unwrap();

    for round in 0..200 {
        let len = (next() % 4000) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        // Occasionally inject a valid-looking header so deep paths run.
        if round % 3 == 0 && pkt.len() >= 48 {
            pkt[0] = 0x00;
            pkt[1] = 0x00;
            pkt[2] = 0x00;
            pkt[3] = 0x0C;
            pkt[4] = 0x00;
            pkt[5] = 0x00;
            pkt[6] = 0x00;
            pkt[7] = 0x00;
        }
        let p = AVPacket::new(&pkt);
        for dec in [
            &mut imx as &mut dyn rustmpeg_codec_core::traits::Decoder,
            &mut pro,
            &mut cd,
            &mut mv,
        ] {
            let _ = dec.send_packet(Some(&p));
            let _ = dec.receive_frame();
        }
    }
}
