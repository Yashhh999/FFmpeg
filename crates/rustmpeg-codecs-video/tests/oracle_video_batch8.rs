//! Oracle batch 8: `notchlc`, `truemotion2`, `svq1` and `hqx` decoders against
//! system FFmpeg 9.1 (`-cpuflags 0`) on FATE samples.
//!
//! Assets live under `tests/<codec>/`:
//! - `<name>_packets.bin`: `u32 count`, `count` x `u32 size`, raw packet bytes.
//! - `<name>_frames.md5`: one MD5 per decoded frame of the oracle's packed
//!   `rawvideo` output (the muxer's natural pixel format, no padding).
//! - `<name>_ref_prefix.bin.z`: zlib-compressed first N oracle frames (the
//!   documented byte-exact prefix; every remaining frame is pinned by MD5).
//! - `meta.txt`: sample provenance, geometry and frame counts.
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
        for y in 0..h {
            out.extend_from_slice(&plane[y * ls..y * ls + w]);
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
    assert_eq!(prefix.len() % frame_size, 0, "{name}: prefix not frame aligned");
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
                "{name}: prefix frame {i}: {} differing bytes, first at offset {} (got {} want {}), last at {}",
                diffs.len(),
                diffs[0],
                frame[diffs[0]],
                want[diffs[0]],
                diffs[diffs.len() - 1]
            );
        }
    }
    for (i, (frame, want)) in frames.iter().zip(expected_md5).enumerate() {
        assert_eq!(frame.len(), frame_size, "{name}: frame {i} size");
        assert_eq!(&md5_hex(frame), want, "{name}: frame {i} md5 mismatch");
    }
}

// ------------------------------------------------------------ TRUEMOTION2

#[test]
fn truemotion2_fate_sample_all_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEMOTION2;
    use rustmpeg_codecs_video::TrueMotion2Decoder;

    const W: usize = 320;
    const H: usize = 240;
    let planes = [(0usize, W * 3, H)];
    let frame_size = W * 3 * H;

    let packets = split_packets(&asset("truemotion2", "tm20_packets.bin"));
    let expected = md5_list(&asset_text("truemotion2", "tm20_frames.md5"));
    let prefix = inflate(&asset("truemotion2", "tm20_ref_prefix.bin.z"));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_TRUEMOTION2);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = TrueMotion2Decoder::new();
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

    check_frames("truemotion2", &frames, &prefix, &expected, frame_size);
}

#[test]
fn truemotion2_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEMOTION2;
    use rustmpeg_codecs_video::TrueMotion2Decoder;

    let packets = split_packets(&asset("truemotion2", "tm20_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_TRUEMOTION2);
    par.width = 320;
    par.height = 240;
    let mut dec = TrueMotion2Decoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 3, 4, 7, 8, 39, 40, 41, 64, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ------------------------------------------------------------------ SVQ1

#[test]
fn svq1_fate_sample_all_frames_exact() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SVQ1;
    use rustmpeg_codecs_video::Svq1Decoder;

    const W: usize = 293;
    const H: usize = 178;
    let cw = (W + 3) >> 2;
    let ch = (H + 3) >> 2;
    let planes = [(0usize, W, H), (1, cw, ch), (2, cw, ch)];

    let packets = split_packets(&asset("svq1", "ct_ending_cut_packets.bin"));
    let expected = md5_list(&asset_text("svq1", "ct_ending_cut_frames.md5"));
    let prefix = inflate(&asset("svq1", "ct_ending_cut_ref_prefix.bin.z"));
    let frame_size: usize = planes.iter().map(|&(_, pw, ph)| pw * ph).sum();

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SVQ1);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = Svq1Decoder::new();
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

    check_frames("svq1", &frames, &prefix, &expected, frame_size);
}

#[test]
fn svq1_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SVQ1;
    use rustmpeg_codecs_video::Svq1Decoder;

    let packets = split_packets(&asset("svq1", "ct_ending_cut_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SVQ1);
    par.width = 293;
    par.height = 178;
    let mut dec = Svq1Decoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 3, 4, 7, 8, 9, 16, 22, 23, 32, 36, 37, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ------------------------------------------------------------------- HQX

fn check_hqx(name: &str, w: usize, h: usize, alpha: bool) {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HQX;
    use rustmpeg_codecs_video::HqxDecoder;

    let mut planes = vec![(0usize, w * 2, h), (1, ((w + 1) / 2) * 2, h), (2, ((w + 1) / 2) * 2, h)];
    if alpha {
        planes.push((3, w * 2, h));
    }
    let frame_size: usize = planes.iter().map(|&(_, pw, ph)| pw * ph).sum();

    let packets = split_packets(&asset("hqx", &format!("{name}_packets.bin")));
    let expected = md5_list(&asset_text("hqx", &format!("{name}_frames.md5")));
    let prefix = inflate(&asset("hqx", &format!("{name}_ref_prefix.bin.z")));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_HQX);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = HqxDecoder::new();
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

    check_frames(name, &frames, &prefix, &expected, frame_size);
}

#[test]
fn hqx_fate_samples_all_frames_exact() {
    check_hqx("hqx422", 720, 576, false);
    check_hqx("hqx422a", 1920, 1080, true);
}

#[test]
fn hqx_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HQX;
    use rustmpeg_codecs_video::HqxDecoder;

    let packets = split_packets(&asset("hqx", "hqx422_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_HQX);
    par.width = 720;
    par.height = 576;
    let mut dec = HqxDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 4, 7, 8, 9, 32, 58, 59, 60, 100, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ---------------------------------------------------------------- NOTCHLC

#[test]
fn notchlc_fate_sample_all_frames_exact() {
    check_notchlc("chroma_alpha");
    check_notchlc("alpha_ramp");
}

fn check_notchlc(name: &str) {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NOTCHLC;
    use rustmpeg_codecs_video::NotchLcDecoder;

    const W: usize = 512;
    const H: usize = 512;
    let planes = [(0usize, W * 2, H), (1, W * 2, H), (2, W * 2, H), (3, W * 2, H)];
    let frame_size: usize = planes.iter().map(|&(_, pw, ph)| pw * ph).sum();

    let packets = split_packets(&asset("notchlc", &format!("{name}_packets.bin")));
    let expected = md5_list(&asset_text("notchlc", &format!("{name}_frames.md5")));
    let prefix = inflate(&asset("notchlc", &format!("{name}_ref_prefix.bin.z")));

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_NOTCHLC);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = NotchLcDecoder::new();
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

    check_frames(name, &frames, &prefix, &expected, frame_size);
}

#[test]
fn notchlc_truncated_never_panics() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NOTCHLC;
    use rustmpeg_codecs_video::NotchLcDecoder;

    let packets = split_packets(&asset("notchlc", "alpha_ramp_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_NOTCHLC);
    par.width = 512;
    par.height = 512;
    let mut dec = NotchLcDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 3, 4, 7, 8, 9, 16, 40, 41, 43, 64, 100, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}
