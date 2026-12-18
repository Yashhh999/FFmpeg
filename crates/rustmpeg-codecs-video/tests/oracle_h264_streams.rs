//! H.264 oracle tests for whole-stream fixtures (binary assets).
//!
//! Assets live under `tests/<dir>/`:
//! - packet/stream files: raw Annex B or `u32 count`, `count` x `u32 size`
//!   packet containers (`split_packets`);
//! - `<name>_frames.md5`: one MD5 per decoded frame of the oracle's packed
//!   `rawvideo` output;
//! - `<name>_ref_prefix.bin.z`: zlib-compressed first N oracle frames, so the
//!   first frames are compared byte for byte and the rest by MD5.
//!
//! Oracle: system FFmpeg 9.1 with `-cpuflags 0` (pure C decoder).

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::h264::H264Decoder;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AVFrame, AVPacket};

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
/// matching the oracle's `rawvideo` muxer output. `planes` are
/// `(plane, width in bytes, height)`.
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
    expected: &[String],
    frame_size: usize,
) {
    assert_eq!(frames.len(), expected.len(), "{name}: frame count");
    assert_eq!(
        prefix.len() % frame_size,
        0,
        "{name}: prefix not frame aligned"
    );
    let n = prefix.len() / frame_size;
    assert!(n >= 1 && n <= frames.len());
    for (i, frame) in frames.iter().take(n).enumerate() {
        assert_eq!(frame.len(), frame_size, "{name}: frame {i} size");
        assert_eq!(
            frame.as_slice(),
            &prefix[i * frame_size..(i + 1) * frame_size],
            "{name}: prefix frame {i} not byte exact"
        );
    }
    for (i, (frame, want)) in frames.iter().zip(expected).enumerate() {
        assert_eq!(frame.len(), frame_size, "{name}: frame {i} size");
        assert_eq!(&md5_hex(frame), want, "{name}: frame {i} md5 mismatch");
    }
}

fn decode_packets(packets: &[Vec<u8>], width: usize, height: usize) -> Vec<Vec<u8>> {
    let planes = [
        (0usize, width * 2, height),
        (1, width, height / 2),
        (2, width, height / 2),
    ];
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
    par.width = width as i32;
    par.height = height as i32;
    let mut dec = H264Decoder::new();
    dec.open(&par).unwrap();
    let mut frames = Vec::new();
    for pkt in packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
        }
    }
    dec.send_packet(None).unwrap();
    while let Ok(f) = dec.receive_frame() {
        frames.push(pack_frame(&f, &planes));
    }
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    frames
}

/// The IMM6 FATE sample is a High 10 H.264 stream (weighted prediction, 8x8
/// transform, CABAC, B frames). The IMM6 wrapper test shares these assets;
/// this one feeds the elementary stream straight to the H.264 decoder.
///
/// Regression for two H.264 bugs found on this stream:
/// - `neighbor_transform_size` must be updated for every macroblock (it was
///   only computed in the inter branch, desyncing CABAC on an intra MB whose
///   neighbour used the 8x8 transform);
/// - the 8x8 luma DC_128 prediction must use `1 << (bit_depth - 1)`, not 128.
#[test]
fn imm6_elementary_stream_all_frames_exact() {
    const W: usize = 1280;
    const H: usize = 720;
    let frame_size = W * 2 * H + 2 * (W * H / 2);

    let packets: Vec<Vec<u8>> = split_packets(&asset("imm6", "imm6_packets.bin"))
        .iter()
        .map(|p| {
            let size = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
            p[24..24 + size].to_vec()
        })
        .collect();
    let expected = md5_list(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/imm6/imm6_frames.md5"),
        )
        .unwrap(),
    );
    let prefix = inflate(&asset("imm6", "imm6_ref_prefix.bin.z"));

    let frames = decode_packets(&packets, W, H);
    check_frames("h264 imm6", &frames, &prefix, &expected, frame_size);
}

/// Multiple slices per picture: 4 slices, High 10, CABAC, 8x8 transform,
/// weighted B frames. Each slice restarts CABAC and has its own QP, so the
/// neighbour caches across the slice boundary must be treated as unavailable.
#[test]
fn multi_slice_high10_weighted_b_exact() {
    const W: usize = 160;
    const H: usize = 96;
    let frame_size = W * 2 * H + 2 * (W * H / 2);

    let stream = asset("h264", "h264_ms_hi10_stream.h264");
    let packets: Vec<Vec<u8>> = stream.chunks(4096).map(|c| c.to_vec()).collect();
    let expected = md5_list(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/h264/h264_ms_hi10_frames.md5"),
        )
        .unwrap(),
    );
    let prefix = inflate(&asset("h264", "h264_ms_hi10_ref_prefix.bin.z"));

    let frames = decode_packets(&packets, W, H);
    check_frames(
        "h264 multi-slice hi10",
        &frames,
        &prefix,
        &expected,
        frame_size,
    );
}
