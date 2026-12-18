//! Oracle batch 4: EA CMV, Duck TrueMotion 2.0 RT, EA TGV and EA TGQ video
//! decoders against system FFmpeg 9.1 (the oracle, `-cpuflags 0`).
//!
//! Assets live under `tests/<codec>/`:
//! - `<name>_packets.bin`: `u32 count`, `count` x `u32 size`, raw packet bytes
//!   (the exact payloads the demuxer fed the decoder).
//! - `<name>_ref.bin.z`: zlib-compressed concatenation of the oracle's raw
//!   video frames (`ffmpeg -cpuflags 0 -i sample -map 0:v:0 -fps_mode
//!   passthrough -f rawvideo`), planes packed row by row.
//! - `meta.txt`: sample name, dimensions, format and the embedded prefix.
//!
//! Prefixes are limited to the first N frames of each FATE sample to keep
//! the repository small:
//!
//! | test          | FATE sample                    | size / format | frames |
//! |---------------|--------------------------------|---------------|--------|
//! | EA CMV        | `ea-cmv/TITLE.CMV`             | 200x200 pal8  | 20     |
//! | TM 2.0 RT low | `duck/tr20_low.avi`            | 208x232 yuv410p | all  |
//! | TM 2.0 RT mid | `duck/tr20_mid.avi`            | 208x196 yuv410p | all  |
//! | EA TGV        | `ea-tgv/INTRO8K-partial.TGV`   | 320x240 pal8  | 6      |
//! | EA TGV        | `ea-tgv/INTEL_S.TGV`           | 320x200 pal8  | 6      |
//! | EA TGQ        | `ea-tgq/v27.tgq`               | 208x112 yuv420p | 24   |

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_CMV, AV_CODEC_ID_TGQ, AV_CODEC_ID_TGV, AV_CODEC_ID_TRUEMOTION2RT,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{CmvDecoder, TgqDecoder, TgvDecoder, TrueMotion2RtDecoder};
use rustmpeg_util::{AVFrame, AVPacket};

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Split the embedded packet blob into packet payloads.
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4);
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::with_capacity(count);
    for s in sizes {
        out.push(blob[off..off + s].to_vec());
        off += s;
    }
    assert_eq!(off, blob.len(), "trailing packet bytes");
    out
}

fn inflate(z: &[u8]) -> Vec<u8> {
    inflate_zlib(z).expect("zlib reference data")
}

fn par(codec_id: i32, w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(0, codec_id);
    p.width = w;
    p.height = h;
    p
}

/// Pack the frame's planes the way `rawvideo` writes them: `(width, height)`
/// per plane, rows trimmed to `width` (stride from `linesize`).
fn frame_bytes(f: &AVFrame, dims: &[(usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (p, &(w, h)) in dims.iter().enumerate() {
        let stride = if f.linesize[p] > 0 {
            f.linesize[p] as usize
        } else {
            w
        };
        let plane = f.plane(p);
        for row in 0..h {
            let start = row * stride;
            if start >= plane.len() {
                out.resize(out.len() + w, 0);
                continue;
            }
            let n = w.min(plane.len() - start);
            out.extend_from_slice(&plane[start..start + n]);
            out.resize(out.len() + (w - n), 0);
        }
    }
    out
}

fn decode_all(dec: &mut dyn Decoder, packets: &[Vec<u8>]) -> Vec<AVFrame> {
    let mut out = Vec::new();
    for pkt in packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            out.push(f);
        }
    }
    dec.send_packet(None).unwrap();
    while let Ok(f) = dec.receive_frame() {
        out.push(f);
    }
    out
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

/// Decode all embedded packets and require every frame to match the oracle
/// byte for byte.
fn check_fixture(
    dir: &str,
    name: &str,
    codec_id: i32,
    w: i32,
    h: i32,
    dims: &[(usize, usize)],
    make: fn() -> Box<dyn Decoder>,
) {
    let packets = split_packets(&asset(dir, &format!("{name}_packets.bin")));
    let reference = inflate(&asset(dir, &format!("{name}_ref.bin.z")));
    let frame_size: usize = dims.iter().map(|&(w, h)| w * h).sum();
    assert_eq!(reference.len() % frame_size, 0, "reference frame size");
    let nframes = reference.len() / frame_size;
    assert!(nframes > 0);

    let mut dec = make();
    dec.open(&par(codec_id, w, h)).unwrap();
    let frames = decode_all(dec.as_mut(), &packets);
    assert_eq!(
        frames.len(),
        nframes,
        "{dir}/{name}: decoded frame count ({} packets)",
        packets.len()
    );
    for (i, f) in frames.iter().enumerate() {
        let ours = frame_bytes(f, dims);
        let want = &reference[i * frame_size..(i + 1) * frame_size];
        assert_bytes_eq(&format!("{dir}/{name} frame {i}"), &ours, want);
    }
}

// ----------------------------------------------------------------- helpers

fn pal8_dims(w: usize, h: usize) -> [(usize, usize); 2] {
    [(w, h), (1024, 1)]
}

fn yuv410p_dims(w: usize, h: usize) -> [(usize, usize); 3] {
    [(
        w,
        h,
    ), ((w + 3) / 4, (h + 3) / 4), ((w + 3) / 4, (h + 3) / 4)]
}

fn yuv420p_dims(w: usize, h: usize) -> [(usize, usize); 3] {
    [(w, h), ((w + 1) / 2, (h + 1) / 2), ((w + 1) / 2, (h + 1) / 2)]
}

// ------------------------------------------------------------------ EA CMV

#[test]
fn eacmv_fate_prefix_is_pixel_exact() {
    check_fixture("eacmv", "title", AV_CODEC_ID_CMV, 200, 200, &pal8_dims(200, 200), || {
        Box::new(CmvDecoder::new())
    });
}

#[test]
fn truemotion2rt_fate_is_pixel_exact() {
    check_fixture(
        "truemotion2rt",
        "tr20_low",
        AV_CODEC_ID_TRUEMOTION2RT,
        208,
        232,
        &yuv410p_dims(208, 232),
        || Box::new(TrueMotion2RtDecoder::new()),
    );
    check_fixture(
        "truemotion2rt",
        "tr20_mid",
        AV_CODEC_ID_TRUEMOTION2RT,
        208,
        196,
        &yuv410p_dims(208, 196),
        || Box::new(TrueMotion2RtDecoder::new()),
    );
}

#[test]
fn eatgv_fate_prefix_is_pixel_exact() {
    check_fixture("eatgv", "intro8k", AV_CODEC_ID_TGV, 320, 240, &pal8_dims(320, 240), || {
        Box::new(TgvDecoder::new())
    });
    check_fixture("eatgv", "intel_s", AV_CODEC_ID_TGV, 320, 200, &pal8_dims(320, 200), || {
        Box::new(TgvDecoder::new())
    });
}

#[test]
fn eatgq_fate_prefix_is_pixel_exact() {
    check_fixture("eatgq", "v27", AV_CODEC_ID_TGQ, 208, 112, &yuv420p_dims(208, 112), || {
        Box::new(TgqDecoder::new())
    });
}

// ------------------------------------------------- never-panic (truncation)

fn truncation_battery(
    dir: &str,
    name: &str,
    codec_id: i32,
    w: i32,
    h: i32,
    make: fn() -> Box<dyn Decoder>,
) {
    let packets = split_packets(&asset(dir, &format!("{name}_packets.bin")));
    let mut dec = make();
    dec.open(&par(codec_id, w, h)).unwrap();
    // Truncated prefixes of the first packets.
    for p in packets.iter().take(4) {
        let cuts = [
            0,
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            11,
            12,
            15,
            16,
            17,
            p.len() / 3,
            p.len() / 2,
            p.len().saturating_sub(1),
        ];
        for cut in cuts {
            let cut = cut.min(p.len());
            let _ = dec.send_packet(Some(&AVPacket::new(&p[..cut])));
            while dec.receive_frame().is_ok() {}
        }
    }
    // Garbage and empty packets after valid ones.
    let _ = dec.send_packet(Some(&AVPacket::new(&[])));
    while dec.receive_frame().is_ok() {}
    let garbage: Vec<u8> = (0..=255u8).cycle().take(4096).collect();
    let _ = dec.send_packet(Some(&AVPacket::new(&garbage)));
    while dec.receive_frame().is_ok() {}
    // Flush still terminates.
    dec.send_packet(None).unwrap();
    let _ = dec.receive_frame();
}

#[test]
fn batch4_truncated_inputs_never_panic() {
    truncation_battery("eacmv", "title", AV_CODEC_ID_CMV, 200, 200, || {
        Box::new(CmvDecoder::new())
    });
    truncation_battery("truemotion2rt", "tr20_low", AV_CODEC_ID_TRUEMOTION2RT, 208, 232, || {
        Box::new(TrueMotion2RtDecoder::new())
    });
    truncation_battery("eatgv", "intro8k", AV_CODEC_ID_TGV, 320, 240, || {
        Box::new(TgvDecoder::new())
    });
    truncation_battery("eatgq", "v27", AV_CODEC_ID_TGQ, 208, 112, || {
        Box::new(TgqDecoder::new())
    });
}
