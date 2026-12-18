//! Batch 11 oracle tests: Infinity IMM4 (`imm4`), Infinity IMM5 (`imm5`),
//! MidiVid VQ (`midivid`) and Cintel RAW (`cri`).
//!
//! Fixtures live under `tests/<codec>/`: elementary packets extracted from
//! the samples on samples.ffmpeg.org (imm4/imm5) or crafted bitstreams
//! (midivid, cri) plus the reference frames decoded by system FFmpeg 9.1
//! with `-cpuflags 0 -threads 1 -fps_mode passthrough` in the codec's
//! native pixel format. Every frame is asserted pixel-exact; every codec
//! also gets never-panic tests on truncated, mutated and random packets.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::{AVFrame, AVPacket};

// AV_PIX_FMT_BAYER_*16LE are not exported by rustmpeg-util; the numeric
// AVPixelFormat values are fixed by pixfmt.h (native LE variants).
const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;

fn read_fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn fixture_exists(dir: &str, name: &str) -> bool {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::path::Path::new(&path).exists()
}

fn packets(dir: &str, name: &str) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for i in 0.. {
        let file = format!("{name}_{i:02}.pkt");
        if !fixture_exists(dir, &file) {
            break;
        }
        out.push(read_fixture(dir, &file));
    }
    assert!(!out.is_empty(), "no packets for {dir}/{name}");
    out
}

fn open_par<D: Decoder>(dec: &mut D, id: i32, w: i32, h: i32, bps: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO, id);
    par.width = w;
    par.height = h;
    par.bits_per_coded_sample = bps;
    dec.open(&par).unwrap();
    par
}

/// Packed plane rows (`width_bytes` per row, `height` rows), as the
/// rawvideo muxer writes them.
fn plane_bytes(f: &AVFrame, plane: usize, width_bytes: usize, height: usize) -> Vec<u8> {
    let ls = f.linesize[plane].max(0) as usize;
    let p = f.plane(plane);
    let mut out = Vec::with_capacity(width_bytes * height);
    for y in 0..height {
        let start = y * ls;
        let end = start + width_bytes;
        let row = p
            .get(start..end)
            .unwrap_or_else(|| panic!("plane {plane} row {y}: need {end} have {}", p.len()));
        out.extend_from_slice(row);
    }
    out
}

fn ceil(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

/// Raw bytes of a frame in the layout the rawvideo muxer would write.
fn frame_raw(f: &AVFrame) -> Vec<u8> {
    let w = f.width.max(0) as usize;
    let h = f.height.max(0) as usize;
    let mut out = Vec::new();
    match f.format {
        AV_PIX_FMT_YUV420P => {
            let cw = ceil(w, 2);
            let ch = ceil(h, 2);
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, cw, ch));
            out.extend(plane_bytes(f, 2, cw, ch));
        }
        AV_PIX_FMT_YUV444P => {
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, w, h));
            out.extend(plane_bytes(f, 2, w, h));
        }
        AV_PIX_FMT_BAYER_BGGR16LE
        | AV_PIX_FMT_BAYER_GBRG16LE
        | AV_PIX_FMT_BAYER_GRBG16LE
        | AV_PIX_FMT_BAYER_RGGB16LE => out.extend(plane_bytes(f, 0, w * 2, h)),
        other => panic!("unexpected frame format {other}"),
    }
    out
}

fn first_diff(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: size got={} want={}",
        got.len(),
        want.len()
    );
    if got != want {
        let diffs: Vec<usize> = got
            .iter()
            .zip(want)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        let fd = diffs[0];
        panic!(
            "{what}: {} differing bytes, first at {fd}: got {:02x?} want {:02x?}; first positions {:?}",
            diffs.len(),
            &got[fd.saturating_sub(4)..(fd + 8).min(got.len())],
            &want[fd.saturating_sub(4)..(fd + 8).min(want.len())],
            &diffs[..diffs.len().min(12)]
        );
    }
}

fn split_ref(dir: &str, name: &str, frame_size: usize) -> Vec<Vec<u8>> {
    let raw = read_fixture(dir, name);
    assert_eq!(raw.len() % frame_size, 0, "{name}: not whole frames");
    raw.chunks(frame_size).map(<[u8]>::to_vec).collect()
}

/// Feed all packets, drain frames after each, then flush.
fn decode_all<D: Decoder>(dec: &mut D, pkts: &[Vec<u8>]) -> Vec<AVFrame> {
    let mut frames = Vec::new();
    for p in pkts {
        let pkt = AVPacket::new(p);
        dec.send_packet(Some(&pkt)).expect("packet must decode");
        while let Ok(f) = dec.receive_frame() {
            frames.push(f);
        }
    }
    dec.send_packet(None).expect("flush");
    while let Ok(f) = dec.receive_frame() {
        frames.push(f);
    }
    frames
}

fn check_frames(name: &str, frames: &[AVFrame], refs: &[Vec<u8>]) {
    assert_eq!(frames.len(), refs.len(), "{name}: frame count");
    for (i, (f, r)) in frames.iter().zip(refs).enumerate() {
        first_diff(&format!("{name} frame {i}"), &frame_raw(f), r);
    }
}

/// Truncated prefixes, single-byte mutations and random packets must never
/// panic, whatever the decoder returns.
fn never_panic<D: Decoder>(dec: &mut D, pkts: &[Vec<u8>], seed: u32) {
    for p in pkts {
        for cut in [0, 1, 2, 3, 4, 7, 8, 12, 13, 16, 24, 32, 33, 40, p.len() / 2, p.len().saturating_sub(1)] {
            if cut <= p.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&p[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let mut st = seed;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    for _ in 0..64 {
        let len = (rnd() as usize) % 4096;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rnd() as u8;
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&buf)));
        let _ = dec.receive_frame();
    }
    // Mutations of real packets keep the header mostly valid.
    for p in pkts.iter().take(2) {
        for _ in 0..16 {
            let mut m = p.clone();
            if !m.is_empty() {
                let pos = (rnd() as usize) % m.len();
                m[pos] ^= (rnd() as u8) | 1;
            }
            let _ = dec.send_packet(Some(&AVPacket::new(&m)));
            let _ = dec.receive_frame();
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ------------------------------------------------------------------ imm4

#[test]
fn imm4_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::Imm4Decoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_IMM4,
        352,
        240,
        0,
    );
    let frames = decode_all(&mut dec, &packets("imm4", "imm4"));
    let refs = split_ref("imm4", "imm4.yuv420p.frames.raw", 352 * 240 * 3 / 2);
    check_frames("imm4", &frames, &refs);
}

#[test]
fn imm4_never_panics() {
    let mut dec = rustmpeg_codecs_image::Imm4Decoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_IMM4,
        352,
        240,
        0,
    );
    never_panic(&mut dec, &packets("imm4", "imm4"), 0x1234_5678);
}

#[test]
fn imm4_rejects_short_packet() {
    let mut dec = rustmpeg_codecs_image::Imm4Decoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_IMM4,
        352,
        240,
        0,
    );
    let pkt = AVPacket::new(&[0u8; 32]);
    assert!(dec.send_packet(Some(&pkt)).is_err());
}

// ------------------------------------------------------------------ imm5

#[test]
fn imm5_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::Imm5Decoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_IMM5,
        352,
        240,
        0,
    );
    let frames = decode_all(&mut dec, &packets("imm5", "imm5"));
    let refs = split_ref("imm5", "imm5.yuv420p.frames.raw", 352 * 240 * 3 / 2);
    check_frames("imm5", &frames, &refs);
}

#[test]
fn imm5_never_panics() {
    let mut dec = rustmpeg_codecs_image::Imm5Decoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_IMM5,
        352,
        240,
        0,
    );
    never_panic(&mut dec, &packets("imm5", "imm5"), 0x9e37_79b9);
}

// --------------------------------------------------------------- midivid

#[test]
fn midivid_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::MidiVidDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVDV,
        16,
        16,
        0,
    );
    let frames = decode_all(&mut dec, &packets("midivid", "midivid"));
    let refs = split_ref("midivid", "midivid.yuv444p.frames.raw", 16 * 16 * 3);
    check_frames("midivid", &frames, &refs);
}

#[test]
fn midivid_never_panics() {
    let mut dec = rustmpeg_codecs_image::MidiVidDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVDV,
        16,
        16,
        0,
    );
    never_panic(&mut dec, &packets("midivid", "midivid"), 0xdead_beef);
}

#[test]
fn midivid_rejects_odd_dimensions() {
    let mut dec = rustmpeg_codecs_image::MidiVidDecoder::new();
    let par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVDV,
    );
    // width/height are 0 here: init rejects them like av_image_check_size.
    assert!(dec.open(&par).is_err());
}

// -------------------------------------------------------------------- cri

fn run_cri(name: &str) {
    let data = read_fixture("cri", &format!("{name}.cri"));
    let raw = read_fixture("cri", &format!("{name}.cri.raw"));
    let mut dec = rustmpeg_codecs_image::CriDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_CRI,
        0,
        0,
        0,
    );
    let frames = decode_all(&mut dec, &[data]);
    assert_eq!(frames.len(), 1, "{name}: frame count");
    first_diff(name, &frame_raw(&frames[0]), &raw);
}

#[test]
fn cri_12bit_bggr() {
    run_cri("cri12");
}

#[test]
fn cri_16bit_bggr() {
    run_cri("cri16");
}

#[test]
fn cri_10bit_unpack_grbg() {
    run_cri("cri10");
}

#[test]
fn cri_12bit_rggb_flip() {
    run_cri("cri12_flip");
}

#[test]
fn cri_12bit_odd_grbg() {
    run_cri("cri12_odd");
}

#[test]
fn cri_never_panics() {
    let mut dec = rustmpeg_codecs_image::CriDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_CRI,
        0,
        0,
        0,
    );
    let pkts: Vec<Vec<u8>> = ["cri12", "cri10", "cri12_flip"]
        .iter()
        .map(|n| read_fixture("cri", &format!("{n}.cri")))
        .collect();
    never_panic(&mut dec, &pkts, 0x0bad_f00d);
}
