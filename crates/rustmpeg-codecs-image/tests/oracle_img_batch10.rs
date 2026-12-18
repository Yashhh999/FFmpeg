//! Batch 10 oracle tests: MatchWare Screen Capture (`mwsc`), CPiA video
//! (`cpia`) and WinCAM Motion Video (`wcmv`).
//!
//! * `tests/mwsc/` holds the first four packets of `V-codecs/MWSC.avi`
//!   (samples.ffmpeg.org) plus the first four reference frames decoded by
//!   system FFmpeg 9.1 (`-cpuflags 0 -threads 1`) to the codec's native
//!   BGR24. Packet 0 is an intra frame, the rest are tiny P frames.
//! * `tests/cpia/` holds crafted CPiA packets (raw and compressed lines,
//!   even and odd sizes) and the reference YUV420P frames decoded by FFmpeg
//!   9.1 from the same packets.
//! * `tests/wcmv/` holds crafted WCMV packets (inline descriptors, the
//!   compressed-descriptor path with more than five blocks, `blocks == 0`
//!   repeat frames, and 16/24/32 bpp) plus the reference frames decoded by
//!   FFmpeg 9.1. The WCMV bitstream is a single continuous zlib stream
//!   across packets, as upstream keeps one `z_stream` without resetting it.
//!
//! Every codec additionally gets never-panic tests on truncated, mutated
//! and random packets.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGRA, AV_PIX_FMT_BGR24, AV_PIX_FMT_RGB565LE, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P,
};
use rustmpeg_util::{AVFrame, AVPacket};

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
        AV_PIX_FMT_YUV422P => {
            let cw = ceil(w, 2);
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, cw, h));
            out.extend(plane_bytes(f, 2, cw, h));
        }
        AV_PIX_FMT_BGR24 => out.extend(plane_bytes(f, 0, w * 3, h)),
        AV_PIX_FMT_RGB565LE => out.extend(plane_bytes(f, 0, w * 2, h)),
        AV_PIX_FMT_BGRA => out.extend(plane_bytes(f, 0, w * 4, h)),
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

// ------------------------------------------------------------------ mwsc

#[test]
fn mwsc_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::MwscDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_MWSC,
        640,
        480,
        0,
    );
    let frames = decode_all(&mut dec, &packets("mwsc", "mwsc"));
    let refs = split_ref("mwsc", "mwsc.bgr24.frames.raw", 640 * 480 * 3);
    check_frames("mwsc", &frames, &refs);
}

// ------------------------------------------------------------------ cpia

fn run_cpia(seq: &str, w: i32, h: i32) {
    let mut dec = rustmpeg_codecs_image::CpiaDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_CPIA,
        w,
        h,
        0,
    );
    let pkts: Vec<Vec<u8>> = (0..)
        .map_while(|i| {
            let n = format!("{seq}_{i:02}.bin");
            fixture_exists("cpia", &n).then(|| read_fixture("cpia", &n))
        })
        .collect();
    assert!(!pkts.is_empty());
    let frames = decode_all(&mut dec, &pkts);
    let frame_size = w as usize * h as usize + 2 * (w as usize / 2) * (h as usize / 2);
    let refs = split_ref("cpia", &format!("{seq}.yuv420p.frames.raw"), frame_size);
    check_frames(seq, &frames, &refs);
}

#[test]
fn cpia_pixel_exact() {
    run_cpia("cpia16", 16, 8);
    run_cpia("cpia32", 32, 10);
}

// ------------------------------------------------------------------ wcmv

fn run_wcmv(name: &str, w: i32, h: i32, bps: i32, pix: &str, frame_size: usize) {
    let mut dec = rustmpeg_codecs_image::WcmvDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_WCMV,
        w,
        h,
        bps,
    );
    let frames = decode_all(&mut dec, &packets("wcmv", name));
    let refs = split_ref("wcmv", &format!("{name}.{pix}.frames.raw"), frame_size);
    check_frames(name, &frames, &refs);
}

#[test]
fn wcmv_bgr24_pixel_exact() {
    // intra, blocks==0 repeat, two inline blocks, six compressed-descriptor
    // blocks; the row stream is one zlib stream continued across packets.
    run_wcmv("wcmv24", 8, 4, 24, "bgr24", 8 * 4 * 3);
}

#[test]
fn wcmv_rgb565_pixel_exact() {
    run_wcmv("wcmv16", 16, 10, 16, "rgb565le", 16 * 10 * 2);
}

#[test]
fn wcmv_bgra_pixel_exact() {
    run_wcmv("wcmv32", 8, 4, 32, "bgra", 8 * 4 * 4);
}

// ------------------------------------------------------------------ mvha

#[test]
fn mvha_pixel_exact() {
    // Two LZYV packets (zlib rows) interleaved with two HUFY packets (12-bit
    // and 3-bit probability coding, custom Huffman tree).
    let mut dec = rustmpeg_codecs_image::MvhaDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVHA,
        32,
        10,
        0,
    );
    let pkts = packets("mvha", "mvha");
    assert_eq!(pkts.len(), 4);
    let frames = decode_all(&mut dec, &pkts);
    let refs = split_ref("mvha", "mvha.yuv422p.frames.raw", 32 * 10 + 2 * 16 * 10);
    check_frames("mvha", &frames, &refs);
}

// ------------------------------------------------- never-panic robustness

fn drain<D: Decoder>(dec: &mut D, data: &[u8]) {
    let pkt = AVPacket::new(data);
    let _ = dec.send_packet(Some(&pkt));
    for _ in 0..8 {
        if dec.receive_frame().is_err() {
            break;
        }
    }
}

#[test]
fn decoders_never_panic_on_truncated_packets() {
    let mwsc = packets("mwsc", "mwsc");
    let cpia = read_fixture("cpia", "cpia16_00.bin");
    let wcmv = packets("wcmv", "wcmv24");
    let mvha = read_fixture("mvha", "mvha_00.pkt");

    for &cut in &[
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 11, 15, 16, 17, 23, 27, 31, 32, 63, 64, 65, 127, 128, 255,
        256, 257, 1000, 4095, 4096,
    ] {
        if cut <= mwsc[0].len() {
            let mut d = rustmpeg_codecs_image::MwscDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_MWSC,
                640,
                480,
                0,
            );
            drain(&mut d, &mwsc[0][..cut]);
        }
        if cut <= cpia.len() {
            let mut d = rustmpeg_codecs_image::CpiaDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_CPIA,
                16,
                8,
                0,
            );
            drain(&mut d, &cpia[..cut]);
        }
        if cut <= wcmv[0].len() {
            let mut d = rustmpeg_codecs_image::WcmvDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_WCMV,
                8,
                4,
                24,
            );
            drain(&mut d, &wcmv[0][..cut]);
        }
        if cut <= mvha.len() {
            let mut d = rustmpeg_codecs_image::MvhaDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVHA,
                32,
                10,
                0,
            );
            drain(&mut d, &mvha[..cut]);
        }
    }
}

#[test]
fn wcmv_never_panic_on_truncated_stream() {
    // Truncating later packets of the continuous zlib stream must not panic
    // either (the row replay just sees a shorter stream).
    let pkts = packets("wcmv", "wcmv24");
    for take in 1..=pkts.len() {
        for &cut in &[0usize, 1, 2, 3, 7, 13, 21] {
            let mut d = rustmpeg_codecs_image::WcmvDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_WCMV,
                8,
                4,
                24,
            );
            for (i, p) in pkts.iter().take(take).enumerate() {
                let end = if i + 1 == take { cut.min(p.len()) } else { p.len() };
                drain(&mut d, &p[..end]);
            }
        }
    }
}

#[test]
fn decoders_never_panic_on_junk() {
    let mut seed = 0xdead_beefu32;
    for _case in 0..24 {
        let mut data = Vec::with_capacity(512);
        for _ in 0..512 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((seed >> 16) as u8);
        }

        let mut d = rustmpeg_codecs_image::MwscDecoder::new();
        open_par(
            &mut d,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_MWSC,
            64,
            48,
            0,
        );
        drain(&mut d, &data);

        let mut d = rustmpeg_codecs_image::CpiaDecoder::new();
        open_par(
            &mut d,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_CPIA,
            16,
            8,
            0,
        );
        drain(&mut d, &data);

        let mut d = rustmpeg_codecs_image::WcmvDecoder::new();
        open_par(
            &mut d,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_WCMV,
            16,
            10,
            24,
        );
        drain(&mut d, &data);

        let mut d = rustmpeg_codecs_image::MvhaDecoder::new();
        open_par(
            &mut d,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVHA,
            32,
            10,
            0,
        );
        drain(&mut d, &data);
    }
}

#[test]
fn decoders_never_panic_on_mutated_packets() {
    let cases: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("mwsc", packets("mwsc", "mwsc")),
        ("wcmv", packets("wcmv", "wcmv24")),
        ("mvha", packets("mvha", "mvha")),
    ];
    let mut seed = 0x1234_5678u32;
    for (kind, pkts) in cases {
        for p in pkts.iter().take(2) {
            for _round in 0..4 {
                let mut mutated = p.clone();
                for _ in 0..32 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let pos = (seed as usize >> 8) % mutated.len();
                    mutated[pos] ^= (seed >> 24) as u8;
                }
                match kind {
                    "mwsc" => {
                        let mut d = rustmpeg_codecs_image::MwscDecoder::new();
                        open_par(
                            &mut d,
                            rustmpeg_codec_core::codec_id::AV_CODEC_ID_MWSC,
                            640,
                            480,
                            0,
                        );
                        drain(&mut d, &mutated);
                    }
                    "mvha" => {
                        let mut d = rustmpeg_codecs_image::MvhaDecoder::new();
                        open_par(
                            &mut d,
                            rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVHA,
                            32,
                            10,
                            0,
                        );
                        drain(&mut d, &mutated);
                    }
                    _ => {
                        let mut d = rustmpeg_codecs_image::WcmvDecoder::new();
                        open_par(
                            &mut d,
                            rustmpeg_codec_core::codec_id::AV_CODEC_ID_WCMV,
                            8,
                            4,
                            24,
                        );
                        drain(&mut d, &mutated);
                    }
                }
            }
        }
    }
}
