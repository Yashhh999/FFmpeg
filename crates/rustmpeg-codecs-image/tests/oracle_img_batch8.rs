//! Oracle differential tests for image batch 8 (oracle_img_batch8):
//! Miro VideoXL (`xl`), Mirillis FIC (`fic`), innoHeim/Rsupport screen capture
//! (`rscc`/`iscc`) and Dxtory.
//!
//! Packets were extracted from FATE suite samples with
//! `ffprobe -show_packets -show_data` (`-select_streams v:0`) and the
//! reference frames produced with system FFmpeg 9.1 (`-cpuflags 0
//! -threads 1`) decoding to the codec's native pixel format and writing
//! rawvideo:
//! * `tests/xl/pig_*.pkt` + `pig.yuv411p.frames.raw` (all 40 frames,
//!   `vixl/pig-vixl.avi`)
//! * `tests/fic/fic_*.pkt` + `fic.yuv420p.frames.raw` (first two frames,
//!   `fic/fic-partial-2MB.avi`; frame 1 exercises the P/skip-block path)
//! * `tests/rscc/*_*.pkt` + `*.frames.raw` for PAL8 (with its palette),
//!   RGB555LE, BGR24, BGR0 and ISCC/BGRA, plus `*.extradata` where the
//!   decoder needs it (`rscc/{8bpp,16bpp_555,24bpp,32bpp,pip}.avi`)
//! * `tests/dxtory/dxtory_00.pkt` + `dxtory.yuv420p.frames.raw` (the single
//!   decodable frame of `dxtory/dxtory_mic.avi`)
//!
//! Every codec additionally gets never-panic tests on truncated packets and
//! on random junk.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_BGRA, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB555LE,
    AV_PIX_FMT_RGB565LE, AV_PIX_FMT_YUV410P, AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV444P,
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

fn open_par<D: Decoder>(dec: &mut D, id: i32, w: i32, h: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO, id);
    par.width = w;
    par.height = h;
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
        AV_PIX_FMT_YUV411P => {
            let cw = ceil(w, 4);
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, cw, h));
            out.extend(plane_bytes(f, 2, cw, h));
        }
        AV_PIX_FMT_YUV420P => {
            let cw = ceil(w, 2);
            let ch = ceil(h, 2);
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, cw, ch));
            out.extend(plane_bytes(f, 2, cw, ch));
        }
        AV_PIX_FMT_YUV410P => {
            let cw = ceil(w, 4);
            let ch = ceil(h, 4);
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, cw, ch));
            out.extend(plane_bytes(f, 2, cw, ch));
        }
        AV_PIX_FMT_YUV444P => {
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, w, h));
            out.extend(plane_bytes(f, 2, w, h));
        }
        AV_PIX_FMT_PAL8 => {
            out.extend(plane_bytes(f, 0, w, h));
            out.extend(plane_bytes(f, 1, 1024, 1));
        }
        AV_PIX_FMT_RGB555LE | AV_PIX_FMT_RGB565LE => out.extend(plane_bytes(f, 0, w * 2, h)),
        AV_PIX_FMT_RGB24 => out.extend(plane_bytes(f, 0, w * 3, h)),
        AV_PIX_FMT_BGR24 => out.extend(plane_bytes(f, 0, w * 3, h)),
        AV_PIX_FMT_BGRA => out.extend(plane_bytes(f, 0, w * 4, h)),
        x if x == 121 => out.extend(plane_bytes(f, 0, w * 4, h)), // BGR0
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

// ------------------------------------------------------------------- xl

#[test]
fn xl_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::XlDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_VIXL,
        188,
        128,
    );
    let frames = decode_all(&mut dec, &packets("xl", "pig"));
    let refs = split_ref("xl", "pig.yuv411p.frames.raw", 188 * 128 + 2 * 47 * 128);
    assert_eq!(frames.len(), refs.len(), "frame count");
    for (i, (f, r)) in frames.iter().zip(&refs).enumerate() {
        first_diff(&format!("xl frame {i}"), &frame_raw(f), r);
    }
}

// ------------------------------------------------------------------- fic

#[test]
fn fic_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::FicDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_FIC,
        1360,
        768,
    );
    let frames = decode_all(&mut dec, &packets("fic", "fic"));
    let refs = split_ref("fic", "fic.yuv420p.frames.raw", 1360 * 768 + 2 * 680 * 384);
    assert_eq!(frames.len(), refs.len(), "frame count");
    for (i, (f, r)) in frames.iter().zip(&refs).enumerate() {
        first_diff(&format!("fic frame {i}"), &frame_raw(f), r);
    }
}

// ------------------------------------------------------------------ rscc

fn rscc_decode(
    name: &str,
    w: i32,
    h: i32,
    codec_tag: u32,
    bits: i32,
    extradata: Option<&str>,
    palette: Option<&str>,
) -> Vec<AVFrame> {
    let mut dec = rustmpeg_codecs_image::RsccDecoder::new();
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_RSCC,
    );
    par.width = w;
    par.height = h;
    par.codec_tag = codec_tag;
    par.bits_per_coded_sample = bits;
    if let Some(e) = extradata {
        par.extradata = read_fixture("rscc", e);
    }
    dec.open(&par).unwrap();

    // The AVI demuxer publishes the palette as packet side data with the
    // alpha byte forced to 0xFF (`0xFFU<<24 | AV_RL32(...)`), while the
    // stream extradata keeps the raw AVI entry (alpha 0).
    let pal = palette.map(|p| {
        let mut pal = read_fixture("rscc", p);
        for i in 0..pal.len() / 4 {
            pal[i * 4 + 3] = 0xFF;
        }
        pal
    });
    let mut frames = Vec::new();
    for p in packets("rscc", name) {
        let mut pkt = AVPacket::new(&p);
        if let Some(pal) = &pal {
            // AV_PKT_DATA_PALETTE
            pkt.side_data.push((0, pal.clone()));
        }
        dec.send_packet(Some(&pkt)).expect("packet must decode");
        while let Ok(f) = dec.receive_frame() {
            frames.push(f);
        }
    }
    dec.send_packet(None).unwrap();
    while let Ok(f) = dec.receive_frame() {
        frames.push(f);
    }
    frames
}

fn check_rscc(
    name: &str,
    w: i32,
    h: i32,
    codec_tag: u32,
    bits: i32,
    extradata: Option<&str>,
    palette: Option<&str>,
    pix: &str,
    frame_size: usize,
) {
    let frames = rscc_decode(name, w, h, codec_tag, bits, extradata, palette);
    let refs = split_ref("rscc", &format!("{name}.{pix}.frames.raw"), frame_size);
    assert_eq!(frames.len(), refs.len(), "{name}: frame count");
    for (i, (f, r)) in frames.iter().zip(&refs).enumerate() {
        first_diff(&format!("rscc {name} frame {i}"), &frame_raw(f), r);
    }
}

const RSCC_TAG: u32 = 0x4343_5352; // MKTAG('R','S','C','C')
const ISCC_TAG: u32 = 0x4343_5349; // MKTAG('I','S','C','C')

#[test]
fn rscc_pal8_pixel_exact() {
    check_rscc(
        "8bpp",
        854,
        480,
        RSCC_TAG,
        8,
        Some("8bpp.extradata"),
        Some("8bpp.extradata"),
        "pal8",
        854 * 480 + 1024,
    );
}

#[test]
fn rscc_rgb555_pixel_exact() {
    check_rscc(
        "16bpp",
        320,
        240,
        RSCC_TAG,
        16,
        None,
        None,
        "rgb555le",
        320 * 240 * 2,
    );
}

#[test]
fn rscc_bgr24_pixel_exact() {
    check_rscc(
        "24bpp",
        854,
        480,
        RSCC_TAG,
        24,
        None,
        None,
        "bgr24",
        854 * 480 * 3,
    );
}

#[test]
fn rscc_bgr0_pixel_exact() {
    check_rscc(
        "32bpp",
        320,
        240,
        RSCC_TAG,
        32,
        None,
        None,
        "bgr0",
        320 * 240 * 4,
    );
}

#[test]
fn iscc_bgra_pixel_exact() {
    check_rscc(
        "pip",
        1760,
        968,
        ISCC_TAG,
        0,
        Some("pip.extradata"),
        None,
        "bgra",
        1760 * 968 * 4,
    );
}

// ---------------------------------------------------------------- dxtory

#[test]
fn dxtory_pixel_exact() {
    let mut dec = rustmpeg_codecs_image::DxtoryDecoder::new();
    open_par(
        &mut dec,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXTORY,
        1280,
        720,
    );
    let frames = decode_all(&mut dec, &packets("dxtory", "dxtory"));
    let refs = split_ref(
        "dxtory",
        "dxtory.yuv420p.frames.raw",
        1280 * 720 + 2 * 640 * 360,
    );
    assert_eq!(frames.len(), refs.len(), "frame count");
    for (i, (f, r)) in frames.iter().zip(&refs).enumerate() {
        first_diff(&format!("dxtory frame {i}"), &frame_raw(f), r);
    }
}

#[test]
fn dxtory_crafted_pixel_exact() {
    // Crafted AVI/movi packets (16-byte Dxtory header + patterned raw
    // planes) covering every v1 pixel layout and the vertical-flip bit.
    // References decoded with system FFmpeg 9.1.
    let cases: [(&str, &str, usize); 10] = [
        ("crafted_rgb24_v1", "bgr24", 37 * 23 * 3),
        ("crafted_rgb24_v1_flip", "bgr24", 37 * 23 * 3),
        ("crafted_yuv420_v1", "yuv420p", 37 * 23 + 2 * 19 * 12),
        ("crafted_yuv410_v1", "yuv410p", 37 * 23 + 2 * 10 * 6),
        ("crafted_yuv444_v1", "yuv444p", 37 * 23 * 3),
        ("crafted_rgb565_v1", "rgb565le", 37 * 23 * 2),
        ("crafted_rgb555_v1", "rgb555le", 37 * 23 * 2),
        ("crafted_rgb24_v2", "bgr24", 37 * 23 * 3),
        ("crafted_yuv420_v2", "yuv420p", 37 * 23 + 2 * 19 * 12),
        ("crafted_yuv444_v2", "yuv444p", 37 * 23 * 3),
    ];
    for (name, pix, frame_size) in cases {
        let mut dec = rustmpeg_codecs_image::DxtoryDecoder::new();
        open_par(
            &mut dec,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXTORY,
            37,
            23,
        );
        let frames = decode_all(&mut dec, &packets("dxtory", name));
        let refs = split_ref("dxtory", &format!("{name}.{pix}.frames.raw"), frame_size);
        assert_eq!(frames.len(), refs.len(), "{name}: frame count");
        for (i, (f, r)) in frames.iter().zip(&refs).enumerate() {
            first_diff(&format!("{name} frame {i}"), &frame_raw(f), r);
        }
    }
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
    let xl = packets("xl", "pig");
    let fic = packets("fic", "fic");
    let rscc = packets("rscc", "32bpp");
    let dxtory = packets("dxtory", "dxtory");

    for &cut in &[
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 11, 15, 16, 17, 23, 27, 31, 32, 63, 64, 65, 127, 128, 255,
        256, 257, 1000, 4095, 4096,
    ] {
        if cut <= xl[0].len() {
            let mut d = rustmpeg_codecs_image::XlDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_VIXL,
                188,
                128,
            );
            drain(&mut d, &xl[0][..cut]);
        }
        if cut <= fic[0].len() {
            let mut d = rustmpeg_codecs_image::FicDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_FIC,
                1360,
                768,
            );
            drain(&mut d, &fic[0][..cut]);
        }
        if cut <= rscc[0].len() {
            let mut d = rustmpeg_codecs_image::RsccDecoder::new();
            let mut par = AVCodecParameters::new(
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_RSCC,
            );
            par.width = 320;
            par.height = 240;
            par.codec_tag = RSCC_TAG;
            par.bits_per_coded_sample = 32;
            d.open(&par).unwrap();
            drain(&mut d, &rscc[0][..cut]);
        }
        if cut <= dxtory[0].len() {
            let mut d = rustmpeg_codecs_image::DxtoryDecoder::new();
            open_par(
                &mut d,
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXTORY,
                1280,
                720,
            );
            drain(&mut d, &dxtory[0][..cut]);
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

        let mut d = rustmpeg_codecs_image::XlDecoder::new();
        open_par(
            &mut d,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_VIXL,
            188,
            128,
        );
        drain(&mut d, &data);

        let mut d = rustmpeg_codecs_image::FicDecoder::new();
        open_par(
            &mut d,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_FIC,
            1360,
            768,
        );
        drain(&mut d, &data);

        let mut d = rustmpeg_codecs_image::RsccDecoder::new();
        let mut par = AVCodecParameters::new(
            rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_RSCC,
        );
        par.width = 320;
        par.height = 240;
        par.codec_tag = RSCC_TAG;
        par.bits_per_coded_sample = 32;
        d.open(&par).unwrap();
        drain(&mut d, &data);

        let mut d = rustmpeg_codecs_image::DxtoryDecoder::new();
        open_par(
            &mut d,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXTORY,
            1280,
            720,
        );
        drain(&mut d, &data);
    }
}

#[test]
fn decoders_never_panic_on_mutated_packets() {
    let cases: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("xl", packets("xl", "pig")),
        ("fic", packets("fic", "fic")),
        ("rscc", packets("rscc", "32bpp")),
        ("dxtory", packets("dxtory", "dxtory")),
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
                    "xl" => {
                        let mut d = rustmpeg_codecs_image::XlDecoder::new();
                        open_par(
                            &mut d,
                            rustmpeg_codec_core::codec_id::AV_CODEC_ID_VIXL,
                            188,
                            128,
                        );
                        drain(&mut d, &mutated);
                    }
                    "fic" => {
                        let mut d = rustmpeg_codecs_image::FicDecoder::new();
                        open_par(
                            &mut d,
                            rustmpeg_codec_core::codec_id::AV_CODEC_ID_FIC,
                            1360,
                            768,
                        );
                        drain(&mut d, &mutated);
                    }
                    "rscc" => {
                        let mut d = rustmpeg_codecs_image::RsccDecoder::new();
                        let mut par = AVCodecParameters::new(
                            rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
                            rustmpeg_codec_core::codec_id::AV_CODEC_ID_RSCC,
                        );
                        par.width = 320;
                        par.height = 240;
                        par.codec_tag = RSCC_TAG;
                        par.bits_per_coded_sample = 32;
                        d.open(&par).unwrap();
                        drain(&mut d, &mutated);
                    }
                    _ => {
                        let mut d = rustmpeg_codecs_image::DxtoryDecoder::new();
                        open_par(
                            &mut d,
                            rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXTORY,
                            1280,
                            720,
                        );
                        drain(&mut d, &mutated);
                    }
                }
            }
        }
    }
}
