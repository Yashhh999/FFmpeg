//! Byte-exact comparison of `rustmpeg-swscale` against the system FFmpeg 9.1
//! oracle.
//!
//! Fixtures live under `tests/convert/`: `manifest.txt` lists
//! `name src_fmt dst_fmt src_w src_h dst_w dst_h flags src_bytes ref_bytes`,
//! `NAME.src` is the raw input frame and `NAME.ref` the oracle's raw output.
//! Inputs and references were produced with `ffmpeg -cpuflags 0` (pure C
//! swscale).

use std::fs;
use std::path::{Path, PathBuf};

use rustmpeg_swscale::scale::SwsContext;
use rustmpeg_swscale::sws_scale_frame;
use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes};
use rustmpeg_util::{AVBuffer, AVFrame};

fn convert_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/convert")
}

struct Fixture {
    name: String,
    src_fmt: i32,
    dst_fmt: i32,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    flags: i32,
    src_bytes: usize,
    ref_bytes: usize,
}

fn fmt_by_name(name: &str) -> i32 {
    use rustmpeg_swscale::fmt as sf;
    if let Some(f) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(name) {
        return f;
    }
    // Native-endian aliases accepted by the FFmpeg CLI but absent from the
    // descriptor name table.
    match name {
        "rgb32" => sf::AV_PIX_FMT_RGB32,
        "rgb32_1" => sf::AV_PIX_FMT_RGB32_1,
        "bgr32" => sf::AV_PIX_FMT_BGR32,
        "bgr32_1" => sf::AV_PIX_FMT_BGR32_1,
        _ => panic!("unknown pixel format {name}"),
    }
}

fn load_manifest() -> Vec<Fixture> {
    let text = fs::read_to_string(convert_dir().join("manifest.txt")).expect("manifest.txt");
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        assert!(f.len() >= 10, "bad manifest line: {line}");
        out.push(Fixture {
            name: f[0].to_string(),
            src_fmt: fmt_by_name(f[1]),
            dst_fmt: fmt_by_name(f[2]),
            src_w: f[3].parse().unwrap(),
            src_h: f[4].parse().unwrap(),
            dst_w: f[5].parse().unwrap(),
            dst_h: f[6].parse().unwrap(),
            flags: f[7].parse().unwrap(),
            src_bytes: f[8].parse().unwrap(),
            ref_bytes: f[9].parse().unwrap(),
        });
    }
    out
}

/// Build an `AVFrame` with tight linesizes from raw plane data.
fn frame_from_raw(fmt: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let linesizes = av_image_fill_linesizes(fmt, w).unwrap();
    let sizes = av_image_fill_plane_sizes(fmt, h, &linesizes).unwrap();
    let mut frame = AVFrame::new();
    frame.width = w;
    frame.height = h;
    frame.format = fmt;
    let mut off = 0usize;
    for p in 0..4 {
        frame.linesize[p] = linesizes[p];
        if sizes[p] > 0 {
            let n = sizes[p] as usize;
            frame.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + n]));
            frame.data_offset[p] = 0;
            off += n;
        }
    }
    assert_eq!(off, raw.len(), "raw frame size mismatch for fmt {fmt}");
    frame
}

/// Serialize an `AVFrame` to tight raw plane data (rawvideo layout).
fn frame_to_raw(frame: &AVFrame) -> Vec<u8> {
    let linesizes = av_image_fill_linesizes(frame.format, frame.width).unwrap();
    let sizes = av_image_fill_plane_sizes(frame.format, frame.height, &linesizes).unwrap();
    let mut out = Vec::new();
    for p in 0..4 {
        if sizes[p] > 0 {
            let plane = frame.plane(p);
            let stride = frame.linesize[p] as usize;
            let row = linesizes[p] as usize;
            let height = plane_height(frame, p);
            for y in 0..height {
                out.extend_from_slice(&plane[y * stride..y * stride + row]);
            }
        }
    }
    out
}

fn plane_height(frame: &AVFrame, p: usize) -> usize {
    let desc = rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get(frame.format).unwrap();
    let vsub = desc.log2_chroma_h as usize;
    if p == 1 || p == 2 {
        ((frame.height as usize) + (1 << vsub) - 1) >> vsub
    } else {
        frame.height as usize
    }
}

#[test]
fn oracle_matrix_byte_exact() {
    let fixtures = load_manifest();
    assert!(!fixtures.is_empty(), "no fixtures");
    let dir = convert_dir();
    let mut failures = Vec::new();
    for fx in &fixtures {
        let src_raw = fs::read(dir.join(format!("{}.src", fx.name))).expect("src fixture");
        let reference = fs::read(dir.join(format!("{}.ref", fx.name))).expect("ref fixture");
        assert_eq!(src_raw.len(), fx.src_bytes, "{}: src size", fx.name);
        assert_eq!(reference.len(), fx.ref_bytes, "{}: ref size", fx.name);

        let src = frame_from_raw(fx.src_fmt, fx.src_w, fx.src_h, &src_raw);
        let ctx = SwsContext {
            src_w: fx.src_w,
            src_h: fx.src_h,
            src_fmt: fx.src_fmt,
            dst_w: fx.dst_w,
            dst_h: fx.dst_h,
            dst_fmt: fx.dst_fmt,
            flags: fx.flags,
            param: [0.0, 0.6],
        };
        let out = match sws_scale_frame(&src, &ctx) {
            Ok(f) => f,
            Err(e) => {
                failures.push(format!("{}: converter error {}", fx.name, e.code()));
                continue;
            }
        };
        let got = frame_to_raw(&out);
        if got != reference {
            let first = got
                .iter()
                .zip(reference.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(reference.len()));
            let diff = got
                .iter()
                .zip(reference.iter())
                .filter(|(a, b)| a != b)
                .count();
            let ctx_lo = first.saturating_sub(4).min(got.len());
            let ctx_hi = (first + 4).min(got.len());
            failures.push(format!(
                "{}: {} differing bytes, first at {}: got {:?} want {:?} (len got {} want {})",
                fx.name,
                diff,
                first,
                &got[ctx_lo..ctx_hi],
                &reference[ctx_lo..ctx_hi.min(reference.len())],
                got.len(),
                reference.len()
            ));
        }
    }
    if !failures.is_empty() {
        panic!(
            "{} of {} fixtures differ from the oracle:\n{}",
            failures.len(),
            fixtures.len(),
            failures.join("\n")
        );
    }
}
