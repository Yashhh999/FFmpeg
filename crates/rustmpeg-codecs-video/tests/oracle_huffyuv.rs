//! Oracle differential for the Huffyuv decoder: encode testsrc with
//! system ffmpeg (huffyuv encoder), demux with our AVI demuxer,
//! decode with ours, compare planes bit-exact against system ffmpeg
//! decode to rawvideo.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::huffyuv::HuffyuvDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::InputFormat as _;
use rustmpeg_formats_avi::AviDemuxer;
use rustmpeg_util::AVERROR_EOF;
use std::process::Command;

fn system_ffmpeg() -> std::ffi::OsString {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return p;
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        let in_target = c.components().any(|x| x.as_os_str() == "target");
        if !in_target && c.is_file() {
            return c.into_os_string();
        }
    }
    panic!("system ffmpeg not found on PATH");
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(out.status.success(), "{what}: {}", String::from_utf8_lossy(&out.stderr));
}

fn check(name: &str, pix_fmt: &str, encoder: &str, pred: &str) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_huff_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", pix_fmt, "-c:v", encoder, "-pred", pred])
            .arg(&avi_path),
        "encode huffyuv",
    );
    // huffyuv stores a 422 bitstream even for yuv420p input (extradata
    // bpp=16); the decoder emits yuv422p. Reference must be decoded in
    // the decoder's native format, then compared plane-by-plane.
    let cmp_fmt = if pix_fmt == "yuv420p" { "yuv422p" } else { pix_fmt };
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&avi_path)
            .args(["-f", "rawvideo", "-pix_fmt", cmp_fmt])
            .arg(&raw_path),
        "oracle decode",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let data = std::fs::read(&avi_path).unwrap();
    let mut demux = AviDemuxer::new();
    let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();
    let mut dec = HuffyuvDecoder::new(par.codec_id);
    dec.open(&par).unwrap();
    let mut frames: Vec<rustmpeg_util::AVFrame> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.stream_index != 0 {
                    continue;
                }
                dec.send_packet(Some(&p)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => frames.push(f),
                        Err(e) if e == AVERROR_EAGAIN => break,
                        Err(e) => panic!("decode error {e}"),
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }
    let (w, h) = (64usize, 48usize);
    let frame_bytes = match cmp_fmt {
        "yuv422p" => w * h + 2 * (w / 2) * h,
        "yuv444p" | "gbrp" => w * h * 3,
        "bgr24" => w * h * 3,
        "bgra" => w * h * 4,
        _ => w * h * 3 / 2,
    };
    assert_eq!(raw.len(), frames.len() * frame_bytes, "{name}: frame count");
    for (fi, f) in frames.iter().enumerate() {
        let off = fi * frame_bytes;
        match pix_fmt {
            "bgr24" => {
                // decoder emits AV_PIX_FMT_0RGB (4bpp BGRA, A=255 via seed);
                // reference raw is bgr24 (3bpp). Compare BGR triples.
                let plane = f.plane(0);
                let expect = &raw[off..off + frame_bytes];
                let mut ours = Vec::with_capacity(frame_bytes);
                for px in plane[..w * h * 4].chunks_exact(4) {
                    ours.extend_from_slice(&px[..3]);
                }
                assert_eq!(&ours[..], expect, "{name} frame {fi} packed mismatch");
            }
            "bgra" => {
                let plane = f.plane(0);
                let expect = &raw[off..off + frame_bytes];
                assert_eq!(&plane[..frame_bytes], expect, "{name} frame {fi} packed mismatch");
            }
            _ => {
                for c in 0..3 {
                    let plane = f.plane(c);
                    let (pw, ph) = plane_dims(cmp_fmt, w, h, c);
                    let poff = off + plane_offset(cmp_fmt, w, h, c);
                    let expect = &raw[poff..poff + pw * ph];
                    if &plane[..pw * ph] != expect {
                        let fd = (0..pw * ph).find(|&k| plane[k] != expect[k]).unwrap();
                        panic!("{name} frame {fi} plane {c} mismatch first_diff={fd} (x={},y={}) ours={:?} expect={:?}", fd % pw, fd / pw, &plane[fd.saturating_sub(4)..(fd + 4).min(pw * ph)], &expect[fd.saturating_sub(4)..(fd + 4).min(pw * ph)]);
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn plane_dims(pix: &str, w: usize, h: usize, c: usize) -> (usize, usize) {
    match pix {
        "yuv420p" => {
            if c == 0 { (w, h) } else { (w / 2, h / 2) }
        }
        "yuv422p" => {
            if c == 0 { (w, h) } else { (w / 2, h) }
        }
        _ => (w, h),
    }
}

fn plane_offset(pix: &str, w: usize, h: usize, c: usize) -> usize {
    let mut off = 0usize;
    for i in 0..c {
        let (pw, ph) = plane_dims(pix, w, h, i);
        off += pw * ph;
    }
    off
}

#[test]
fn huffyuv_yuv420_median() {
    check("yuv420med", "yuv420p", "huffyuv", "median");
}

#[test]
fn huffyuv_yuv420_left() {
    check("yuv420left", "yuv420p", "huffyuv", "left");
}

#[test]
fn huffyuv_bgr24_left() {
    check("bgr24left", "bgr24", "huffyuv", "left");
}

#[test]
fn ffvhuff_yuv422_median() {
    check("ffv422med", "yuv422p", "ffvhuff", "median");
}
