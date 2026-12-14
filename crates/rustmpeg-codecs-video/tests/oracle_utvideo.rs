//! Oracle differential for the Ut Video decoder: encode testsrc with
//! system ffmpeg (utvideo encoder, yuv420p and gbrp), demux with our
//! AVI demuxer, decode with ours, compare planes bit-exact against
//! system ffmpeg decode to rawvideo.

use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::utvideo::UtvideoDecoder;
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

fn check(name: &str, pix_fmt: &str, pred: &str) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_utv_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", pix_fmt, "-c:v", "utvideo", "-pred", pred])
            .arg(&avi_path),
        "encode utvideo",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&avi_path)
            .args(["-f", "rawvideo", "-pix_fmt", pix_fmt])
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
    let mut dec = UtvideoDecoder::new();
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
    // expected raw frame size from pix fmt dims
    let (w, h) = (64usize, 48usize);
    let frame_bytes = match pix_fmt {
        "yuv422p" => w * h + 2 * (w / 2) * h,
        "yuv444p" | "gbrp" => w * h * 3,
        _ => w * h * 3 / 2,
    };
    assert_eq!(raw.len(), frames.len() * frame_bytes, "{name}: frame count/size");
    for (fi, f) in frames.iter().enumerate() {
        let nch = 3usize;
        for c in 0..nch {
            let plane = f.plane(c);
            let off = fi * frame_bytes;
            let (pw, ph) = plane_dims(pix_fmt, w, h, c);
            assert_eq!(plane.len() >= pw * ph, true);
            let expect = &raw[off + plane_offset(pix_fmt, w, h, c)..off + plane_offset(pix_fmt, w, h, c) + pw * ph];
            if &plane[..pw * ph] != expect {
                let fd = (0..pw * ph).find(|&k| plane[k] != expect[k]).unwrap();
                panic!(
                    "{name} frame {fi} plane {c} mismatch first_diff={fd} (x={},y={}) ours={:?} expect={:?}",
                    fd % pw, fd / pw,
                    &plane[fd.saturating_sub(4)..(fd + 4).min(pw * ph)],
                    &expect[fd.saturating_sub(4)..(fd + 4).min(pw * ph)]
                );
            }
            let _ = off;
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
fn utvideo_yuv420_median() {
    check("yuv420med", "yuv420p", "median");
}

#[test]
fn utvideo_yuv420_left() {
    check("yuv420left", "yuv420p", "left");
}

#[test]
fn utvideo_yuv420_none() {
    check("yuv420none", "yuv420p", "none");
}

#[test]
fn utvideo_gbrp_median() {
    check("gbrpmed", "gbrp", "median");
}
