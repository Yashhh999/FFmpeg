//! Oracle differential for LCL decoders (MSZH + ZLIB): encode testsrc
//! with system ffmpeg into AVI, demux with our AVI demuxer, decode
//! with ours, compare planes bit-exact vs system ffmpeg decode.

use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::lcl::LclDecoder;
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

fn check(name: &str, encoder: &str, pix_fmt: &str) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_lcl_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", pix_fmt, "-c:v", encoder])
            .arg(&avi_path),
        "encode lcl",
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
    let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();
    let mut dec = LclDecoder::new(par.codec_id);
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
    let frame_bytes = match pix_fmt {
        "bgr24" => w * h * 3,
        "yuv444p" => w * h * 3,
        _ => w * h * 3 / 2,
    };
    assert_eq!(raw.len(), frames.len() * frame_bytes, "{name}: frame count");
    for (fi, f) in frames.iter().enumerate() {
        let off = fi * frame_bytes;
        if pix_fmt == "bgr24" {
            let plane = f.plane(0);
            assert_eq!(&plane[..frame_bytes], &raw[off..off + frame_bytes], "{name} frame {fi} mismatch");
        } else {
            // planar: Y plane then U,V at half rate (420) or full (444)
            let (pw1, ph1) = if pix_fmt == "yuv444p" { (w, h) } else { (w / 2, h / 2) };
            let y = f.plane(0);
            assert_eq!(&y[..w * h], &raw[off..off + w * h], "{name} frame {fi} Y mismatch");
            let u = f.plane(1);
            assert_eq!(&u[..pw1 * ph1], &raw[off + w * h..off + w * h + pw1 * ph1], "{name} frame {fi} U mismatch");
            let v = f.plane(2);
            assert_eq!(&v[..pw1 * ph1], &raw[off + w * h + pw1 * ph1..off + w * h + 2 * pw1 * ph1], "{name} frame {fi} V mismatch");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lcl_zlib_bgr24() {
    check("zlibbgr", "zlib", "bgr24");
}
