//! FFV1 oracle: system ffmpeg encodes testsrc with ffv1 into AVI,
//! we demux with our AVI demuxer and decode, comparing raw planes.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FFV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::ffv1dec::Ffv1Decoder;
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
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            return c.into_os_string();
        }
    }
    panic!("system ffmpeg not found on PATH");
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(out.status.success(), "{what}: {}", String::from_utf8_lossy(&out.stderr));
}

fn check(pix_fmt: &str, level: Option<&str>) {
    let tag = format!("{}_l{}", pix_fmt.replace(['p', 'l', 'e'], ""), level.unwrap_or("d"));
    let dir = std::env::temp_dir().join(format!("rustmpeg_ffv1_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    let mut cmd = Command::new(system_ffmpeg());
    cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"]);
    cmd.args(["-pix_fmt", pix_fmt, "-c:v", "ffv1"]);
    if let Some(l) = level {
        cmd.args(["-level", l]);
    }
    run_ok(cmd.arg(&avi_path), "encode ffv1");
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
    let par0 = ctx.streams[0].codecpar.clone();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FFV1);
    par.width = par0.width;
    par.height = par0.height;
    par.extradata = par0.extradata.clone();
    par.bits_per_coded_sample = par0.bits_per_coded_sample;
    let mut dec = Ffv1Decoder::new();
    dec.open(&par).unwrap();
    let mut ours: Vec<u8> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.stream_index != 0 {
                    continue;
                }
                dec.send_packet(Some(&p)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => {
                            for i in 0..4 {
                                ours.extend_from_slice(f.plane(i));
                            }
                        }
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
            Ok(f) => {
                for i in 0..4 {
                    ours.extend_from_slice(f.plane(i));
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(ours.len(), raw.len(), "size ours={} raw={} fmt={pix_fmt} level={level:?}", ours.len(), raw.len());
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!("ffv1 {pix_fmt} {level:?} mismatch at {fd}: ours={:?} expect={:?}", &ours[fd.saturating_sub(4)..(fd + 8).min(ours.len())], &raw[fd.saturating_sub(4)..(fd + 8).min(raw.len())]);
    }
}

#[test]
fn ffv1_yuv420p_v3() {
    check("yuv420p", Some("3"));
}

#[test]
fn ffv1_yuv444p_v3() {
    check("yuv444p", Some("3"));
}

#[test]
fn ffv1_gbrp_v3() {
    check("gbrp10le", Some("3"));
}

#[test]
fn ffv1_yuv420p10_v3() {
    check("yuv420p10le", Some("3"));
}

#[test]
fn ffv1_yuv420p_v1() {
    check("yuv420p", Some("1"));
}
