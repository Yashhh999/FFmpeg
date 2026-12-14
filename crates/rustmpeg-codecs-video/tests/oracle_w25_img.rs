//! Oracle differential for QOI / Alias PIX decoders: encode testsrc
//! with system ffmpeg, decode packets directly (single-image files)
//! with ours, compare bit-exact against system ffmpeg decode.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::aliaspix::AliasPixDecoder;
use rustmpeg_codecs_video::qoi::QoiDecoder;
use rustmpeg_util::AVPacket;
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

fn check(name: &str, encoder: &str, in_pix: &str, ext: &str) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w25_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img_path = dir.join(format!("in.{ext}"));
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=1:duration=1"])
            .args(["-frames:v", "1", "-c:v", encoder, "-pix_fmt", in_pix])
            .arg(&img_path),
        "encode image",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&img_path)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", in_pix])
            .arg(&raw_path),
        "oracle decode",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let data = std::fs::read(&img_path).unwrap();
    let mut par = AVCodecParameters::new(rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO, match encoder {
        "qoi" => AV_CODEC_ID_QOI,
        _ => AV_CODEC_ID_ALIAS_PIX,
    });
    par.width = 64;
    par.height = 48;
    // Strip container header bytes by feeding whole file only for raw
    // image formats; ffmpeg image2 muxer writes a single packet whose
    // payload is the codec frame. For .qoi/.pix the file IS the frame.
    let pkt = AVPacket::new(&data);
    let frame = match encoder {
        "qoi" => {
            let mut dec = QoiDecoder::new();
            dec.open(&par).unwrap();
            dec.send_packet(Some(&pkt)).unwrap();
            dec.receive_frame().unwrap()
        }
        _ => {
            let mut dec = AliasPixDecoder::new();
            dec.open(&par).unwrap();
            dec.send_packet(Some(&pkt)).unwrap();
            dec.receive_frame().unwrap()
        }
    };
    let plane = frame.plane(0);
    assert_eq!(&plane[..raw.len()], &raw[..], "{name} plane mismatch");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qoi_rgb24() {
    check("qoirgb", "qoi", "rgb24", "qoi");
}

#[test]
fn alias_pix_bgr24() {
    check("aliasbgr", "alias_pix", "bgr24", "pix");
}
