//! Batch tests for SGI / SunRaster / XBM decoders using oracle
//! encoders (sgi, sunrast, xbm all exist upstream).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_image::{SgiDecoder, SunrastDecoder, XbmDecoder};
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

fn encode_decode(name: &str, encoder: &str, in_pix: &str, ext: &str) -> (Vec<u8>, Vec<u8>) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w27i_{name}_{}", std::process::id()));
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
    let _ = std::fs::remove_dir_all(&dir);
    (data, raw)
}

fn planes_of(frame: &rustmpeg_util::AVFrame, n: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for p in 0..n {
        out.extend_from_slice(frame.plane(p));
    }
    out
}

#[test]
fn sgi_gbrp() {
    let (data, raw) = encode_decode("sgi", "sgi", "gbrp", "sgi");
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SGI);
    let mut dec = SgiDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let frame = dec.receive_frame().unwrap();
    // GBRP planes in frame order; rawvideo gbrp order is G,B,R
    let ours = planes_of(&frame, 3);
    assert_eq!(&ours[..raw.len()], &raw[..], "sgi gbrp mismatch");
}

#[test]
fn sunrast_bgr24() {
    let (data, raw) = encode_decode("sun", "sunrast", "bgr24", "sun");
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SUNRAST);
    let mut dec = SunrastDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..raw.len()], &raw[..], "sunrast bgr24 mismatch");
}

#[test]
fn xbm_mono() {
    let (data, raw) = encode_decode("xbm", "xbm", "monow", "xbm");
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_XBM);
    let mut dec = XbmDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..raw.len()], &raw[..], "xbm mismatch");
}
