//! Wave-30 image tests: single-image oracle encodes for
//! DPX/PCX/XFACE/XWD/VBN/WBMP + synthetic PNM packets.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_image::{DpxDecoder, PcxDecoder, PnmDecoder, VbnDecoder, WbmpDecoder, XfaceDecoder, XwdDecoder};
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

fn enc_dec(name: &str, encoder: &str, in_pix: &str, ext: &str, size: &str) -> (Vec<u8>, Vec<u8>) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w30i_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img_path = dir.join(format!("in.{ext}"));
    let raw_path = dir.join("ref.raw");
    let src = format!("testsrc=size={size}:rate=1:duration=1");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", &src])
            .args(["-frames:v", "1", "-c:v", encoder, "-pix_fmt", in_pix])
            .arg(&img_path),
        "encode",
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

fn first_diff(ours: &[u8], raw: &[u8], name: &str) {
    assert_eq!(ours.len(), raw.len(), "{name} size ours={} raw={}", ours.len(), raw.len());
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!("{name} mismatch first_diff={} ours={:?} expect={:?}", fd, &ours[fd.saturating_sub(4)..(fd + 8).min(ours.len())], &raw[fd.saturating_sub(4)..(fd + 8).min(raw.len())]);
    }
}

#[test]
fn dpx_rgb24() {
    let (data, raw) = enc_dec("dpx", "dpx", "rgb24", "dpx", "64x48");
    let mut dec = DpxDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DPX)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let f = dec.receive_frame().unwrap();
    first_diff(f.plane(0), &raw, "dpx");
}

#[test]
fn pcx_pal8() {
    let (data, raw) = enc_dec("pcx", "pcx", "pal8", "pcx", "64x48");
    let mut dec = PcxDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PCX)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let f = dec.receive_frame().unwrap();
    // pal8 rawvideo frames include 1024B palette after pixels
    assert_eq!(&f.plane(0)[..64 * 48], &raw[..64 * 48], "pcx pixels");
    assert_eq!(&f.plane(1)[..1024], &raw[64 * 48..64 * 48 + 1024], "pcx palette");
}

#[test]
fn xface_mono() {
    let (data, raw) = enc_dec("xface", "xface", "monow", "xface", "48x48");
    let mut dec = XfaceDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_XFACE)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let f = dec.receive_frame().unwrap();
    first_diff(f.plane(0), &raw, "xface");
}

#[test]
fn xwd_rgb24() {
    let (data, raw) = enc_dec("xwd", "xwd", "rgb24", "xwd", "64x48");
    let mut dec = XwdDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_XWD)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let f = dec.receive_frame().unwrap();
    first_diff(f.plane(0), &raw, "xwd");
}

#[test]
fn vbn_raw() {
    let (data, raw) = enc_dec("vbn", "vbn", "rgba", "vbn", "64x48");
    let mut dec = VbnDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VBN)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let f = dec.receive_frame().unwrap();
    first_diff(f.plane(0), &raw, "vbn");
}

#[test]
fn wbmp_mono() {
    let (data, raw) = enc_dec("wbmp", "wbmp", "monob", "wbmp", "64x48");
    let mut dec = WbmpDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WBMP)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    let f = dec.receive_frame().unwrap();
    first_diff(f.plane(0), &raw, "wbmp");
}

#[test]
fn pnm_synthetic() {
    // P6 4x2 maxval 255 binary + P5 header parse via PPM codec id
    let mut pkt: Vec<u8> = b"P6\n4 2\n255\n".to_vec();
    pkt.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240]);
    let mut dec = PnmDecoder::new(AV_CODEC_ID_PPM);
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PPM)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 2); // RGB24
    assert_eq!(&f.plane(0)[..24], &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240]);

    // P5 16-bit BE maxval 65535
    let mut pkt2: Vec<u8> = b"P5\n2 1\n65535\n".to_vec();
    pkt2.extend_from_slice(&[0x12, 0x34, 0xAB, 0xCD]);
    let mut dec2 = PnmDecoder::new(AV_CODEC_ID_PGM);
    dec2.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PGM)).unwrap();
    dec2.send_packet(Some(&AVPacket::new(&pkt2))).unwrap();
    let f2 = dec2.receive_frame().unwrap();
    assert_eq!(&f2.plane(0)[..4], &[0x12, 0x34, 0xAB, 0xCD]);
}
