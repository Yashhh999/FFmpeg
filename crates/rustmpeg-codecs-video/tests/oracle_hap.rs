//! Hap oracle: system ffmpeg encodes testsrc with hap into MOV,
//! samples extracted by header scan, decoded and compared.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HAP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::hap::HapDecoder;
use rustmpeg_util::AVPacket;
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

fn split_frames<'a>(data: &'a [u8], tag: &[u8; 4]) -> Vec<&'a [u8]> {
    // MOV samples are contiguous; find them via ffprobe positions is avoided:
    // Hap frames start with section header (24-bit size + type byte).
    // Instead: use the mov sample sizes from stsz by scanning for the fourcc
    // in the codec tag is unreliable; use ffprobe packet pos (absolute in
    // recent ffmpeg for mov? positions were stream-relative earlier for AVI;
    // for MOV they matched icpf search). Fallback: scan for section headers
    // whose size chains exactly to the next.
    let _ = tag;
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 4 <= data.len() {
        let size24 = (data[i] as usize) | ((data[i + 1] as usize) << 8) | ((data[i + 2] as usize) << 16);
        let stype = data[i + 3];
        if (0xA0..=0xC0).contains(&stype) && size24 == 0 && i + 8 <= data.len() {
            let size = (data[i + 4] as usize) | ((data[i + 5] as usize) << 8) | ((data[i + 6] as usize) << 16) | ((data[i + 7] as usize) << 24);
            if size > 0 && i + 8 + size <= data.len() {
                out.push(&data[i..i + 8 + size]);
                i += 8 + size;
                continue;
            }
        }
        if (0xA0..=0xC0).contains(&stype) && size24 > 0 && i + 4 + size24 <= data.len() {
            out.push(&data[i..i + 4 + size24]);
            i += 4 + size24;
            continue;
        }
        i += 1;
    }
    out
}

fn check(tag: &[u8; 4], pix_fmt: &str, format: Option<&str>) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_hap_{}_{}", std::str::from_utf8(tag).unwrap(), std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mov_path = dir.join("in.mov");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", pix_fmt, "-c:v", "hap", "-f", "mov"])
            .args(format.map(|f| vec!["-format", f]).unwrap_or_default())
            .arg(&mov_path),
        "encode hap",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&mov_path)
            .args(["-f", "rawvideo", "-pix_fmt", pix_fmt])
            .arg(&raw_path),
        "oracle decode",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let data = std::fs::read(&mov_path).unwrap();
    let frames = split_frames(&data, tag);
    assert!(!frames.is_empty(), "no hap frames found");
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_HAP);
    par.width = 64;
    par.height = 48;
    par.codec_tag = u32::from_le_bytes(*tag);
    let mut dec = HapDecoder::new();
    dec.open(&par).unwrap();
    let mut ours: Vec<u8> = Vec::new();
    for f in &frames {
        dec.send_packet(Some(&AVPacket::new(f))).unwrap();
        let fr = dec.receive_frame().unwrap();
        ours.extend_from_slice(fr.plane(0));
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(ours.len(), raw.len(), "size ours={} raw={} tag={:?}", ours.len(), raw.len(), std::str::from_utf8(tag).unwrap());
    if pix_fmt == "rgb0" {
        // RGB0 padding byte is unspecified in decoder output; oracle conversion sets 255.
        let mut o2 = ours.clone();
        let mut r2 = raw.clone();
        for v in o2.chunks_exact_mut(4) { v[3] = 0; }
        for v in r2.chunks_exact_mut(4) { v[3] = 0; }
        if o2 != r2 {
            let fd = o2.iter().zip(r2.iter()).position(|(a, b)| a != b).unwrap();
            panic!("hap {:?} mismatch at {fd}: ours={:?} expect={:?}", std::str::from_utf8(tag).unwrap(), &o2[fd.saturating_sub(4)..(fd + 8).min(o2.len())], &r2[fd.saturating_sub(4)..(fd + 8).min(r2.len())]);
        }
        return;
    }
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!("hap {:?} mismatch at {fd}: ours={:?} expect={:?}", std::str::from_utf8(tag).unwrap(), &ours[fd.saturating_sub(4)..(fd + 8).min(ours.len())], &raw[fd.saturating_sub(4)..(fd + 8).min(raw.len())]);
    }
}

#[test]
fn hap_hap1() {
    check(b"Hap1", "rgb0", None);
}

#[test]
fn hap_hapq() {
    check(b"HapY", "rgb0", Some("hap_q"));
}

#[test]
fn hap_hap5() {
    check(b"Hap5", "rgba", Some("hap_alpha"));
}
