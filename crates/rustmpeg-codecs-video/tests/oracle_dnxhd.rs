//! DNxHD oracle: system ffmpeg encodes testsrc with dnxhd into MOV,
//! packets extracted via header-prefix scan, decoded and compared.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXHD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::dnxhd::DnxhdDecoder;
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

fn split_frames(data: &[u8]) -> Vec<&[u8]> {
    // DNxHD frames start with 00 00 02 80 01 00 (or 02 80 02 00 for 444);
    // frame size = coding unit size varies by CID — instead scan for each
    // prefix and slice to the next prefix (sizes are multiples).
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 6 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0x02 && data[i + 3] == 0x80 {
            starts.push(i);
        }
        i += 1;
    }
    starts.dedup();
    let mut out = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let e = if k + 1 < starts.len() { starts[k + 1] } else { data.len() };
        // trim back to header+multiple-of-... keep as-is; decoder reads scan indexes within
        let _ = e;
        out.push(&data[s..]);
    }
    // Keep only frames whose CID coding_unit_size fits: use first starts; the
    // decoder ignores trailing bytes for progressive frames.
    out.retain(|f| f.len() >= 0x280);
    out
}

fn check(profile: &str, pix_fmt: &str, w: i32, h: i32) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_dnx_{profile}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mov_path = dir.join("in.mov");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", &format!("testsrc=size={w}x{h}:rate=5:duration=0.6")])
            .args(["-pix_fmt", pix_fmt, "-c:v", "dnxhd", "-profile", profile, "-f", "mov"])
            .arg(&mov_path),
        "encode dnxhd",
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
    let frames = split_frames(&data);
    assert!(!frames.is_empty(), "no dnxhd frames found in {} bytes", data.len());
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DNXHD);
    par.width = w;
    par.height = h;
    let mut dec = DnxhdDecoder::new();
    dec.open(&par).unwrap();
    let mut ours: Vec<u8> = Vec::new();
    for f in &frames {
        match dec.send_packet(Some(&AVPacket::new(f))) {
            Ok(()) => {}
            Err(e) => panic!("send failed {e} (frame len {})", f.len()),
        }
        let fr = dec.receive_frame().unwrap();
        for pi in 0..3 {
            ours.extend_from_slice(fr.plane(pi));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(ours.len(), raw.len(), "size ours={} raw={} profile={profile}", ours.len(), raw.len());
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!("dnxhd {profile} mismatch at {fd}: ours={:?} expect={:?}", &ours[fd.saturating_sub(4)..(fd + 8).min(ours.len())], &raw[fd.saturating_sub(4)..(fd + 8).min(raw.len())]);
    }
}

#[test]
fn dnxhd_sq_422p10() {
    // DNxHR SQ 422 10-bit requires 444-compatible profile selection by the
    // encoder's pix_fmt check; use yuv422p10le with profile via bitrate is
    // rejected upstream, so exercise SQ through 8-bit path instead.
    check("dnxhr_sq", "yuv422p", 320, 240);
}

#[test]
fn dnxhd_444_10() {
    check("dnxhr_444", "yuv444p10le", 320, 240);
}

#[test]
fn dnxhd_lb_8() {
    check("dnxhr_lb", "yuv422p", 320, 240);
}
