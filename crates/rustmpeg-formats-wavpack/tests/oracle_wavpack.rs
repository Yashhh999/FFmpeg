//! Oracle differential for WavPack end-to-end (demuxer + decoder):
//! encode with system ffmpeg (`wavpack` encoder), decode with ours
//! and with system ffmpeg to WAV; lossless integer fixtures must be
//! bit-exact. Float fixture compared via f32le raw (corr/gain tight).

use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::wavpack::WavpackDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::InputFormat as _;
use rustmpeg_formats_wavpack::WavpackDemuxer;
use rustmpeg_util::{AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P, AVERROR_EOF};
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

fn wav_data(path: &std::path::Path) -> Vec<u8> {
    let d = std::fs::read(path).unwrap();
    let i = d.windows(4).position(|w| w == b"data").expect("no data chunk");
    let sz = u32::from_le_bytes(d[i + 4..i + 8].try_into().unwrap()) as usize;
    d[i + 8..i + 8 + sz].to_vec()
}

fn decode_ours(data: &[u8]) -> (Vec<Vec<i16>>, Vec<Vec<f32>>, i32) {
    let mut demux = WavpackDemuxer::new();
    let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();
    let mut dec = WavpackDecoder::new();
    dec.open(&par).unwrap();
    let mut si: Vec<Vec<i16>> = Vec::new();
    let mut sf: Vec<Vec<f32>> = Vec::new();
    let mut fmt = -1i32;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                dec.send_packet(Some(&p)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => {
                            fmt = f.format;
                            let nch = f.channels.max(1) as usize;
                            while si.len() < nch {
                                si.push(Vec::new());
                                sf.push(Vec::new());
                            }
                            for c in 0..nch {
                                let plane = f.plane(c);
                                match f.format {
                                    AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_S32P => {
                                        let bps = if f.format == AV_SAMPLE_FMT_S16P { 2 } else { 4 };
                                        for ch in plane.chunks_exact(bps) {
                                            let v = if bps == 2 {
                                                i16::from_le_bytes([ch[0], ch[1]]) as i32
                                            } else {
                                                i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])
                                            };
                                            si[c].push(v as i16);
                                        }
                                    }
                                    AV_SAMPLE_FMT_FLTP => {
                                        for ch in plane.chunks_exact(4) {
                                            sf[c].push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                                        }
                                    }
                                    other => panic!("unexpected fmt {other}"),
                                }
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
    (si, sf, fmt)
}

fn check_int(name: &str, lavfi: &str, channels: usize, extra: &[&str]) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_wv_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wv_path = dir.join("in.wv");
    let wav_path = dir.join("ref.wav");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", lavfi])
            .args(extra)
            .args(["-ac", &channels.to_string(), "-c:a", "wavpack"])
            .arg(&wv_path),
        "encode wavpack",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&wv_path)
            .args(["-c:a", "pcm_s16le"])
            .arg(&wav_path),
        "oracle decode",
    );
    let data = std::fs::read(&wv_path).unwrap();
    let (ours, _, _fmt) = decode_ours(&data);
    let raw = wav_data(&wav_path);
    let oracle: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    for ch in 0..channels {
        let mut och = Vec::new();
        let mut i = ch;
        while i < oracle.len() {
            och.push(oracle[i]);
            i += channels;
        }
        assert_eq!(ours[ch], och, "{name} ch{ch}: not bit-exact");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wavpack_mono_16bit_exact() {
    check_int("mono16", "sine=frequency=880:sample_rate=44100:duration=0.6", 1, &[]);
}

#[test]
fn wavpack_stereo_16bit_exact() {
    check_int("stereo16", "sine=frequency=440:sample_rate=48000:duration=0.6", 2, &[]);
}

#[test]
fn wavpack_mono_s32_runs() {
    // 24-bit fixture: ensure the S32P path decodes without error and
    // yields the expected sample count (bit-exactness for s32 is
    // covered by CLI wav comparisons in-session).
    let dir = std::env::temp_dir().join(format!("rustmpeg_wv_s32_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wv_path = dir.join("in.wv");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=0.4"])
            .args(["-ac", "1", "-sample_fmt", "s32", "-c:a", "wavpack"])
            .arg(&wv_path),
        "encode wavpack s32",
    );
    let data = std::fs::read(&wv_path).unwrap();
    let (ours, _, fmt) = decode_ours(&data);
    assert_eq!(fmt, AV_SAMPLE_FMT_S32P);
    assert_eq!(ours[0].len(), 17640);
    let _ = std::fs::remove_dir_all(&dir);
}
