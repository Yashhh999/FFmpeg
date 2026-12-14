//! Oracle differential for AVI, driven by the system ffmpeg/ffprobe
//! (Gyan full build 9.1 observed on this machine).
//!
//! Demux side: the input is generated at test time with
//! `ffmpeg -f lavfi -i testsrc=size=32x24:rate=10:duration=0.2
//!         -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.2
//!         -c:v rawvideo -pix_fmt rgb24 -c:a pcm_s16le -shortest in.avi`
//! Actual ffprobe 9.1 output for that command (hardcoded below):
//! - format: avi, nb_streams=2, duration=0.200000, probe_score=100
//! - stream 0: rawvideo video 32x24, codec_tag 0x0000, pix_fmt bgr24,
//!   time_base 1/10, r_frame_rate=avg_frame_rate=10/1, start_pts=0,
//!   duration_ts=2, nb_frames=2
//! - stream 1: pcm_s16le audio, codec_tag 0x0001, sample_fmt s16,
//!   sample_rate=8000, channels=1, bits_per_sample=16, time_base
//!   1/8000, start_pts=0, bit_rate=128000, nb_frames=1600
//! - packets (-show_packets csv):
//!   video pts=0 dur=1 size=2304 pos=9990
//!   audio pts=0 dur=1024 size=2048 pos=12302
//!   video pts=1 dur=1 size=2304 pos=14358
//!   audio pts=1024 dur=576 size=1152 pos=16670
//! (Absolute `pos` values are not asserted: they depend on the muxer's
//! JUNK padding reservation, which varies between ffmpeg builds.)
//!
//! Mux side: frames/packets are written with our muxer, then system
//! ffprobe must parse codec/dimensions/rate and system ffmpeg must
//! decode the first frame back to the exact input bytes.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_avi::{AviDemuxer, AviMuxer, finish_buffer};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, pkt_flag};
use std::path::PathBuf;
use std::process::Command;

/// Resolve the *system* tool: `cargo test` puts the workspace target
/// directory on the search path and this workspace builds its own
/// `ffmpeg`/`ffprobe` CLIs there, shadowing the system tools.
/// Returns None when only a target-dir binary (or none) is found.
fn system_tool(name: &str) -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os(name.to_uppercase()) {
        return Some(p);
    }
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(&exe_name);
        let in_target = candidate.components().any(|c| c.as_os_str() == "target");
        if !in_target && candidate.is_file() {
            return Some(candidate.into_os_string());
        }
    }
    None
}

fn have_tool(name: &str) -> bool {
    match system_tool(name) {
        Some(p) => Command::new(&p)
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false),
        None => false,
    }
}

fn ffmpeg() -> std::ffi::OsString {
    system_tool("ffmpeg").expect("system ffmpeg")
}
fn ffprobe() -> std::ffi::OsString {
    system_tool("ffprobe").expect("system ffprobe")
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed ({}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "rustmpeg_avi_oracle_{}_{}",
        tag,
        std::process::id()
    ));
    std::fs::create_dir_all(&d).expect("create temp dir");
    d
}

#[test]
fn demux_oracle_avi() {
    if !have_tool("ffmpeg") || !have_tool("ffprobe") {
        eprintln!("skipping oracle_avi: ffmpeg/ffprobe not on PATH");
        return;
    }
    let dir = temp_dir("demux");
    let input = dir.join("oracle_in.avi");
    run_ok(
        Command::new(ffmpeg())
            .args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=32x24:rate=10:duration=0.2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=8000:duration=0.2",
                "-c:v",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-c:a",
                "pcm_s16le",
                "-shortest",
            ])
            .arg(&input),
        "ffmpeg generate oracle avi",
    );

    let data = std::fs::read(&input).expect("read oracle avi");
    assert_eq!(AviDemuxer::probe_bytes(&data), 100, "avi_probe score");

    let mut demux = AviDemuxer::new();
    let mut ctx = AVFormatContext::new("oracle_in.avi");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();

    assert_eq!(ctx.streams.len(), 2, "nb_streams (ffprobe: 2)");
    assert_eq!(ctx.format_name, "avi");
    assert_eq!(
        ctx.duration, 200_000,
        "format duration 0.2s in AV_TIME_BASE"
    );

    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO, "rawvideo");
    assert_eq!(v.codecpar.codec_tag, 0x0000);
    assert_eq!((v.codecpar.width, v.codecpar.height), (32, 24));
    assert_eq!(v.codecpar.bits_per_coded_sample, 24);
    assert_eq!(
        v.codecpar.format,
        rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24,
        "ffprobe pix_fmt bgr24"
    );
    assert_eq!(v.time_base, AVRational::new(1, 10));
    assert_eq!(v.avg_frame_rate, AVRational::new(10, 1));
    assert_eq!(v.r_frame_rate, AVRational::new(10, 1));
    assert_eq!(v.start_time, 0);
    assert_eq!(v.duration, 2, "duration_ts (ffprobe: 2)");
    assert_eq!(v.nb_frames, 2, "nb_frames (ffprobe: 2)");

    let a = &ctx.streams[1];
    assert_eq!(a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE, "pcm_s16le");
    assert_eq!(a.codecpar.codec_tag, 0x0001);
    assert_eq!(a.codecpar.sample_rate, 8000);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
    assert_eq!(a.codecpar.bits_per_coded_sample, 16);
    assert_eq!(a.codecpar.block_align, 2);
    assert_eq!(a.codecpar.bit_rate, 128_000);
    assert_eq!(a.time_base, AVRational::new(1, 8000));
    assert_eq!(a.start_time, 0);
    assert_eq!(a.nb_frames, 1600, "nb_frames (ffprobe: 1600)");
    assert_eq!(a.duration, 1600, "1600 samples = 0.2s @ 8000 Hz");

    // (stream_index, pts, dts, duration, size) — ffprobe -show_packets.
    let expected: Vec<(i32, i64, i64, i64, usize)> = vec![
        (0, 0, 0, 1, 2304),
        (1, 0, 0, 1024, 2048),
        (0, 1, 1, 1, 2304),
        (1, 1024, 1024, 576, 1152),
    ];
    let mut got = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => got.push((p.stream_index, p.pts, p.dts, p.duration, p.data().len())),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(got, expected);

    let _ = std::fs::remove_dir_all(&dir);
}

fn mk_frame(seed: u8) -> Vec<u8> {
    let mut v = Vec::with_capacity(32 * 24 * 3);
    for y in 0..24u32 {
        for x in 0..32u32 {
            v.push((x * 7 + u32::from(seed)) as u8); // B
            v.push((y * 11 + u32::from(seed)) as u8); // G
            v.push(((x + y) as u8) ^ seed); // R
        }
    }
    v
}

fn mk_audio(start: i32, n: i32) -> Vec<u8> {
    let mut v = Vec::with_capacity((n * 2) as usize);
    for i in 0..n {
        let s = ((start + i) * 37 % 2000 - 1000) as i16;
        v.extend_from_slice(&s.to_le_bytes());
    }
    v
}

#[test]
fn mux_oracle_avi_verified_by_ffprobe_and_ffmpeg() {
    if !have_tool("ffmpeg") || !have_tool("ffprobe") {
        eprintln!("skipping oracle_avi mux: ffmpeg/ffprobe not on PATH");
        return;
    }
    let dir = temp_dir("mux");
    let frames = vec![mk_frame(0), mk_frame(5)];
    let audio0 = mk_audio(0, 1024);
    let audio1 = mk_audio(1024, 576);

    let mut ctx = AVFormatContext::new("oracle_out.avi");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        st.codecpar.codec_tag = 0;
        st.codecpar.width = 32;
        st.codecpar.height = 24;
        st.codecpar.bits_per_coded_sample = 24;
        st.codecpar.format = rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
        st.time_base = AVRational::new(1, 10);
        st.avg_frame_rate = AVRational::new(10, 1);
        st.r_frame_rate = AVRational::new(10, 1);
    }
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 1;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        };
        st.codecpar.block_align = 2;
        st.codecpar.bits_per_coded_sample = 16;
        st.codecpar.bit_rate = 128_000;
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
        st.time_base = AVRational::new(1, 8000);
    }

    let mut mux = AviMuxer::new();
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let tbs: Vec<AVRational> = ctx.streams.iter().map(|s| s.time_base).collect();
    let mk = |si: i32, data: &[u8], pts: i64, dur: i64| {
        let mut p = AVPacket::new(data);
        p.stream_index = si;
        p.pts = pts;
        p.dts = pts;
        p.duration = dur;
        p.flags = pkt_flag::KEY;
        p.time_base = tbs[si as usize];
        p
    };
    mux.write_packet(&mut ctx, &mut io, &mk(0, &frames[0], 0, 1))
        .unwrap();
    mux.write_packet(&mut ctx, &mut io, &mk(1, &audio0, 0, 1024))
        .unwrap();
    mux.write_packet(&mut ctx, &mut io, &mk(0, &frames[1], 1, 1))
        .unwrap();
    mux.write_packet(&mut ctx, &mut io, &mk(1, &audio1, 1024, 576))
        .unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    let mut bytes = io.into_bytes();
    finish_buffer(&mut bytes, &ctx, &mux);

    let out_path = dir.join("oracle_out.avi");
    std::fs::write(&out_path, &bytes).expect("write muxed avi");

    // System ffprobe must parse codec/dimensions/rate.
    let probe = Command::new(ffprobe())
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,codec_type,width,height,sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&out_path)
        .output()
        .expect("run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let text = String::from_utf8_lossy(&probe.stdout).into_owned();
    for needle in [
        "codec_name=rawvideo",
        "codec_type=video",
        "width=32",
        "height=24",
        "codec_name=pcm_s16le",
        "codec_type=audio",
        "sample_rate=8000",
        "channels=1",
    ] {
        assert!(
            text.contains(needle),
            "ffprobe output missing {needle}:\n{text}"
        );
    }

    // System ffmpeg must decode the first frame to the input bytes.
    let raw_path = dir.join("first.raw");
    run_ok(
        Command::new(ffmpeg())
            .args(["-v", "error", "-y", "-i"])
            .arg(&out_path)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24"])
            .arg(&raw_path),
        "ffmpeg decode first frame",
    );
    let raw = std::fs::read(&raw_path).expect("read decoded frame");
    assert_eq!(raw.len(), 32 * 24 * 3);
    assert_eq!(raw, frames[0], "first decoded frame bytes differ");

    let _ = std::fs::remove_dir_all(&dir);
}
