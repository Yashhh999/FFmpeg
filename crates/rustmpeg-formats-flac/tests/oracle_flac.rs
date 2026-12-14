//! Oracle differential for the FLAC demuxer: generate a stereo FLAC
//! with system ffmpeg, demux with `FlacDemuxer`, and compare packet
//! (size, pts, duration) triples against `ffprobe -show_packets`.
//! Also decode the demuxed packets with our FlacDecoder and compare
//! sample-exact against the oracle's own decode to s16le. Multi-partition
//! Rice frames (stereo 44100, 4096-block) exercise the residual walker.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::flac::FlacDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_flac::FlacDemuxer;
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_util::AVERROR_EOF;
use std::process::Command;

fn system_tool(name: &str) -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os(name.to_uppercase()) {
        return Some(p);
    }
    let exe = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(&exe);
        let in_target = c.components().any(|x| x.as_os_str() == "target");
        if !in_target && c.is_file() {
            return Some(c.into_os_string());
        }
    }
    None
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn demux_oracle_flac_packets_and_samples() {
    let (Some(ffmpeg), Some(ffprobe)) = (system_tool("ffmpeg"), system_tool("ffprobe")) else {
        eprintln!("skipping: ffmpeg/ffprobe not on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_flac_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let flac_path = dir.join("in.flac");
    let raw_path = dir.join("ref.s16");
    run_ok(
        Command::new(&ffmpeg)
            .args([
                "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i",
                "sine=frequency=440:sample_rate=44100:duration=0.3",
                "-f", "lavfi", "-i",
                "sine=frequency=660:sample_rate=44100:duration=0.3",
                "-filter_complex", "[0:a][1:a]amerge=inputs=2[a]",
                "-map", "[a]",
                "-c:a", "flac", "-sample_fmt", "s16",
            ])
            .arg(&flac_path),
        "ffmpeg gen flac",
    );
    run_ok(
        Command::new(&ffmpeg)
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&flac_path)
            .args(["-f", "s16le", "-acodec", "pcm_s16le"])
            .arg(&raw_path),
        "ffmpeg decode ref",
    );
    let data = std::fs::read(&flac_path).unwrap();
    assert_eq!(FlacDemuxer::probe_bytes(&data), 100);

    // oracle packets: size,pts,duration per csv line "packet,<size>,<pts>,<dur>"
    let probe_out = Command::new(&ffprobe)
        .args([
            "-v", "error", "-show_entries", "packet=size,pts,duration",
            "-of", "default=noprint_wrappers=1",
        ])
        .arg(&flac_path)
        .output()
        .unwrap();
    assert!(probe_out.status.success(), "ffprobe packets failed");
    // default writer field order is not the -show_entries order; collect
    // per-key and emit (size, pts, duration) when the triple completes.
    let mut oracle_pkts: Vec<(i64, i64, i64)> = Vec::new();
    let (mut sz, mut pts, mut dur) = (-1i64, 0i64, 0i64);
    let mut have = 0u32;
    for line in String::from_utf8_lossy(&probe_out.stdout).lines() {
        if let Some(v) = line.strip_prefix("size=") {
            sz = v.parse().unwrap_or(-1);
            have |= 1;
        } else if let Some(v) = line.strip_prefix("pts=") {
            pts = v.parse().unwrap_or(-1);
            have |= 2;
        } else if let Some(v) = line.strip_prefix("duration=") {
            dur = v.parse().unwrap_or(-1);
            have |= 4;
        }
        if have == 7 {
            oracle_pkts.push((sz, pts, dur));
            have = 0;
        }
    }
    assert!(!oracle_pkts.is_empty(), "oracle packet list empty");

    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("in.flac");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    let par = ctx.streams[0].codecpar.clone();
    assert_eq!(par.codec_id, AV_CODEC_ID_FLAC);
    assert_eq!(par.sample_rate, 44100);
    assert_eq!(par.ch_layout.nb_channels, 2);
    assert_eq!(par.bits_per_raw_sample, 16);

    let mut ours: Vec<(i64, i64, i64)> = Vec::new();
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                ours.push((p.data().len() as i64, p.pts, p.duration));
                pkts.push(p);
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux packet error {e}"),
        }
    }
    assert_eq!(ours.len(), oracle_pkts.len(), "packet count ours={ours:?} oracle={oracle_pkts:?}");
    for (o, r) in ours.iter().zip(oracle_pkts.iter()) {
        assert_eq!(o.0, r.0, "packet size ours={o:?} oracle={r:?}");
        assert_eq!(o.1, r.1, "packet pts ours={o:?} oracle={r:?}");
        assert_eq!(o.2, r.2, "packet duration ours={o:?} oracle={r:?}");
    }

    // decode our packets -> samples must match oracle decode exactly
    let mut dec = FlacDecoder::new();
    dec.open(&par).unwrap();
    let mut samples: Vec<Vec<i16>> = vec![Vec::new(), Vec::new()];
    for p in &pkts {
        dec.send_packet(Some(p)).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    for c in 0..2 {
                        let plane = f.plane(c);
                        for ch in plane.chunks_exact(2) {
                            samples[c].push(i16::from_le_bytes([ch[0], ch[1]]));
                        }
                    }
                }
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("decode error {e}"),
            }
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                for c in 0..2 {
                    let plane = f.plane(c);
                    for ch in plane.chunks_exact(2) {
                        samples[c].push(i16::from_le_bytes([ch[0], ch[1]]));
                    }
                }
            }
            Err(_) => break,
        }
    }
    let raw = std::fs::read(&raw_path).unwrap();
    let interleaved: Vec<i16> = raw
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(samples[0].len() * 2, interleaved.len(), "sample count");
    for i in 0..samples[0].len() {
        assert_eq!(samples[0][i], interleaved[2 * i], "L sample {i}");
        assert_eq!(samples[1][i], interleaved[2 * i + 1], "R sample {i}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
