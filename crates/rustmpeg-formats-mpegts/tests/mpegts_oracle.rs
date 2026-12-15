//! Differential tests against the Gyan FFmpeg 9.1 oracle binary.
//!
//! Fixtures under `tests/fixtures/` were generated with:
//!   ffmpeg -f lavfi -i testsrc=size=320x240:rate=25:duration=1 \
//!          -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1 \
//!          -c:v mpeg2video -b:v 800k -c:a mp2 -b:a 128k -f mpegts oracle_mpeg2_mp2.ts
//!   ffmpeg -f lavfi -i testsrc=size=176x144:rate=25:duration=1 \
//!          -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1 \
//!          -c:v libx264 -preset ultrafast -b:v 300k -c:a ac3 -b:a 128k -f mpegts oracle_h264_ac3.ts
//!   ffmpeg -f lavfi -i testsrc=size=176x144:rate=25:duration=1 \
//!          -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1 \
//!          -c:v libx264 -preset ultrafast -b:v 300k -c:a aac -b:a 96k -f mpegts oracle_h264_aac.ts

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_mpegts::{MpegTsDemuxer, MpegTsMuxer};
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF};

fn is_oracle_binary(candidate: &Path) -> bool {
    if !candidate.exists() {
        return false;
    }
    match Command::new(candidate).arg("-version").output() {
        Ok(o) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            o.status.success()
                && text.contains("version")
                && text.contains("FFmpeg developers")
                && !text.contains("rustmpeg")
        }
        Err(_) => false,
    }
}

fn oracle_bin(name: &str) -> PathBuf {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FFMPEG_ORACLE") {
        let p = PathBuf::from(&v);
        if p.is_dir() {
            candidates.push(p.join(&exe));
        }
        if let Some(parent) = p.parent() {
            candidates.push(parent.join(&exe));
        }
        candidates.push(p);
    }
    if let Ok(paths) = std::env::var("PATH") {
        for dir in paths.split(';') {
            if !dir.is_empty() {
                candidates.push(Path::new(dir).join(&exe));
            }
        }
    }
    candidates.push(
        PathBuf::from(r"C:\Users\gupta\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin")
            .join(&exe),
    );
    for c in &candidates {
        if is_oracle_binary(c) {
            return c.clone();
        }
    }
    // Last resort: return the WinGet fallback so callers report a useful error.
    candidates.pop().unwrap()
}

fn ffprobe_path() -> PathBuf {
    oracle_bin("ffprobe")
}

fn ffmpeg_path() -> PathBuf {
    oracle_bin("ffmpeg")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    pos: Option<i64>,
    key: bool,
}

fn parse_opt_i64(s: &str) -> Option<i64> {
    if s == "N/A" || s.is_empty() {
        None
    } else {
        s.parse().ok()
    }
}

/// Parse `ffprobe -show_entries packet=stream_index,pts,dts,size,pos,flags -of csv=p=0`.
fn oracle_packets(path: &Path) -> Vec<PktRec> {
    let out = Command::new(ffprobe_path())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "packet=stream_index,pts,dts,size,pos,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let mut res = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        assert!(f.len() >= 6, "unexpected ffprobe csv line: {line}");
        res.push(PktRec {
            stream: f[0].parse().unwrap(),
            pts: parse_opt_i64(f[1]),
            dts: parse_opt_i64(f[2]),
            size: f[3].parse().unwrap(),
            pos: parse_opt_i64(f[4]),
            key: f[5].starts_with('K'),
        });
    }
    res
}

/// Parse `ffprobe -show_entries stream=index,codec_name,codec_type,id,time_base -of csv=p=0`.
fn oracle_streams(path: &Path) -> Vec<(String, String, String, String)> {
    let out = Command::new(ffprobe_path())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "stream=index,codec_name,codec_type,id,time_base",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.trim().split(',').collect();
            assert!(f.len() >= 5, "unexpected stream csv line: {l}");
            (
                f[1].to_string(),             // codec_name
                f[2].to_string(),             // codec_type
                f[3].to_string(),             // id
                format!("{}/{}", f[4].split('/').next().unwrap_or(""), f[4].split('/').nth(1).unwrap_or("")),
            )
        })
        .collect()
}

fn our_packets(demux: &mut MpegTsDemuxer, ctx: &mut AVFormatContext, data: &[u8]) -> Vec<AVPacket> {
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }
    pkts
}

fn rec_of(p: &AVPacket) -> PktRec {
    PktRec {
        stream: p.stream_index,
        pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
        dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
        size: p.size(),
        pos: (p.pos >= 0).then_some(p.pos),
        key: p.flags & pkt_flag::KEY != 0,
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let p = Path::new("tests/fixtures").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn assert_matches_oracle(name: &str, expected_codecs: &[(&str, i32, i32, i32)]) {
    let data = fixture(name);
    let score = MpegTsDemuxer::probe_bytes(&data);
    assert!(score >= 50, "{name}: probe score {score} should be >= 50");
    let mut demux = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let pkts = our_packets(&mut demux, &mut ctx, &data);

    assert_eq!(ctx.format_name, "mpegts");
    assert_eq!(demux.raw_packet_size, 188);
    assert_eq!(demux.ts_id(), 1);
    assert_eq!(ctx.streams.len(), expected_codecs.len(), "{name}: stream count");
    for (i, (codec_name, codec_type, codec_id, pid)) in expected_codecs.iter().enumerate() {
        let st = &ctx.streams[i];
        assert_eq!(st.codecpar.codec_id, *codec_id, "{name}: stream {i} codec_id ({codec_name})");
        assert_eq!(st.codecpar.codec_type, *codec_type, "{name}: stream {i} codec_type");
        assert_eq!(st.id, *pid, "{name}: stream {i} PID ({codec_name})");
        assert_eq!(st.time_base, AVRational::new(1, 90000), "{name}: stream {i} time_base");
    }
    // stream parameters vs oracle ffprobe (codec/type/id/time_base)
    let osp = oracle_streams(&Path::new("tests/fixtures").join(name));
    assert_eq!(osp.len(), expected_codecs.len(), "{name}: oracle stream count");
    for (i, (codec_name, _ct, _cid, pid)) in expected_codecs.iter().enumerate() {
        assert_eq!(osp[i].0, *codec_name, "{name}: oracle codec_name stream {i}");
        assert_eq!(osp[i].2, format!("0x{pid:x}"), "{name}: oracle stream id stream {i}");
        assert_eq!(osp[i].3, "1/90000", "{name}: oracle time_base stream {i}");
    }

    let expected: Vec<PktRec> = pkts.iter().map(rec_of).collect();
    let oracle = oracle_packets(&Path::new("tests/fixtures").join(name));
    assert_eq!(
        expected.len(),
        oracle.len(),
        "{name}: packet count mismatch (ours {} vs oracle {})",
        expected.len(),
        oracle.len()
    );
    // Compare per stream: FFmpeg's default parsers add one-frame latency to
    // video while audio parsers emit immediately, so the cross-stream
    // interleaving of `ffprobe -show_packets` differs from raw TS PES order.
    // Within each stream the packet sequence must match exactly.
    let mut mismatches = Vec::new();
    for stream in 0..expected_codecs.len() as i32 {
        let ours: Vec<&PktRec> = expected.iter().filter(|p| p.stream == stream).collect();
        let theirs: Vec<&PktRec> = oracle.iter().filter(|p| p.stream == stream).collect();
        assert_eq!(
            ours.len(),
            theirs.len(),
            "{name}: stream {stream} packet count mismatch (ours {} vs oracle {})",
            ours.len(),
            theirs.len()
        );
        for (i, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
            if a != b {
                mismatches.push(format!("  stream {stream} pkt {i}: ours={a:?} oracle={b:?}"));
                if mismatches.len() >= 8 {
                    break;
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{name}: packet mismatches:\n{}", mismatches.join("\n"));
}

#[test]
fn demux_oracle_mpeg2_mp2_matches_ffprobe() {
    assert_matches_oracle(
        "oracle_mpeg2_mp2.ts",
        &[
            ("mpeg2video", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, 0x100),
            ("mp2", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3, 0x101),
        ],
    );
}

#[test]
fn demux_oracle_h264_ac3_matches_ffprobe() {
    assert_matches_oracle(
        "oracle_h264_ac3.ts",
        &[
            ("h264", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264, 0x100),
            ("ac3", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3, 0x101),
        ],
    );
}

#[test]
fn demux_oracle_h264_aac_matches_ffprobe() {
    assert_matches_oracle(
        "oracle_h264_aac.ts",
        &[
            ("h264", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264, 0x100),
            ("aac", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC, 0x101),
        ],
    );
}

fn remux_and_verify(name: &str) {
    let data = fixture(name);
    let mut demux = MpegTsDemuxer::new();
    let mut dctx = AVFormatContext::new(name);
    let pkts = our_packets(&mut demux, &mut dctx, &data);
    assert!(!pkts.is_empty());

    // Build an output context mirroring the demuxed stream parameters.
    let mut octx = AVFormatContext::new("out.ts");
    for st in &dctx.streams {
        let ost = octx.new_stream();
        ost.id = st.id;
        ost.codecpar = st.codecpar.clone();
        ost.codecpar.extradata.clear();
        ost.metadata = st.metadata.clone();
        if ost.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            ost.avg_frame_rate = AVRational::new(25, 1);
        }
        ost.time_base = AVRational::new(1, 90000);
    }
    let mut mux = MpegTsMuxer::new();
    // No timestamp shift so remuxed PTS/DTS can be compared 1:1.
    mux.set_max_delay(0);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut octx, &mut io).expect("mux write_header");
    for p in &pkts {
        mux.write_packet(&mut octx, &mut io, p).expect("mux write_packet");
    }
    mux.write_trailer(&mut octx, &mut io).expect("mux write_trailer");
    let out_bytes = io.into_bytes();
    assert_eq!(out_bytes.len() % 188, 0, "{name}: muxed length aligned");
    for (i, chunk) in out_bytes.chunks(188).enumerate() {
        assert_eq!(chunk[0], 0x47, "{name}: muxed packet {i} sync");
    }

    // Self-demux roundtrip: recovers the same packets.
    let mut demux2 = MpegTsDemuxer::new();
    let mut dctx2 = AVFormatContext::new("self.ts");
    let pkts2 = our_packets(&mut demux2, &mut dctx2, &out_bytes);
    assert_eq!(dctx2.streams.len(), dctx.streams.len());
    assert_eq!(pkts2.len(), pkts.len(), "{name}: self-demux packet count");
    // Cross-stream interleaving may differ (PES grouping changes), but each
    // stream's packet sequence must round-trip exactly.
    for stream in 0..dctx.streams.len() as i32 {
        let a: Vec<&AVPacket> = pkts.iter().filter(|p| p.stream_index == stream).collect();
        let b: Vec<&AVPacket> = pkts2.iter().filter(|p| p.stream_index == stream).collect();
        assert_eq!(a.len(), b.len(), "{name}: self-demux stream {stream} count");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.pts, y.pts, "{name}: stream {stream} pkt {i} pts");
            assert_eq!(x.dts, y.dts, "{name}: stream {stream} pkt {i} dts");
            assert_eq!(x.data(), y.data(), "{name}: stream {stream} pkt {i} payload");
            assert_eq!(
                x.flags & pkt_flag::KEY,
                y.flags & pkt_flag::KEY,
                "{name}: stream {stream} pkt {i} key"
            );
        }
    }

    let tmp = std::env::temp_dir().join(format!("rustmpeg_mpegts_{}_{}.ts", std::process::id(), name.replace('.', "_")));
    std::fs::write(&tmp, &out_bytes).expect("write temp ts");

    // Oracle ffprobe must see the same streams.
    let orig_streams = oracle_streams(&Path::new("tests/fixtures").join(name));
    let new_streams = oracle_streams(&tmp);
    assert_eq!(new_streams.len(), orig_streams.len(), "{name}: oracle sees all streams");
    for (a, b) in orig_streams.iter().zip(new_streams.iter()) {
        assert_eq!(a.0, b.0, "{name}: oracle codec_name after remux");
        assert_eq!(a.1, b.1, "{name}: oracle codec_type after remux");
        assert_eq!(a.2, b.2, "{name}: oracle stream id after remux");
        assert_eq!(a.3, b.3, "{name}: oracle time_base after remux");
    }

    // Oracle ffprobe packets must match the original fixture's packets per
    // stream (positions and cross-stream interleaving naturally change).
    let orig_pkts = oracle_packets(&Path::new("tests/fixtures").join(name));
    let new_pkts = oracle_packets(&tmp);
    assert_eq!(new_pkts.len(), orig_pkts.len(), "{name}: oracle packet count after remux");
    let mut mismatches = Vec::new();
    for stream in 0..dctx.streams.len() as i32 {
        let a: Vec<&PktRec> = orig_pkts.iter().filter(|p| p.stream == stream).collect();
        let b: Vec<&PktRec> = new_pkts.iter().filter(|p| p.stream == stream).collect();
        assert_eq!(a.len(), b.len(), "{name}: oracle remux stream {stream} count");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x.pts != y.pts || x.dts != y.dts || x.size != y.size || x.key != y.key {
                mismatches.push(format!("  stream {stream} pkt {i}: orig={x:?} remux={y:?}"));
                if mismatches.len() >= 8 {
                    break;
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{name}: remux packet mismatches:\n{}", mismatches.join("\n"));

    // Oracle ffmpeg must decode the remuxed stream without errors.
    let dec = Command::new(ffmpeg_path())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&tmp)
        .args(["-f", "null", "-"])
        .output()
        .expect("run oracle ffmpeg decode");
    let stderr = String::from_utf8_lossy(&dec.stderr);
    assert!(
        dec.status.success() && stderr.trim().is_empty(),
        "{name}: oracle ffmpeg decode failed (status {:?}): {stderr}",
        dec.status
    );
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn remux_oracle_mpeg2_mp2() {
    remux_and_verify("oracle_mpeg2_mp2.ts");
}

#[test]
fn remux_oracle_h264_ac3() {
    remux_and_verify("oracle_h264_ac3.ts");
}

#[test]
fn remux_oracle_h264_aac() {
    remux_and_verify("oracle_h264_aac.ts");
}

/// Default muxer settings (max_delay 700000 like ffmpeg CLI): oracle must
/// accept the shifted timestamps and decode.
#[test]
fn mux_default_delay_oracle_decodes() {
    let data = fixture("oracle_mpeg2_mp2.ts");
    let mut demux = MpegTsDemuxer::new();
    let mut dctx = AVFormatContext::new("in.ts");
    let pkts = our_packets(&mut demux, &mut dctx, &data);

    let mut octx = AVFormatContext::new("out.ts");
    for st in &dctx.streams {
        let ost = octx.new_stream();
        ost.id = st.id;
        ost.codecpar = st.codecpar.clone();
        ost.avg_frame_rate = AVRational::new(25, 1);
    }
    let mut mux = MpegTsMuxer::new();
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut octx, &mut io).unwrap();
    for p in &pkts {
        mux.write_packet(&mut octx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut octx, &mut io).unwrap();
    let out = io.into_bytes();
    let tmp = std::env::temp_dir().join(format!("rustmpeg_mpegts_default_{}.ts", std::process::id()));
    std::fs::write(&tmp, &out).unwrap();
    let dec = Command::new(ffmpeg_path())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&tmp)
        .args(["-f", "null", "-"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&dec.stderr);
    assert!(dec.status.success() && stderr.trim().is_empty(), "decode failed: {stderr}");
    let sp = oracle_streams(&tmp);
    assert_eq!(sp.len(), 2);
    assert_eq!(sp[0].0, "mpeg2video");
    assert_eq!(sp[1].0, "mp2");
    let _ = std::fs::remove_file(&tmp);
}
