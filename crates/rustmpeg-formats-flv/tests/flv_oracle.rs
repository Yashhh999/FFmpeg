//! Differential tests against the Gyan FFmpeg 9.1 oracle binary.
//!
//! Fixtures under `tests/fixtures/` were generated with:
//!   ffmpeg -f lavfi -i testsrc=size=64x48:rate=10:duration=0.5 \
//!          -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.5 \
//!          -c:v libx264 -pix_fmt yuv420p -c:a aac -b:a 32k -f flv oracle_h264_aac.flv
//!   ffmpeg -f lavfi -i testsrc=size=64x48:rate=10:duration=0.5 \
//!          -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.5 \
//!          -c:v flv -q:v 5 -c:a libmp3lame -b:a 32k -f flv oracle_flv1_mp3.flv
//!
//! (The H.264 fixture keeps x264's default B-frames so composition-time
//! handling is exercised: PTS != DTS.)

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_flv::mux::finish_buffer;
use rustmpeg_formats_flv::{FlvDemuxer, FlvMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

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

#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamRec {
    codec_name: String,
    codec_type: String,
    time_base: String,
    extradata_size: usize,
}

/// Parse `ffprobe -show_entries stream=index,codec_name,codec_type,time_base,extradata_size`.
fn oracle_streams(path: &Path) -> Vec<StreamRec> {
    let out = Command::new(ffprobe_path())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "stream=index,codec_name,codec_type,time_base,extradata_size",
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
            assert!(f.len() >= 4, "unexpected stream csv line: {l}");
            StreamRec {
                codec_name: f[1].to_string(),
                codec_type: f[2].to_string(),
                time_base: f[3].to_string(),
                extradata_size: f.get(4).and_then(|s| s.parse().ok()).unwrap_or(0),
            }
        })
        .collect()
}

fn our_packets(demux: &mut FlvDemuxer, ctx: &mut AVFormatContext, data: &[u8]) -> Vec<AVPacket> {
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

fn assert_matches_oracle(name: &str, expected_codecs: &[(&str, i32, i32)]) {
    let data = fixture(name);
    let score = FlvDemuxer::probe_bytes(&data);
    assert_eq!(score, 100, "{name}: probe score");
    let mut demux = FlvDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let pkts = our_packets(&mut demux, &mut ctx, &data);

    assert_eq!(ctx.format_name, "flv");
    assert_eq!(
        ctx.streams.len(),
        expected_codecs.len(),
        "{name}: stream count"
    );
    for (i, (codec_name, codec_type, codec_id)) in expected_codecs.iter().enumerate() {
        let st = &ctx.streams[i];
        assert_eq!(
            st.codecpar.codec_id, *codec_id,
            "{name}: stream {i} codec_id ({codec_name})"
        );
        assert_eq!(
            st.codecpar.codec_type, *codec_type,
            "{name}: stream {i} codec_type"
        );
        assert_eq!(
            st.time_base,
            AVRational::new(1, 1000),
            "{name}: stream {i} time_base"
        );
        assert_eq!(st.id, 0, "{name}: stream {i} track id");
    }
    // stream parameters vs oracle ffprobe (codec/type/time_base/extradata size)
    let osp = oracle_streams(&Path::new("tests/fixtures").join(name));
    assert_eq!(
        osp.len(),
        expected_codecs.len(),
        "{name}: oracle stream count"
    );
    for (i, (codec_name, _ct, _cid)) in expected_codecs.iter().enumerate() {
        assert_eq!(
            osp[i].codec_name, *codec_name,
            "{name}: oracle codec_name stream {i}"
        );
        assert_eq!(
            osp[i].time_base, "1/1000",
            "{name}: oracle time_base stream {i}"
        );
        assert_eq!(
            ctx.streams[i].codecpar.extradata.len(),
            osp[i].extradata_size,
            "{name}: stream {i} extradata size"
        );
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
    // Compare per stream: cross-stream interleaving is a parser artefact in
    // fftools for some codecs, but each stream's packet sequence must match.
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
                mismatches.push(format!(
                    "  stream {stream} pkt {i}: ours={a:?} oracle={b:?}"
                ));
                if mismatches.len() >= 8 {
                    break;
                }
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{name}: packet mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn demux_oracle_h264_aac_matches_ffprobe() {
    assert_matches_oracle(
        "oracle_h264_aac.flv",
        &[
            ("h264", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
            ("aac", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
        ],
    );
}

#[test]
fn demux_oracle_flv1_mp3_matches_ffprobe() {
    assert_matches_oracle(
        "oracle_flv1_mp3.flv",
        &[
            ("mp3", AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3),
            ("flv1", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FLV1),
        ],
    );
}

fn remux_and_verify(name: &str) {
    let data = fixture(name);
    let mut demux = FlvDemuxer::new();
    let mut dctx = AVFormatContext::new(name);
    let pkts = our_packets(&mut demux, &mut dctx, &data);
    assert!(!pkts.is_empty());

    let mut octx = AVFormatContext::new("out.flv");
    for st in &dctx.streams {
        let ost = octx.new_stream();
        ost.codecpar = st.codecpar.clone();
        ost.avg_frame_rate = st.avg_frame_rate;
        ost.time_base = AVRational::new(1, 1000);
    }
    let mut mux = FlvMuxer::new();
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut octx, &mut io)
        .expect("mux write_header");
    for p in &pkts {
        mux.write_packet(&mut octx, &mut io, p)
            .expect("mux write_packet");
    }
    mux.write_trailer(&mut octx, &mut io)
        .expect("mux write_trailer");
    let mut out_bytes = io.into_bytes();
    finish_buffer(&mut out_bytes, &mux);
    assert!(out_bytes.len() > 13, "{name}: muxed output non-empty");
    assert_eq!(&out_bytes[0..3], b"FLV", "{name}: muxed signature");

    // Self-demux roundtrip: same streams and packets.
    let mut demux2 = FlvDemuxer::new();
    let mut dctx2 = AVFormatContext::new("self.flv");
    let pkts2 = our_packets(&mut demux2, &mut dctx2, &out_bytes);
    assert_eq!(
        dctx2.streams.len(),
        dctx.streams.len(),
        "{name}: self stream count"
    );
    assert_eq!(pkts2.len(), pkts.len(), "{name}: self-demux packet count");
    for stream in 0..dctx.streams.len() as i32 {
        let a: Vec<&AVPacket> = pkts.iter().filter(|p| p.stream_index == stream).collect();
        let b: Vec<&AVPacket> = pkts2.iter().filter(|p| p.stream_index == stream).collect();
        assert_eq!(a.len(), b.len(), "{name}: self-demux stream {stream} count");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.pts, y.pts, "{name}: stream {stream} pkt {i} pts");
            assert_eq!(x.dts, y.dts, "{name}: stream {stream} pkt {i} dts");
            assert_eq!(
                x.data(),
                y.data(),
                "{name}: stream {stream} pkt {i} payload"
            );
            assert_eq!(
                x.flags & pkt_flag::KEY,
                y.flags & pkt_flag::KEY,
                "{name}: stream {stream} pkt {i} key"
            );
        }
    }

    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_flv_{}_{}.flv",
        std::process::id(),
        name.replace('.', "_")
    ));
    std::fs::write(&tmp, &out_bytes).expect("write temp flv");

    // Oracle ffprobe must see the same streams (codec/type/time_base) after
    // our muxer wrote the file.
    let orig_streams = oracle_streams(&Path::new("tests/fixtures").join(name));
    let new_streams = oracle_streams(&tmp);
    assert_eq!(
        new_streams.len(),
        orig_streams.len(),
        "{name}: oracle sees all streams"
    );
    for (a, b) in orig_streams.iter().zip(new_streams.iter()) {
        assert_eq!(
            a.codec_name, b.codec_name,
            "{name}: oracle codec_name after remux"
        );
        assert_eq!(
            a.codec_type, b.codec_type,
            "{name}: oracle codec_type after remux"
        );
        assert_eq!(
            a.time_base, b.time_base,
            "{name}: oracle time_base after remux"
        );
    }

    // Oracle ffprobe packets must match the original fixture's packets per
    // stream (positions and cross-stream interleaving naturally change).
    let orig_pkts = oracle_packets(&Path::new("tests/fixtures").join(name));
    let new_pkts = oracle_packets(&tmp);
    assert_eq!(
        new_pkts.len(),
        orig_pkts.len(),
        "{name}: oracle packet count after remux"
    );
    let mut mismatches = Vec::new();
    for stream in 0..dctx.streams.len() as i32 {
        let a: Vec<&PktRec> = orig_pkts.iter().filter(|p| p.stream == stream).collect();
        let b: Vec<&PktRec> = new_pkts.iter().filter(|p| p.stream == stream).collect();
        assert_eq!(
            a.len(),
            b.len(),
            "{name}: oracle remux stream {stream} count"
        );
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x.pts != y.pts || x.dts != y.dts || x.size != y.size || x.key != y.key {
                mismatches.push(format!("  stream {stream} pkt {i}: orig={x:?} remux={y:?}"));
                if mismatches.len() >= 8 {
                    break;
                }
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{name}: remux packet mismatches:\n{}",
        mismatches.join("\n")
    );

    // Oracle ffmpeg must decode our muxed file without errors.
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
fn metadata_fields_match_oracle() {
    let data = fixture("oracle_h264_aac.flv");
    let mut demux = FlvDemuxer::new();
    let mut ctx = AVFormatContext::new("meta.flv");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let _ = demux.read_packet(&mut ctx, &mut io).unwrap();
    let m = demux.metadata();
    assert_eq!(m.duration, Some(0.7));
    assert_eq!(m.width, Some(64.0));
    assert_eq!(m.height, Some(48.0));
    assert_eq!(m.framerate, Some(10.0));
    assert_eq!(m.videocodecid, Some(7.0));
    assert_eq!(m.audiocodecid, Some(10.0));
    assert_eq!(m.audiosamplerate, Some(44100.0));
    assert_eq!(m.audiosamplesize, Some(16.0));
    assert_eq!(m.stereo, Some(false));
    assert_eq!(ctx.duration, 700_000);
    assert_eq!(ctx.start_time, 0);

    let data = fixture("oracle_flv1_mp3.flv");
    let mut demux = FlvDemuxer::new();
    let mut ctx = AVFormatContext::new("meta2.flv");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let _ = demux.read_packet(&mut ctx, &mut io).unwrap();
    let m = demux.metadata();
    assert_eq!(m.duration, Some(0.525));
    assert_eq!(m.width, Some(64.0));
    assert_eq!(m.height, Some(48.0));
    assert_eq!(m.framerate, Some(10.0));
    assert_eq!(m.videocodecid, Some(2.0));
    assert_eq!(m.audiocodecid, Some(2.0));
    assert_eq!(m.audiosamplerate, Some(44100.0));
    assert_eq!(m.audiosamplesize, Some(16.0));
    assert_eq!(m.stereo, Some(false));
}

#[test]
fn remux_oracle_h264_aac() {
    remux_and_verify("oracle_h264_aac.flv");
}

#[test]
fn remux_oracle_flv1_mp3() {
    remux_and_verify("oracle_flv1_mp3.flv");
}
