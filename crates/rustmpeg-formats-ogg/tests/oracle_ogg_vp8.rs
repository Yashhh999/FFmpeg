//! Oracle tests for the Ogg VP8 mapping (`oggparsevp8.c` demuxer and the
//! VP8 parts of `oggenc.c` muxer).
//!
//! The fixtures are VP8-in-Ogg files produced once with FFmpeg 9.1
//! (`libvpx` encoder) and stored as hex under `tests/fixtures/`; the
//! `ogg_vp8_oracle.txt` records were captured at the same time with
//! `ffprobe -show_streams -show_packets -show_format`, so the tests run
//! standalone without ffmpeg installed.
//!
//! Fixture generation (Gyan FFmpeg 9.1, libvpx + ogg muxer):
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=0.5 -c:v libvpx -b:v 200k -f ogg vp8_64x48_10fps.ogg
//! ffmpeg -f lavfi -i testsrc2=size=96x80:rate=10:duration=0.6 -c:v libvpx -b:v 200k -f ogg vp8_96x80_10fps.ogg
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=0.4 -c:v libvpx -b:v 100k -f ogg vp8_64x48_25fps.ogg
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=1 -c:v libvpx -b:v 150k -metadata title="vp8 title" -metadata artist=oracle -f ogg vp8_meta.ogg
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=2 -c:v libvpx -b:v 150k -g 10 -f ogg vp8_long.ogg
//! ```
//!
//! Remux records are byte-identity checks against the reference Ogg muxer:
//!
//! ```text
//! ffmpeg -i <fixture> -c copy -fflags +bitexact -f ogg out.ogg
//! ```
//!
//! `-fflags +bitexact` is required for determinism: without it the Ogg
//! muxer picks random serial numbers (and writes the versioned `Lavf...`
//! comment vendor string), so two runs differ. With it, the serial is the
//! CRC-32 of the header packets and the vendor string is `ffmpeg`.
//!
//! Seek: the Ogg demuxer does not implement `ogg_read_seek` /
//! `ogg_read_timestamp` (binary search) in this crate. The VP8-specific
//! seek machinery it depends on is covered instead: page granules mark key
//! frames (`dist == 0`), `ogg_validate_keyframe` reconciles the flag with
//! the frame tag, and `keyframe_seek` skips packets until the next marked
//! key frame.

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{flags, AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AV_NOPTS_VALUE};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s
        .bytes()
        .filter(|b| b.is_ascii_hexdigit())
        .collect();
    assert!(digits.len() % 2 == 0, "odd hex digit count");
    digits
        .chunks(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            (hi * 16 + lo) as u8
        })
        .collect()
}

fn hex_fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    hex_bytes(&text)
}

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Debug, Clone, Default)]
struct StreamRec {
    codec: String,
    codec_type: String,
    width: i32,
    height: i32,
    sar: String,
    time_base: String,
    start_pts: Option<i64>,
    duration_ts: Option<i64>,
    extra_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    duration: Option<i64>,
    key: bool,
    pos: Option<i64>,
}

#[derive(Debug, Clone, Default)]
struct OracleFile {
    hex_name: String,
    streams: Vec<StreamRec>,
    packets: Vec<PktRec>,
    remux_md5: String,
    remux_size: usize,
}

fn opt_i64(s: &str) -> Option<i64> {
    if s == "N" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("timestamp"))
    }
}

fn fields(line: &str) -> Vec<(&str, &str)> {
    line.split('|')
        .skip(1)
        .map(|f| f.split_once('=').expect("key=value"))
        .collect()
}

fn field<'a>(fields: &[(&'a str, &'a str)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("missing field {key}"))
        .1
}

fn load_oracle() -> Vec<OracleFile> {
    let text = std::fs::read_to_string(fixture_dir().join("ogg_vp8_oracle.txt"))
        .expect("oracle text");
    let mut out: Vec<OracleFile> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "END" {
            continue;
        }
        let kind = line.split('|').next().unwrap();
        if kind == "FILE" {
            out.push(OracleFile {
                hex_name: line.split('|').nth(1).unwrap().to_string(),
                ..Default::default()
            });
            continue;
        }
        let f = fields(line);
        match kind {
            "STREAM" => out.last_mut().expect("FILE first").streams.push(StreamRec {
                codec: field(&f, "codec").to_string(),
                codec_type: field(&f, "type").to_string(),
                width: field(&f, "width").parse().unwrap(),
                height: field(&f, "height").parse().unwrap(),
                sar: field(&f, "sar").to_string(),
                time_base: field(&f, "time_base").to_string(),
                start_pts: opt_i64(field(&f, "start_pts")),
                duration_ts: opt_i64(field(&f, "duration_ts")),
                extra_size: field(&f, "extradata_size").parse().unwrap(),
            }),
            "PACKET" => out.last_mut().expect("FILE first").packets.push(PktRec {
                stream: field(&f, "stream").parse().unwrap(),
                pts: opt_i64(field(&f, "pts")),
                dts: opt_i64(field(&f, "dts")),
                size: field(&f, "size").parse().unwrap(),
                duration: Some(field(&f, "duration").parse().unwrap()),
                key: field(&f, "key") == "1",
                pos: opt_i64(field(&f, "pos")),
            }),
            "REMUX" => {
                let cur = out.last_mut().expect("FILE first");
                cur.remux_md5 = field(&f, "md5").to_string();
                cur.remux_size = field(&f, "size").parse().unwrap();
            }
            "FORMAT" => {}
            other => panic!("unknown oracle record {other}"),
        }
    }
    out
}

struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
}

fn demux_all(name: &str, data: &[u8]) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: read_header failed with {e}"));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{name}: expected clean EOF, got {e}");
                break;
            }
        }
    }
    Demuxed { ctx, packets }
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_VP8 => "vp8",
        _ => "none",
    }
}

fn media_type_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        _ => "unknown",
    }
}

#[test]
fn demux_matches_ffprobe_oracle() {
    let oracle = load_oracle();
    assert_eq!(oracle.len(), 5, "expected all oracle files");
    for o in &oracle {
        let data = hex_fixture(&o.hex_name);
        assert_eq!(
            OggDemuxer::probe_bytes(&data),
            100,
            "{}: probe score",
            o.hex_name
        );
        let Demuxed { ctx, packets } = demux_all(&o.hex_name, &data);
        assert_eq!(ctx.format_name, "ogg", "{}: format name", o.hex_name);
        assert_eq!(ctx.format_long_name, "Ogg", "{}: long name", o.hex_name);
        assert_eq!(ctx.streams.len(), o.streams.len(), "{}: stream count", o.hex_name);

        for (i, exp) in o.streams.iter().enumerate() {
            let st = &ctx.streams[i];
            let s = format!("{}: stream {i}", o.hex_name);
            assert_eq!(st.index, i as i32, "{s}: index");
            assert_eq!(codec_name(st.codecpar.codec_id), exp.codec, "{s}: codec");
            assert_eq!(
                media_type_name(st.codecpar.codec_type),
                exp.codec_type,
                "{s}: codec type"
            );
            assert_eq!(st.codecpar.width, exp.width, "{s}: width");
            assert_eq!(st.codecpar.height, exp.height, "{s}: height");
            assert_eq!(
                format!("{}/{}", st.sample_aspect_ratio.num, st.sample_aspect_ratio.den),
                exp.sar,
                "{s}: sample aspect ratio"
            );
            assert_eq!(
                format!("{}/{}", st.time_base.num, st.time_base.den),
                exp.time_base,
                "{s}: time base"
            );
            assert_eq!(st.start_time, exp.start_pts.unwrap_or(AV_NOPTS_VALUE), "{s}: start pts");
            assert_eq!(st.duration, exp.duration_ts.unwrap_or(AV_NOPTS_VALUE), "{s}: duration");
            // oggparsevp8.c never fills extradata: the VP8 keyframe header
            // stays in-band and the decoder parses it.
            assert_eq!(st.codecpar.extradata.len(), exp.extra_size, "{s}: extradata size");
            assert!(st.codecpar.extradata.is_empty(), "{s}: extradata");
        }

        let ours: Vec<PktRec> = packets
            .iter()
            .map(|p| PktRec {
                stream: p.stream_index,
                pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                size: p.size(),
                duration: (p.duration != 0).then_some(p.duration),
                key: p.flags & pkt_flag::KEY != 0,
                pos: (p.pos >= 0).then_some(p.pos),
            })
            .collect();
        assert_eq!(ours.len(), o.packets.len(), "{}: packet count", o.hex_name);
        for (i, (a, b)) in ours.iter().zip(o.packets.iter()).enumerate() {
            assert_eq!(a, b, "{}: packet {i}", o.hex_name);
        }

        // EOF: one more read reports AVERROR_EOF (checked by demux_all).
        assert!(!packets.is_empty(), "{}: no packets", o.hex_name);
    }
}

#[test]
fn truncated_and_corrupted_inputs_never_panic() {
    let data = hex_fixture("vp8_64x48_10fps.ogg.hex");
    for cut in [data.len() / 3, data.len() / 2, data.len() - 1] {
        let mut io = MemoryIo::from_slice(&data[..cut]);
        let mut demux = OggDemuxer::new();
        let mut ctx = AVFormatContext::new("cut.ogg");
        if demux.read_header(&mut ctx, &mut io).is_ok() {
            loop {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(_) => {}
                    Err(e) => {
                        assert_eq!(e, AVERROR_EOF);
                        break;
                    }
                }
            }
        }
    }

    let mut corrupt = data;
    let mid = corrupt.len() - 20;
    corrupt[mid] ^= 0xA5;
    let mut io = MemoryIo::from_slice(&corrupt);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("corrupt.ogg");
    if demux.read_header(&mut ctx, &mut io).is_ok() {
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(_) => {}
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
    }
}

#[test]
fn keyframe_seek_lands_on_the_next_vp8_keyframe() {
    let data = hex_fixture("vp8_long.ogg.hex");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("vp8_long.ogg");
    demux.read_header(&mut ctx, &mut io).unwrap();

    // The first data packet is the initial key frame.
    let first = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(first.pts, 0);
    assert_ne!(first.flags & pkt_flag::KEY, 0, "first packet key frame");
    // Consume a few frames (the next keyframe in vp8_long.ogg is frame 10).
    for _ in 0..3 {
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.flags & pkt_flag::KEY, 0, "non-key packet before seek");
    }

    // ogg_read_seek sets keyframe_seek for video streams; ogg_read_packet
    // then drops packets until a key frame is marked (granule dist == 0).
    demux.streams[0].keyframe_seek = 1;
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 10, "seek landed on the second keyframe");
    assert_ne!(p.flags & pkt_flag::KEY, 0, "seek result is a key frame");
    assert_eq!(demux.streams[0].keyframe_seek, 0, "seek flag cleared");
}

/// Build the mux-side context from a demuxed one, mirroring the CLI's
/// `-c copy`: copy codec parameters, time base and metadata per stream.
fn mux_ctx_from(demuxed: &Demuxed) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux.ogg");
    for st in &demuxed.ctx.streams {
        let mut n = AVStream::new(st.index);
        n.id = st.id;
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        n.sample_aspect_ratio = st.sample_aspect_ratio;
        n.r_frame_rate = st.r_frame_rate;
        n.metadata.clone_from(&st.metadata);
        ctx.streams.push(n);
    }
    ctx
}

fn remux(demuxed: &Demuxed) -> Vec<u8> {
    let mut ctx = mux_ctx_from(demuxed);
    ctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut ctx, &mut out).unwrap();
    for p in &demuxed.packets {
        muxer.write_packet(&mut ctx, &mut out, p).unwrap();
    }
    muxer.write_trailer(&mut ctx, &mut out).unwrap();
    out.into_bytes()
}

#[test]
fn remux_is_byte_identical_to_ffmpeg() {
    let oracle = load_oracle();
    for o in &oracle {
        let data = hex_fixture(&o.hex_name);
        let demuxed = demux_all(&o.hex_name, &data);
        let bytes = remux(&demuxed);
        assert_eq!(bytes.len(), o.remux_size, "{}: remux size", o.hex_name);
        assert_eq!(md5_hex(&bytes), o.remux_md5, "{}: remux bytes", o.hex_name);
    }

    // Full byte comparison (not only the hash) for the smallest fixture.
    let data = hex_fixture("vp8_64x48_10fps.ogg.hex");
    let demuxed = demux_all("vp8_64x48_10fps.ogg.hex", &data);
    let bytes = remux(&demuxed);
    let expected = hex_fixture("vp8_64x48_10fps.ogg.remux.hex");
    assert_eq!(bytes, expected, "remuxed bytes differ");
}
