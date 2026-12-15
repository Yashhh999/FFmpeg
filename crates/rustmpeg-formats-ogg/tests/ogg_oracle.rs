//! Oracle tests for the Ogg demuxer.
//!
//! `tests/fixtures/ogg_oracle.txt` was generated once with the Gyan FFmpeg
//! 9.1 ffprobe (`-show_streams -show_data -show_packets`) over the embedded
//! `*.ogg` fixtures, so the test runs standalone without ffmpeg installed:
//!
//!   ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.4 \
//!          -ac 1 -c:a libvorbis -f ogg vorbis.ogg
//!   ffmpeg -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.4 \
//!          -ac 1 -c:a libopus -f ogg opus.ogg
//!   ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.4 \
//!          -ac 1 -c:a flac -f ogg flac.ogg
//!
//! Records: `FILE|name`, `STREAM|index|codec|type|rate|channels|time_base|
//! start_pts|duration_ts|extradata_size`, `EXTRA|hex`, `PACKET|stream|pts|
//! dts|size|duration|key` (`N` = AV_NOPTS_VALUE), `END`.
//!
//! Two normalizations mirror libavformat's generic layer, which is outside
//! the demuxer: (1) `start_time` defaults to the first packet PTS when the
//! demuxer leaves it unset (avformat_find_stream_info does this for FLAC);
//! (2) audio packets are key frames (`compute_pkt_fields` marks intra-only
//! codecs).

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_ogg::OggDemuxer;
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex digit"))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamRec {
    index: i32,
    codec: String,
    codec_type: String,
    sample_rate: i32,
    channels: i32,
    time_base: String,
    start_pts: Option<i64>,
    duration_ts: Option<i64>,
    extra_size: usize,
    extra: Vec<u8>,
    width: i32,
    height: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    duration: Option<i64>,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct OracleFile {
    name: String,
    streams: Vec<StreamRec>,
    packets: Vec<PktRec>,
}

fn opt_i64(s: &str) -> Option<i64> {
    if s == "N" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("timestamp"))
    }
}

fn load_oracle() -> Vec<OracleFile> {
    let text = std::fs::read_to_string(fixture_dir().join("ogg_oracle.txt")).expect("oracle txt");
    let mut out: Vec<OracleFile> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        match f[0] {
            "FILE" => out.push(OracleFile {
                name: f[1].to_string(),
                ..Default::default()
            }),
            "STREAM" => {
                let cur = out.last_mut().expect("FILE before STREAM");
                cur.streams.push(StreamRec {
                    index: f[1].parse().expect("index"),
                    codec: f[2].to_string(),
                    codec_type: f[3].to_string(),
                    sample_rate: f[4].parse().unwrap_or(0),
                    channels: f[5].parse().unwrap_or(0),
                    time_base: f[6].to_string(),
                    start_pts: opt_i64(f[7]),
                    duration_ts: opt_i64(f[8]),
                    extra_size: f[9].parse().expect("extradata size"),
                    extra: Vec::new(),
                    width: f[10].parse().unwrap_or(0),
                    height: f[11].parse().unwrap_or(0),
                });
            }
            "EXTRA" => {
                let cur = out.last_mut().expect("FILE before EXTRA");
                let last = cur.streams.last_mut().expect("STREAM before EXTRA");
                last.extra = hex_bytes(f[1]);
            }
            "PACKET" => {
                let cur = out.last_mut().expect("FILE before PACKET");
                cur.packets.push(PktRec {
                    stream: f[1].parse().expect("stream"),
                    pts: opt_i64(f[2]),
                    dts: opt_i64(f[3]),
                    size: f[4].parse().expect("size"),
                    duration: opt_i64(f[5]),
                    key: f[6] == "K",
                });
            }
            "END" => {}
            other => panic!("unknown oracle record {other}"),
        }
    }
    out
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_FLAC => "flac",
        AV_CODEC_ID_THEORA => "theora",
        AV_CODEC_ID_SPEEX => "speex",
        _ => "none",
    }
}

fn media_type_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_VIDEO => "video",
        _ => "unknown",
    }
}

fn tb_string(tb: AVRational) -> String {
    format!("{}/{}", tb.num, tb.den)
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

#[test]
fn demux_matches_ffprobe_oracle() {
    let oracle = load_oracle();
    assert_eq!(oracle.len(), 11, "expected all oracle files");
    for o in &oracle {
        let data = fixture(&o.name);
        assert_eq!(
            OggDemuxer::probe_bytes(&data),
            100,
            "{}: probe score",
            o.name
        );
        let Demuxed { ctx, packets } = demux_all(&o.name, &data);
        assert_eq!(ctx.format_name, "ogg", "{}: format name", o.name);
        assert_eq!(ctx.format_long_name, "Ogg", "{}: long name", o.name);
        assert_eq!(ctx.streams.len(), o.streams.len(), "{}: stream count", o.name);

        for (i, exp) in o.streams.iter().enumerate() {
            let st = &ctx.streams[i];
            assert_eq!(st.index, exp.index, "{}: stream index", o.name);
            assert_eq!(
                codec_name(st.codecpar.codec_id),
                exp.codec,
                "{}: stream {i} codec",
                o.name
            );
            assert_eq!(
                media_type_name(st.codecpar.codec_type),
                exp.codec_type,
                "{}: stream {i} codec type",
                o.name
            );
            assert_eq!(
                st.codecpar.sample_rate, exp.sample_rate,
                "{}: stream {i} sample rate",
                o.name
            );
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{}: stream {i} channels",
                o.name
            );
            assert_eq!(tb_string(st.time_base), exp.time_base, "{}: stream {i} time base", o.name);
            assert_eq!(st.codecpar.width, exp.width, "{}: stream {i} width", o.name);
            assert_eq!(st.codecpar.height, exp.height, "{}: stream {i} height", o.name);
            assert_eq!(
                st.codecpar.extradata.len(),
                exp.extra_size,
                "{}: stream {i} extradata size",
                o.name
            );
            assert_eq!(
                st.codecpar.extradata, exp.extra,
                "{}: stream {i} extradata bytes",
                o.name
            );
            assert_eq!(st.duration, exp.duration_ts.unwrap_or(AV_NOPTS_VALUE), "{}: stream {i} duration", o.name);
            // start_time is filled in by avformat_find_stream_info when the
            // demuxer leaves it unset (FLAC): use the first packet PTS then.
            let start = if st.start_time == AV_NOPTS_VALUE {
                packets
                    .iter()
                    .find(|p| p.stream_index == i as i32)
                    .map_or(AV_NOPTS_VALUE, |p| p.pts)
            } else {
                st.start_time
            };
            assert_eq!(start, exp.start_pts.unwrap_or(AV_NOPTS_VALUE), "{}: stream {i} start pts", o.name);
        }

        let ours: Vec<PktRec> = packets
            .iter()
            .map(|p| {
                let audio = ctx.streams[p.stream_index as usize].codecpar.codec_type
                    == AVMEDIA_TYPE_AUDIO;
                PktRec {
                    stream: p.stream_index,
                    pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                    dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                    size: p.size(),
                    duration: (p.duration != 0).then_some(p.duration),
                    key: p.flags & pkt_flag::KEY != 0 || audio,
                }
            })
            .collect();

        assert_eq!(ours.len(), o.packets.len(), "{}: packet count", o.name);
        for (i, (a, b)) in ours.iter().zip(o.packets.iter()).enumerate() {
            assert_eq!(a, b, "{}: packet {i}", o.name);
        }
    }
}

#[test]
fn corrupted_payload_never_panics() {
    let mut data = fixture("vorbis.ogg");
    // Corrupt a payload byte in the last page: the CRC check must reject the
    // page; the demuxer either reports a clean error or returns the packets
    // gathered before it, never garbage or a panic.
    let mid = data.len() - 20;
    data[mid] ^= 0xA5;
    let mut io = MemoryIo::from_slice(&data);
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
fn truncated_stream_eof() {
    let data = fixture("opus.ogg");
    let cut = &data[..data.len() / 2];
    let mut io = MemoryIo::from_slice(cut);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("cut.ogg");
    // Either the header fails cleanly or packets flow until EOF; never panic.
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
fn empty_input_eof() {
    let mut io = MemoryIo::from_slice(&[]);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("empty.ogg");
    assert!(demux.read_header(&mut ctx, &mut io).is_err());
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}
