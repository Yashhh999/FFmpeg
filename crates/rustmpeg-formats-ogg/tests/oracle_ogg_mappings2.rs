//! Oracle tests for the OGM, Skeleton and Dirac Ogg mappings
//! (`oggparseogm.c`, `oggparseskeleton.c`, `oggparsedirac.c` +
//! `av_dirac_parse_sequence_header`).
//!
//! The fixtures are Ogg files crafted from the C logic (no muxer exists for
//! these mappings in the reference build) and stored as hex under
//! `tests/fixtures/`; `ogg_mappings2_oracle.txt` records the values FFmpeg
//! 9.1's ffprobe reports for them, so the tests run standalone without
//! ffmpeg installed. See the oracle file header for the exact ffprobe
//! invocation (`-fflags +noparse+nofillin -analyzeduration 0 -probesize 32`,
//! which disables the generic parsers and timestamp filling so packets are
//! the demuxer's own output).
//!
//! Oracle vs structural coverage:
//! - Oracle: every stream codec/type/time base, audio sample rate/channels,
//!   video dimensions, Dirac profile/level/pix_fmt/SAR, stream start and
//!   duration (one documented exception below), and every packet's
//!   pts/dts/size/duration/pos/key flag.
//! - Structural (ffprobe does not print them): OGM text stream sample rate
//!   and channel count (the C audio branch runs for subtitle streams too),
//!   and the extradata/comment contents checked by unit tests.
//!
//! Documented limits:
//! - The OGM audio stream duration from the reference CLI (`1764`, i.e.
//!   44100 * the 0.04 s container duration) is a post-demux timing estimate,
//!   not the demuxer value (`ogg_get_length` computes 1024); it is recorded
//!   with a `~` prefix and not compared.
//! - `need_parsing` (AVSTREAM_PARSE_HEADERS/FULL) is not modelled, hence the
//!   `-noparse` oracle.
//! - Byte-identical remux is impossible: the Ogg muxer implements none of
//!   these mappings. Packet-by-packet ffprobe equality is the oracle.

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{flags, AVFormatContext, InputFormat};
use rustmpeg_formats_ogg::OggDemuxer;
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AV_NOPTS_VALUE};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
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

fn opt_i64(s: &str) -> Option<i64> {
    if s == "N" || s == "?" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("timestamp"))
    }
}

fn fields(line: &str) -> Vec<(&str, &str)> {
    line.split('|')
        .skip(1)
        .filter_map(|f| f.split_once('='))
        .collect()
}

fn field<'a>(fields: &[(&'a str, &'a str)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("missing field {key}"))
        .1
}

#[derive(Debug, Clone, Default)]
struct StreamRec {
    index: i32,
    codec: String,
    codec_type: String,
    time_base: String,
    sample_rate: Option<i32>,
    channels: Option<i32>,
    width: i32,
    height: i32,
    extra: usize,
    start: Option<i64>,
    duration: Option<i64>,
    compare_duration: bool,
    sar: String,
    profile: Option<i32>,
    level: Option<i32>,
    pix: Option<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    duration: i64,
    pos: Option<i64>,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct OracleFile {
    hex_name: String,
    streams: Vec<StreamRec>,
    packets: Vec<PktRec>,
}

fn load_oracle() -> Vec<OracleFile> {
    let text =
        std::fs::read_to_string(fixture_dir().join("ogg_mappings2_oracle.txt")).expect("oracle text");
    let mut out: Vec<OracleFile> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line == "END" {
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
        let cur = out.last_mut().expect("FILE first");
        match kind {
            "STREAM" => {
                let duration_raw = field(&f, "duration");
                let (compare_duration, duration_str) = match duration_raw.strip_prefix('~') {
                    Some(rest) => (false, rest),
                    None => (true, duration_raw),
                };
                cur.streams.push(StreamRec {
                    index: field(&f, "index").parse().unwrap(),
                    codec: field(&f, "codec").to_string(),
                    codec_type: field(&f, "type").to_string(),
                    time_base: field(&f, "time_base").to_string(),
                    sample_rate: field(&f, "sample_rate").parse().ok(),
                    channels: field(&f, "channels").parse().ok(),
                    width: field(&f, "width").parse().unwrap(),
                    height: field(&f, "height").parse().unwrap(),
                    extra: field(&f, "extra").parse().unwrap(),
                    start: opt_i64(field(&f, "start")),
                    duration: opt_i64(duration_str),
                    compare_duration,
                    sar: field(&f, "sar").to_string(),
                    profile: field(&f, "profile").parse().ok(),
                    level: field(&f, "level").parse().ok(),
                    pix: field(&f, "pix").parse().ok(),
                });
            }
            "PACKET" => {
                let dur = field(&f, "duration");
                cur.packets.push(PktRec {
                    stream: field(&f, "stream").parse().unwrap(),
                    pts: opt_i64(field(&f, "pts")),
                    dts: opt_i64(field(&f, "dts")),
                    size: field(&f, "size").parse().unwrap(),
                    duration: if dur == "N" { 0 } else { dur.parse().unwrap() },
                    pos: opt_i64(field(&f, "pos")),
                    key: field(&f, "key") == "1",
                });
            }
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
    // The oracle run used -fflags +nofillin.
    ctx.flags |= flags::NOFILLIN;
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

fn codec_id(name: &str) -> i32 {
    match name {
        "text" => AV_CODEC_ID_TEXT,
        "mpeg4" => AV_CODEC_ID_MPEG4,
        "mp3" => AV_CODEC_ID_MP3,
        "speex" => AV_CODEC_ID_SPEEX,
        "dirac" => AV_CODEC_ID_DIRAC,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped oracle codec {other}"),
    }
}

fn media_type(name: &str) -> i32 {
    match name {
        "video" => AVMEDIA_TYPE_VIDEO,
        "audio" => AVMEDIA_TYPE_AUDIO,
        "subtitle" => AVMEDIA_TYPE_SUBTITLE,
        "data" => AVMEDIA_TYPE_DATA,
        other => panic!("unmapped oracle type {other}"),
    }
}

#[test]
fn demux_matches_ffprobe_oracle() {
    let oracle = load_oracle();
    assert_eq!(oracle.len(), 6, "expected all oracle files");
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
        assert_eq!(ctx.streams.len(), o.streams.len(), "{}: stream count", o.hex_name);

        for exp in &o.streams {
            let st = &ctx.streams[exp.index as usize];
            let s = format!("{}: stream {}", o.hex_name, exp.index);
            assert_eq!(st.index, exp.index, "{s}: index");
            assert_eq!(st.codecpar.codec_id, codec_id(&exp.codec), "{s}: codec");
            assert_eq!(
                st.codecpar.codec_type,
                media_type(&exp.codec_type),
                "{s}: codec type"
            );
            assert_eq!(
                format!("{}/{}", st.time_base.num, st.time_base.den),
                exp.time_base,
                "{s}: time base"
            );
            if let Some(sr) = exp.sample_rate {
                assert_eq!(st.codecpar.sample_rate, sr, "{s}: sample rate");
            }
            if let Some(ch) = exp.channels {
                assert_eq!(st.codecpar.ch_layout.nb_channels, ch, "{s}: channels");
            }
            assert_eq!(st.codecpar.width, exp.width, "{s}: width");
            assert_eq!(st.codecpar.height, exp.height, "{s}: height");
            assert_eq!(st.codecpar.extradata.len(), exp.extra, "{s}: extradata size");
            assert_eq!(
                st.start_time,
                exp.start.unwrap_or(AV_NOPTS_VALUE),
                "{s}: start time"
            );
            if exp.compare_duration {
                assert_eq!(
                    st.duration,
                    exp.duration.unwrap_or(AV_NOPTS_VALUE),
                    "{s}: duration"
                );
            }
            let expected_sar = if exp.sar == "N" {
                (0, 1)
            } else {
                let (n, d) = exp.sar.split_once(':').expect("sar");
                (n.parse().unwrap(), d.parse().unwrap())
            };
            assert_eq!(
                (st.sample_aspect_ratio.num, st.sample_aspect_ratio.den),
                expected_sar,
                "{s}: sample aspect ratio"
            );
            if let Some(profile) = exp.profile {
                assert_eq!(st.codecpar.profile, profile, "{s}: profile");
            }
            if let Some(level) = exp.level {
                assert_eq!(st.codecpar.level, level, "{s}: level");
            }
            if let Some(pix) = exp.pix {
                assert_eq!(st.codecpar.format, pix, "{s}: format");
            }
        }

        let ours: Vec<PktRec> = packets
            .iter()
            .map(|p| PktRec {
                stream: p.stream_index,
                pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                size: p.size(),
                duration: p.duration,
                pos: (p.pos >= 0).then_some(p.pos),
                key: p.flags & pkt_flag::KEY != 0,
            })
            .collect();
        assert_eq!(ours.len(), o.packets.len(), "{}: packet count", o.hex_name);
        for (i, (a, b)) in ours.iter().zip(o.packets.iter()).enumerate() {
            assert_eq!(a, b, "{}: packet {i}", o.hex_name);
        }
        assert!(!packets.is_empty(), "{}: no packets", o.hex_name);
    }
}

/// Fields set by the shared OGM header path that ffprobe does not print for
/// subtitle streams: `\001text` takes the audio branch of `ogm_header`, so
/// `spu * 10000000 / time_unit` becomes the stream sample rate and the
/// channel word becomes the channel count.
#[test]
fn ogm_text_structural_fields() {
    let data = hex_fixture("ogm_text.ogg.hex");
    let Demuxed { ctx, .. } = demux_all("ogm_text.ogg", &data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_TEXT);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
    assert_eq!(st.codecpar.sample_rate, 1000); // spu 1000, time_unit 10^7
    assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
    assert!(st.codecpar.extradata.is_empty());
    assert_eq!(st.metadata, vec![("title".to_string(), "ogm text".to_string())]);
}

/// OGM granule handling: the OGM codecs are `granule_is_start`, so each
/// packet's PTS is the page granule itself (no one-packet deferral).
#[test]
fn ogm_granule_is_packet_start() {
    let data = hex_fixture("ogm_text.ogg.hex");
    let Demuxed { packets, .. } = demux_all("ogm_text.ogg", &data);
    assert_eq!(packets[0].pts, 0);
    assert_eq!(packets[1].pts, 1000);
    // The second packet is on the EOS page: its granule is the start time.
    assert_eq!(packets[1].dts, 1000);
}

#[test]
fn dirac_packets_unpack_granule() {
    // dts=5, pts_delta=3, dist=0 -> key frame at pts 8.
    let data = hex_fixture("dirac_vc2.ogg.hex");
    let Demuxed { packets, .. } = demux_all("dirac_vc2.ogg", &data);
    assert_eq!((packets[0].pts, packets[0].dts), (0, 0));
    assert_eq!((packets[1].pts, packets[1].dts), (1, 1));
    assert_ne!(packets[1].flags & pkt_flag::KEY, 0);
    assert_eq!(packets[0].flags & pkt_flag::KEY, 0);
}

#[test]
fn skeleton_stream_is_data_and_never_ends_headers_alone() {
    let data = hex_fixture("skeleton_speex.ogg.hex");
    let Demuxed { ctx, .. } = demux_all("skeleton_speex.ogg", &data);
    assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_DATA);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
    // fishead start time 1000/1000 = 1 in time base 1/1.
    assert_eq!(ctx.streams[0].start_time, 1);
    // fisbone start granule 320 lands on the Speex stream start time.
    assert_eq!(ctx.streams[1].start_time, 320);
}

#[test]
fn truncated_and_corrupted_inputs_never_panic() {
    for name in [
        "ogm_text.ogg.hex",
        "ogm_av.ogg.hex",
        "ogm_old.ogg.hex",
        "skeleton_speex.ogg.hex",
        "dirac_vc2.ogg.hex",
        "old_dirac.ogg.hex",
    ] {
        let data = hex_fixture(name);
        for cut in [data.len() / 3, data.len() / 2, data.len() - 1] {
            let mut io = MemoryIo::from_slice(&data[..cut]);
            let mut demux = OggDemuxer::new();
            let mut ctx = AVFormatContext::new("cut.ogg");
            ctx.flags |= flags::NOFILLIN;
            if demux.read_header(&mut ctx, &mut io).is_ok() {
                loop {
                    match demux.read_packet(&mut ctx, &mut io) {
                        Ok(_) => {}
                        Err(e) => {
                            assert_eq!(e, AVERROR_EOF, "{name}: cut {cut}");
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
        ctx.flags |= flags::NOFILLIN;
        if demux.read_header(&mut ctx, &mut io).is_ok() {
            loop {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(_) => {}
                    Err(e) => {
                        assert_eq!(e, AVERROR_EOF, "{name}: corrupt");
                        break;
                    }
                }
            }
        }
    }
}
