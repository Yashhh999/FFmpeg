//! Oracle tests for the Ogg muxer.
//!
//! Two layers, both standalone (no ffmpeg needed at test time):
//!
//! 1. Roundtrip property over every demuxer fixture:
//!    our demux -> our mux -> our demux must reproduce the stream
//!    parameters, extradata and packet (size, pts, dts, duration).
//!    The muxer writes the same `Lavf63.16.100` vendor string the fixtures
//!    carry, so Vorbis/Theora extradata (which embeds the comment header)
//!    is byte-identical. Two upstream limitations are documented below:
//!    Vorbis end trimming is not representable in `oggenc.c` (it ignores
//!    `AV_PKT_DATA_SKIP_SAMPLES`), so the stream duration can grow by the
//!    trimmed samples; chained links restart their timestamps.
//!
//! 2. An embedded ffprobe 9.1 record of one deterministic remux
//!    (`vorbis.ogg`, bitexact, serial offset 0), captured at fixture time:
//!    the test rebuilds the exact same bytes and compares our demuxer's
//!    stream/packet/format fields against the recorded ones.

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{flags, AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer};
use rustmpeg_util::{av_rescale, AVPacket, AVERROR_EOF};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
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

/// Build the mux-side context from a demuxed one: upstream copies the
/// codec parameters and metadata, the muxer owns the time bases.
fn mux_ctx_from(demuxed: &Demuxed) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux.ogg");
    for st in &demuxed.ctx.streams {
        let mut n = AVStream::new(st.index);
        n.id = st.id;
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        n.metadata.clone_from(&st.metadata);
        ctx.streams.push(n);
    }
    ctx
}

/// Demux -> mux. `bitexact` selects the fixed `ffmpeg` vendor string and,
/// with `serial_offset`, deterministic serial numbering; the ffprobe record
/// needs reproducible bytes.
fn remux(demuxed: &Demuxed, bitexact: bool, serial_offset: Option<i32>) -> Vec<u8> {
    let mut ctx = mux_ctx_from(demuxed);
    if bitexact {
        ctx.flags |= flags::BITEXACT;
    }
    let mut muxer = OggMuxer::new();
    if let Some(offset) = serial_offset {
        muxer.set_serial_offset(offset);
    }
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut ctx, &mut out).unwrap();
    for p in &demuxed.packets {
        muxer.write_packet(&mut ctx, &mut out, p).unwrap();
    }
    muxer.write_trailer(&mut ctx, &mut out).unwrap();
    out.into_bytes()
}

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// All demuxer fixtures (chained streams included).
const FIXTURES: &[&str] = &[
    "av_theora_vorbis.ogg",
    "chained_vorbis.ogg",
    "flac.ogg",
    "flac_stereo.ogg",
    "opus.ogg",
    "opus_long.ogg",
    "opus_stereo.ogg",
    "theora.ogg",
    "vorbis.ogg",
    "vorbis_long.ogg",
    "vorbis_stereo48k.ogg",
];

#[test]
fn remux_roundtrip_matches_demuxer_fixtures() {
    for name in FIXTURES {
        let data = fixture(name);
        let first = demux_all(name, &data);
        let bytes = remux(&first, false, None);
        let second = demux_all(&format!("remux_{name}"), &bytes);

        assert_eq!(
            first.ctx.streams.len(),
            second.ctx.streams.len(),
            "{name}: stream count"
        );
        for (a, b) in first.ctx.streams.iter().zip(second.ctx.streams.iter()) {
            let s = format!("{name}: stream {}", a.index);
            assert_eq!(a.codecpar.codec_id, b.codecpar.codec_id, "{s}: codec id");
            assert_eq!(a.codecpar.codec_type, b.codecpar.codec_type, "{s}: codec type");
            assert_eq!(a.codecpar.sample_rate, b.codecpar.sample_rate, "{s}: sample rate");
            assert_eq!(
                a.codecpar.ch_layout.nb_channels, b.codecpar.ch_layout.nb_channels,
                "{s}: channels"
            );
            assert_eq!(a.codecpar.width, b.codecpar.width, "{s}: width");
            assert_eq!(a.codecpar.height, b.codecpar.height, "{s}: height");
            assert_eq!(a.time_base, b.time_base, "{s}: time base");
            assert_eq!(a.start_time, b.start_time, "{s}: start time");
            assert_eq!(
                a.codecpar.extradata, b.codecpar.extradata,
                "{s}: extradata"
            );
            // Vorbis end trimming is lost by the muxer (oggenc.c ignores
            // AV_PKT_DATA_SKIP_SAMPLES), so the duration may grow by the
            // trimmed samples. Every other codec carries its final granule
            // in the last packet.
            if a.codecpar.codec_id != AV_CODEC_ID_VORBIS {
                assert_eq!(a.duration, b.duration, "{s}: duration");
            } else if !name.contains("chained") {
                // The remuxed stream ends at the last packet granule.
                let last = first
                    .packets
                    .iter()
                    .rev()
                    .find(|p| p.stream_index == a.index)
                    .unwrap();
                assert_eq!(
                    b.duration,
                    last.pts + last.duration,
                    "{s}: untrimmed duration"
                );
            }
        }

        // Chained streams are muxed as a new link by the metadata restart
        // path, so their timestamps restart at 0. Packet identity (size,
        // duration) is still preserved.
        let chained = name.contains("chained");
        for si in 0..first.ctx.streams.len() as i32 {
            let ap: Vec<&AVPacket> =
                first.packets.iter().filter(|p| p.stream_index == si).collect();
            let bp: Vec<&AVPacket> =
                second.packets.iter().filter(|p| p.stream_index == si).collect();
            assert_eq!(ap.len(), bp.len(), "{name}: stream {si} packet count");
            for (i, (a, b)) in ap.iter().zip(bp.iter()).enumerate() {
                let s = format!("{name}: stream {si} packet {i}");
                assert_eq!(a.size(), b.size(), "{s}: size");
                assert_eq!(a.duration, b.duration, "{s}: duration");
                assert_eq!(a.flags, b.flags, "{s}: flags");
                if !chained {
                    assert_eq!(a.pts, b.pts, "{s}: pts");
                    assert_eq!(a.dts, b.dts, "{s}: dts");
                }
            }
        }
    }
}

/// MD5 of the output of the reference Ogg muxer for every fixture, captured
/// at fixture-generation time with Gyan FFmpeg 9.1:
///
/// ```text
/// ffmpeg -i <fixture> -c copy -fflags +bitexact -serial_offset 0 -f ogg out.ogg
/// ```
///
/// `OggMuxer` reproduces these byte-for-byte (same `ffmpeg` bitexact vendor
/// string, serial numbering, page segmentation and CRC).
const UPSTREAM_OGG_MUX_MD5: &[(&str, &str)] = &[
    ("av_theora_vorbis.ogg", "af830f16133429910ef298ccd77c15a5"),
    ("chained_vorbis.ogg", "aa51efea28fecf6df7b32ba7a5c03368"),
    ("flac.ogg", "a41d7933168c771c16dcabe7ed10d0e3"),
    ("flac_stereo.ogg", "8f7734c93b8f146bc4563bba75f14238"),
    ("opus.ogg", "5b625d8fe66c4477d4dc424b4d78c85e"),
    ("opus_long.ogg", "1b17327fffe6341aa03255b46226f37b"),
    ("opus_stereo.ogg", "e994162b6734d36743db7addc30f3130"),
    ("theora.ogg", "8d92d101c27e0db2d20db374811e8ca4"),
    ("vorbis.ogg", "8ada5990e0083e49b000a7b296ca4089"),
    ("vorbis_long.ogg", "74a2116d109927c164e4e154ca263a8e"),
    ("vorbis_stereo48k.ogg", "e00a65c07924fdb2f47987b29af77074"),
];

#[test]
fn bitexact_remux_is_byte_identical_to_upstream_ogg_muxer() {
    for (name, expected) in UPSTREAM_OGG_MUX_MD5 {
        let first = demux_all(name, &fixture(name));
        let bytes = remux(&first, true, Some(0));
        assert_eq!(&md5_hex(&bytes), expected, "{name}: muxed bytes");
    }

    // Default bitexact serial derivation (CRC-32 of the header packets),
    // i.e. without `-serial_offset`:
    //   ffmpeg -i vorbis.ogg -c copy -fflags +bitexact -f ogg out.ogg
    let first = demux_all("vorbis.ogg", &fixture("vorbis.ogg"));
    let bytes = remux(&first, true, None);
    assert_eq!(
        md5_hex(&bytes),
        "796abfb7fc79c42de3dd63256e389ccd",
        "vorbis.ogg: default serial"
    );
}

/// ffprobe 9.1 output for the deterministic `vorbis.ogg` remux
/// (`bitexact`, serial offset 0), captured at fixture-generation time with:
///
/// ```text
/// ffprobe -v error \
///   -show_entries stream=index,codec_name,codec_type,sample_rate,channels,time_base,start_pts,duration_ts,extradata_size:packet=stream_index,pts,dts,size,duration,flags:format=format_name,start_time,duration,size,bit_rate \
///   -of compact vorbis_bitexact.ogg
/// ```
const FFPROBE_VORBIS_REMUX: &str = "\
packet|stream_index=0|pts=-128|dts=-128|duration=128|size=31|flags=K__\n\
packet|stream_index=0|pts=0|dts=0|duration=576|size=60|flags=K__\n\
packet|stream_index=0|pts=576|dts=576|duration=1024|size=39|flags=K__\n\
packet|stream_index=0|pts=1600|dts=1600|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=2624|dts=2624|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=3648|dts=3648|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=4672|dts=4672|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=5696|dts=5696|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=6720|dts=6720|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=7744|dts=7744|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=8768|dts=8768|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=9792|dts=9792|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=10816|dts=10816|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=11840|dts=11840|duration=1024|size=39|flags=K__\n\
packet|stream_index=0|pts=12864|dts=12864|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=13888|dts=13888|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=14912|dts=14912|duration=1024|size=37|flags=K__\n\
packet|stream_index=0|pts=15936|dts=15936|duration=1024|size=49|flags=K__\n\
packet|stream_index=0|pts=16960|dts=16960|duration=1024|size=126|flags=K__\n\
stream|index=0|codec_name=vorbis|codec_type=audio|sample_rate=44100|channels=1|time_base=1/44100|start_pts=0|duration_ts=17984|extradata_size=3244\n\
format|format_name=ogg|start_time=0.000000|duration=0.407800|size=4216|bit_rate=82707";

fn record_fields(line: &str) -> Vec<(&str, &str)> {
    let mut it = line.split('|');
    let _kind = it.next().expect("record kind");
    it.map(|f| f.split_once('=').expect("key=value")).collect()
}

fn field<'a>(fields: &[(&'a str, &'a str)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("field {key}"))
        .1
}

fn field_i64(fields: &[(&str, &str)], key: &str) -> i64 {
    field(fields, key).parse().unwrap_or_else(|_| panic!("{key}"))
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_FLAC => "flac",
        AV_CODEC_ID_THEORA => "theora",
        _ => "none",
    }
}

#[test]
fn remuxed_vorbis_matches_embedded_ffprobe_record() {
    let data = fixture("vorbis.ogg");
    let first = demux_all("vorbis.ogg", &data);
    let bytes = remux(&first, true, Some(0));
    let mut second = demux_all("vorbis_bitexact.ogg", &bytes);

    let mut streams = Vec::new();
    let mut packets = Vec::new();
    let mut format = None;
    for line in FFPROBE_VORBIS_REMUX.lines() {
        let fields = record_fields(line);
        match line.split('|').next().unwrap() {
            "stream" => streams.push(fields),
            "packet" => packets.push(fields),
            "format" => format = Some(fields),
            other => panic!("unknown record {other}"),
        }
    }

    // --- streams ---
    assert_eq!(streams.len(), second.ctx.streams.len());
    for (exp, st) in streams.iter().zip(second.ctx.streams.iter()) {
        assert_eq!(field_i64(exp, "index") as i32, st.index);
        assert_eq!(field(exp, "codec_name"), codec_name(st.codecpar.codec_id));
        assert_eq!(
            field(exp, "codec_type"),
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO { "audio" } else { "video" }
        );
        assert_eq!(field_i64(exp, "sample_rate") as i32, st.codecpar.sample_rate);
        assert_eq!(
            field_i64(exp, "channels") as i32,
            st.codecpar.ch_layout.nb_channels
        );
        assert_eq!(
            field(exp, "time_base"),
            format!("{}/{}", st.time_base.num, st.time_base.den)
        );
        assert_eq!(field_i64(exp, "start_pts"), st.start_time);
        assert_eq!(field_i64(exp, "duration_ts"), st.duration);
        assert_eq!(
            field_i64(exp, "extradata_size") as usize,
            st.codecpar.extradata.len()
        );
    }

    // --- packets ---
    assert_eq!(packets.len(), second.packets.len());
    for (i, (exp, pkt)) in packets.iter().zip(second.packets.iter()).enumerate() {
        let st = &second.ctx.streams[pkt.stream_index as usize];
        let s = format!("packet {i}");
        assert_eq!(field_i64(exp, "stream_index") as i32, pkt.stream_index, "{s}");
        assert_eq!(field_i64(exp, "pts"), pkt.pts, "{s}: pts");
        assert_eq!(field_i64(exp, "dts"), pkt.dts, "{s}: dts");
        assert_eq!(field_i64(exp, "duration"), pkt.duration, "{s}: duration");
        assert_eq!(field_i64(exp, "size") as usize, pkt.size(), "{s}: size");
        // ffprobe's generic layer marks audio (intra-only) packets as key.
        let key = pkt.flags & rustmpeg_util::pkt_flag::KEY != 0
            || st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO;
        assert_eq!(field(exp, "flags").starts_with('K'), key, "{s}: key flag");
    }

    // --- format ---
    second.ctx.deduce_timing();
    let exp = format.expect("format record");
    assert_eq!(field(&exp, "format_name"), second.ctx.format_name);
    assert_eq!(field_i64(&exp, "size") as usize, bytes.len());
    let start_us = second.ctx.start_time;
    let duration_us = second.ctx.duration;
    assert_eq!(field(&exp, "start_time"), &format!("{:.6}", start_us as f64 / 1e6));
    assert_eq!(field(&exp, "duration"), &format!("{:.6}", duration_us as f64 / 1e6));
    let bit_rate = av_rescale(8 * bytes.len() as i64, 1_000_000, duration_us);
    assert_eq!(field_i64(&exp, "bit_rate"), bit_rate);

    // The record above is for the exact bytes this test produced.
    assert_eq!(second.ctx.format_name, "ogg");
}
