//! Oracle tests for the Ogg Speex mapping (`oggparsespeex.c` demuxer and the
//! Speex parts of `oggenc.c` muxer).
//!
//! The fixtures are Speex-in-Ogg files produced once with FFmpeg 9.1
//! (`libspeex` encoder + Ogg muxer) and stored as hex under
//! `tests/fixtures/`; `ogg_speex_oracle.txt` records the stream/packet values
//! captured at the same time with `ffprobe -show_streams -show_packets`, so
//! the tests run standalone without ffmpeg installed.
//!
//! Fixture generation (FFmpeg 9.1, libspeex + Ogg muxer):
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=16000:duration=0.5 -c:a libspeex -ar 16000 -ac 1 -f ogg speex_16k_mono.ogg
//! ffmpeg -f lavfi -i sine=frequency=330:sample_rate=8000:duration=0.5  -c:a libspeex -ar 8000  -ac 2 -f ogg speex_8k_stereo.ogg
//! ffmpeg -f lavfi -i sine=frequency=550:sample_rate=16000:duration=0.5 -c:a libspeex -q:a 5 -ar 16000 -ac 1 -f ogg speex_16k_vbr.ogg
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=16000:duration=2   -c:a libspeex -ar 16000 -ac 1 -f ogg speex_16k_long.ogg
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=16000:duration=0.5 -c:a libspeex -ar 16000 -ac 1 -metadata title="speex title" -metadata artist=oracle -f ogg speex_meta.ogg
//! ```
//!
//! Remux records are byte-identity checks against the reference Ogg muxer:
//!
//! ```text
//! ffmpeg -i <fixture> -c copy -fflags +bitexact -f ogg out.spx
//! ```
//!
//! `-fflags +bitexact` is required for determinism: without it the Ogg muxer
//! picks random serial numbers and writes the versioned `Lavf...` comment
//! vendor string. With it the serial is the CRC-32 of the header packets and
//! the vendor string is `ffmpeg`.
//!
//! The CLI invocation above also shifts timestamps: without `-copyts`,
//! `ffmpeg_demux.c` sets `f->ts_offset = -ic->start_time` (in AV_TIME_BASE
//! units) and `ffmpeg_mux.c` adds it back rescaled to the stream time base.
//! Speex streams start at a negative PTS (the encoder delay), so the remuxed
//! file starts at 0 instead. [`cli_ts_shift`] models exactly that so the byte
//! comparison covers the muxer, not the CLI.

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{
    flags, AVFormatContext, AVStream, InputFormat, OutputFormat, AV_TIME_BASE_Q,
};
use rustmpeg_formats_ogg::speex::SpeexHeader;
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer};
use rustmpeg_util::{av_rescale_q, pkt_flag, AVPacket, AVERROR_EOF, AV_NOPTS_VALUE};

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
    sample_rate: i32,
    channels: i32,
    time_base: String,
    start_pts: Option<i64>,
    duration_ts: Option<i64>,
    extra_size: usize,
    extra: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    duration: Option<i64>,
    pos: Option<i64>,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct OracleFile {
    hex_name: String,
    streams: Vec<StreamRec>,
    packets: Vec<PktRec>,
    remux_md5: String,
    remux_size: usize,
    remux_hex: String,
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

fn load_oracle() -> Vec<OracleFile> {
    let text =
        std::fs::read_to_string(fixture_dir().join("ogg_speex_oracle.txt")).expect("oracle text");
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
        match kind {
            "STREAM" => out.last_mut().expect("FILE first").streams.push(StreamRec {
                codec: field(&f, "codec").to_string(),
                codec_type: field(&f, "type").to_string(),
                sample_rate: field(&f, "sample_rate").parse().unwrap(),
                channels: field(&f, "channels").parse().unwrap(),
                time_base: field(&f, "time_base").to_string(),
                start_pts: opt_i64(field(&f, "start_pts")),
                duration_ts: opt_i64(field(&f, "duration_ts")),
                extra_size: field(&f, "extradata_size").parse().unwrap(),
                extra: Vec::new(),
            }),
            "EXTRA" => {
                let cur = out.last_mut().expect("FILE first");
                let last = cur.streams.last_mut().expect("STREAM before EXTRA");
                last.extra = hex_bytes(line.split('|').nth(1).unwrap());
            }
            "PACKET" => out.last_mut().expect("FILE first").packets.push(PktRec {
                stream: field(&f, "stream").parse().unwrap(),
                pts: opt_i64(field(&f, "pts")),
                dts: opt_i64(field(&f, "dts")),
                size: field(&f, "size").parse().unwrap(),
                duration: opt_i64(field(&f, "duration")),
                pos: opt_i64(field(&f, "pos")),
                key: field(&f, "key") == "1",
            }),
            "REMUX" => {
                let cur = out.last_mut().expect("FILE first");
                cur.remux_md5 = field(&f, "md5").to_string();
                cur.remux_size = field(&f, "size").parse().unwrap();
                cur.remux_hex = field(&f, "hex").to_string();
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
        assert_eq!(
            ctx.streams.len(),
            o.streams.len(),
            "{}: stream count",
            o.hex_name
        );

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
            assert_eq!(st.codecpar.sample_rate, exp.sample_rate, "{s}: sample rate");
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{s}: channels"
            );
            assert_eq!(
                format!("{}/{}", st.time_base.num, st.time_base.den),
                exp.time_base,
                "{s}: time base"
            );
            // start_time is only known after the first packet is read
            // (compute_pkt_fields), exactly like the reference.
            assert_eq!(
                st.start_time,
                exp.start_pts.unwrap_or(AV_NOPTS_VALUE),
                "{s}: start pts"
            );
            assert_eq!(
                st.duration,
                exp.duration_ts.unwrap_or(AV_NOPTS_VALUE),
                "{s}: duration"
            );
            assert_eq!(
                st.codecpar.extradata.len(),
                exp.extra_size,
                "{s}: extradata size"
            );
            assert_eq!(st.codecpar.extradata, exp.extra, "{s}: extradata bytes");
        }

        // compute_pkt_fields marks intra-only codecs (all audio) as key
        // frames; the Ogg demuxer itself leaves pflags 0 for Speex. Same
        // convention as the ogg_oracle.rs test.
        let ours: Vec<PktRec> = packets
            .iter()
            .map(|p| {
                let audio =
                    ctx.streams[p.stream_index as usize].codecpar.codec_type == AVMEDIA_TYPE_AUDIO;
                PktRec {
                    stream: p.stream_index,
                    pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                    dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                    size: p.size(),
                    duration: (p.duration != 0).then_some(p.duration),
                    pos: (p.pos >= 0).then_some(p.pos),
                    key: p.flags & pkt_flag::KEY != 0 || audio,
                }
            })
            .collect();
        assert_eq!(ours.len(), o.packets.len(), "{}: packet count", o.hex_name);
        for (i, (a, b)) in ours.iter().zip(o.packets.iter()).enumerate() {
            assert_eq!(a, b, "{}: packet {i}", o.hex_name);
        }
        assert!(!packets.is_empty(), "{}: no packets", o.hex_name);
    }
}

#[test]
fn identification_header_fields() {
    // The EXTRA records are the identification packets, so this also checks
    // the full-field parser against real libspeex output.
    for o in load_oracle() {
        let st = &o.streams[0];
        let h = SpeexHeader::parse(&st.extra).expect("identification header");
        let s = &o.hex_name;
        assert_eq!(h.version, "1.2.1", "{s}: version");
        assert_eq!(h.rate, st.sample_rate, "{s}: rate");
        assert_eq!(h.nb_channels, st.channels, "{s}: channels");
        assert_eq!(h.header_size, 80, "{s}: header size");
        assert_eq!(h.frames_per_packet, 1, "{s}: frames per packet");
        if st.sample_rate == 8000 {
            assert_eq!(h.mode, 0, "{s}: narrowband");
            assert_eq!(h.frame_size, 160, "{s}: frame size");
        } else {
            assert_eq!(h.mode, 1, "{s}: wideband");
            assert_eq!(h.frame_size, 320, "{s}: frame size");
        }
        if s.contains("vbr") {
            assert_eq!(h.vbr, 1, "{s}: vbr flag");
            assert_eq!(h.bitrate, -1, "{s}: vbr bitrate");
        } else {
            assert_eq!(h.vbr, 0, "{s}: vbr flag");
            assert!(h.bitrate > 0, "{s}: bitrate");
        }
    }
}

#[test]
fn channel_layout_is_the_default_layout() {
    // av_channel_layout_default: mono = AV_CH_LAYOUT_MONO (front center),
    // stereo = AV_CH_LAYOUT_STEREO (front left | front right). ffprobe reports
    // "unknown" because the Speex decoder overwrites the layout during
    // find_stream_info, so this is checked here instead of against the oracle.
    for o in load_oracle() {
        let data = hex_fixture(&o.hex_name);
        let Demuxed { ctx, .. } = demux_all(&o.hex_name, &data);
        let st = &ctx.streams[0];
        let expected = if o.streams[0].channels == 1 { 0x4 } else { 0x3 };
        assert_eq!(st.codecpar.ch_layout.mask, expected, "{}", o.hex_name);
    }
}

#[test]
fn comment_header_fills_metadata() {
    for o in load_oracle() {
        let data = hex_fixture(&o.hex_name);
        let Demuxed { ctx, .. } = demux_all(&o.hex_name, &data);
        let meta = &ctx.streams[0].metadata;
        let has = |k: &str, v: &str| meta.iter().any(|(mk, mv)| mk == k && mv == v);
        assert!(
            meta.iter().any(|(k, _)| k == "encoder"),
            "{}: encoder tag",
            o.hex_name
        );
        if o.hex_name.starts_with("speex_meta") {
            assert!(has("title", "speex title"), "title tag");
            assert!(has("artist", "oracle"), "artist tag");
        } else {
            assert!(meta.is_empty() || meta.iter().all(|(k, _)| k == "encoder"));
        }
    }
}

/// Build the mux-side context from a demuxed one, mirroring the CLI's
/// `-c copy`: copy codec parameters, time base and metadata per stream.
fn mux_ctx_from(demuxed: &Demuxed) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux.spx");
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

/// The timestamp shift the reference CLI applies to every packet:
/// `fftools/ffmpeg_demux.c` computes `f->ts_offset = -timestamp` where
/// `timestamp` includes `ic->start_time` (AV_TIME_BASE units), and
/// `fftools/ffmpeg_mux.c` applies `av_rescale_q(ifile->ts_offset,
/// AV_TIME_BASE_Q, pkt->time_base)` (the output `of->start_time` is
/// AV_NOPTS_VALUE here, so its own offset is 0).
fn cli_ts_shift(st: &AVStream) -> i64 {
    if st.start_time == AV_NOPTS_VALUE {
        return 0;
    }
    let start_us = av_rescale_q(st.start_time, st.time_base, AV_TIME_BASE_Q);
    av_rescale_q(-start_us, AV_TIME_BASE_Q, st.time_base)
}

fn remux(demuxed: &Demuxed) -> Vec<u8> {
    let mut ctx = mux_ctx_from(demuxed);
    ctx.flags |= flags::BITEXACT;
    let shift = cli_ts_shift(&demuxed.ctx.streams[0]);
    let mut muxer = OggMuxer::new();
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut ctx, &mut out).unwrap();
    for p in &demuxed.packets {
        let mut p = p.clone();
        if p.pts != AV_NOPTS_VALUE {
            p.pts += shift;
        }
        if p.dts != AV_NOPTS_VALUE {
            p.dts += shift;
        }
        muxer.write_packet(&mut ctx, &mut out, &p).unwrap();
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
        assert_eq!(md5_hex(&bytes), o.remux_md5, "{}: remux md5", o.hex_name);
        // Full byte comparison, not only the hash.
        let expected = hex_fixture(&o.remux_hex);
        assert_eq!(bytes, expected, "{}: remuxed bytes differ", o.hex_name);
    }
}

#[test]
fn truncated_and_corrupted_inputs_never_panic() {
    let data = hex_fixture("speex_16k_mono.ogg.hex");
    for cut in [data.len() / 3, data.len() / 2, data.len() - 1] {
        let mut io = MemoryIo::from_slice(&data[..cut]);
        let mut demux = OggDemuxer::new();
        let mut ctx = AVFormatContext::new("cut.spx");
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
    let mut ctx = AVFormatContext::new("corrupt.spx");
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
