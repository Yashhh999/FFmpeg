//! Differential oracle tests against `FFmpeg` 9.1 for the raw TAK demuxer
//! (`libavformat/takdec.c`, `ff_tak_demuxer`).
//!
//! Fixtures are embedded as hex under `tests/tak/` (crafted from the C
//! metadata/streaminfo logic; see `tests/tak/gen_fixtures.py`). The matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured with
//! `-fflags noparse`: takdec.c sets `need_parsing = AVSTREAM_PARSE_FULL_RAW`
//! and the TAK parser in `demux.c` re-chunks the raw packets, so parsing is
//! disabled to expose exactly what the demuxer produces.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * Packets are raw `raw_packet_size` (1024) chunks, or
//!   `min(bytes-left, 1024)` once a LAST_FRAME metadata block fixed the end
//!   offset. With noparse the ffprobe packet fields are demuxer-owned
//!   (no pts/dts/duration are set: asserted as NOPTS/0).
//! * `bits_per_raw_sample`, `sample_fmt` and `channel_layout` string come
//!   from the decoder opened by find_stream_info; extradata_size is compared.
//! * probe_score is only shown by ffprobe when the format was probed, not
//!   forced with -f tak: asserted against the local probe instead.
//!
//! There is no TAK muxer in FFmpeg 9.1, so the crafted fixtures are the
//! oracle inputs.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_TAK, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::TakDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    size: usize,
    pos: Option<i64>,
    flags: String,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    stream: Vec<(String, String)>,
    format: Vec<(String, String)>,
    rc: i32,
}

fn parse_reference(path: &str) -> Reference {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                r.stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => mode = Mode::None,
            "[FORMAT]" => {
                r.format.clear();
                mode = Mode::Format;
            }
            "[/FORMAT]" => mode = Mode::None,
            _ if line.starts_with("[rc=") => r.rc = line[4..line.len() - 1].parse().unwrap(),
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" if v != "N/A" => pkt.pos = v.parse().ok(),
                            "flags" => pkt.flags = v.to_string(),
                            _ => {}
                        },
                        Mode::Stream => r.stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

fn ref_get<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    duration: i64,
    extradata_len: usize,
    /// APE tag items parsed at the END metadata block.
    metadata: &'static [(&'static str, &'static str)],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "tak_min",
        input: "tests/tak/tak_min.tak.hex",
        reference: "tests/tak/tak_min.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[],
    },
    Fixture {
        name: "tak_frames",
        input: "tests/tak/tak_frames.tak.hex",
        reference: "tests/tak/tak_frames.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[],
    },
    Fixture {
        name: "tak_end_extra",
        input: "tests/tak/tak_end_extra.tak.hex",
        reference: "tests/tak/tak_end_extra.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[],
    },
    Fixture {
        name: "tak_layout",
        input: "tests/tak/tak_layout.tak.hex",
        reference: "tests/tak/tak_layout.tak.ffprobe.txt",
        sample_rate: 48000,
        channels: 2,
        layout_mask: 0x3,
        duration: 12345,
        extradata_len: 13,
        metadata: &[],
    },
    Fixture {
        name: "tak_layout_zero",
        input: "tests/tak/tak_layout_zero.tak.hex",
        reference: "tests/tak/tak_layout_zero.tak.ffprobe.txt",
        sample_rate: 8000,
        channels: 2,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 13,
        metadata: &[],
    },
    Fixture {
        name: "tak_last_frame",
        input: "tests/tak/tak_last_frame.tak.hex",
        reference: "tests/tak/tak_last_frame.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[],
    },
    Fixture {
        name: "tak_encoder",
        input: "tests/tak/tak_encoder.tak.hex",
        reference: "tests/tak/tak_encoder.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[],
    },
    Fixture {
        name: "tak_md5",
        input: "tests/tak/tak_md5.tak.hex",
        reference: "tests/tak/tak_md5.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[],
    },
    Fixture {
        name: "tak_bad_crc",
        input: "tests/tak/tak_bad_crc.tak.hex",
        reference: "tests/tak/tak_bad_crc.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[],
    },
    Fixture {
        name: "tak_ape",
        input: "tests/tak/tak_ape.tak.hex",
        reference: "tests/tak/tak_ape.tak.ffprobe.txt",
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        duration: 1000,
        extradata_len: 10,
        metadata: &[("Title", "TAK fixture"), ("Artist", "rustmpeg")],
    },
];

fn read_header_ok(
    f: &Fixture,
    demux: &mut TakDemuxer,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) {
    demux
        .read_header(ctx, io)
        .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));
    assert_eq!(ctx.format_name, "tak", "{}: format name", f.name);
    assert_eq!(ctx.format_long_name, "raw TAK", "{}: long name", f.name);
    let st = &ctx.streams[0];
    assert_eq!(
        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
        "{}: codec type",
        f.name
    );
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_TAK, "{}: codec id", f.name);
    assert_eq!(
        st.codecpar.sample_rate, f.sample_rate,
        "{}: sample rate",
        f.name
    );
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{}: channels",
        f.name
    );
    assert_eq!(
        st.codecpar.ch_layout.mask, f.layout_mask,
        "{}: channel mask",
        f.name
    );
    assert_eq!(st.duration, f.duration, "{}: duration", f.name);
    assert_eq!(st.start_time, 0, "{}: start time", f.name);
    assert_eq!(
        st.time_base,
        AVRational::new(1, f.sample_rate),
        "{}: time base",
        f.name
    );
    assert_eq!(
        st.codecpar.extradata.len(),
        f.extradata_len,
        "{}: extradata size",
        f.name
    );
}

#[test]
fn oracle_tak_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let mut demux = TakDemuxer::new();
        assert_eq!(demux.probe(&data), 50, "{}: probe", f.name);
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        read_header_ok(f, &mut demux, &mut ctx, &mut io);

        let r = parse_reference(f.reference);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);
        assert_eq!(
            ref_get(&r.format, "format_name"),
            Some("tak"),
            "{}: ffprobe format",
            f.name
        );
        assert_eq!(
            ref_get(&r.format, "format_long_name"),
            Some("raw TAK"),
            "{}: ffprobe long format",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "codec_name"),
            Some("tak"),
            "{}: ffprobe codec",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "sample_rate"),
            Some(f.sample_rate.to_string().as_str()),
            "{}: ffprobe rate",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "channels"),
            Some(f.channels.to_string().as_str()),
            "{}: ffprobe channels",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "time_base"),
            Some(format!("1/{}", f.sample_rate).as_str()),
            "{}: ffprobe tb",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "duration_ts"),
            Some(f.duration.to_string().as_str()),
            "{}: ffprobe duration_ts",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "extradata_size"),
            Some(f.extradata_len.to_string().as_str()),
            "{}: ffprobe extradata",
            f.name
        );

        // APE tag items: ffprobe prints them as TAG:key=value.
        let mut ref_tags: Vec<(String, String)> = r
            .format
            .iter()
            .filter_map(|(k, v)| k.strip_prefix("TAG:").map(|k| (k.to_string(), v.clone())))
            .collect();
        let mut our_tags = demux.metadata.clone();
        ref_tags.sort();
        our_tags.sort();
        let mut expected: Vec<(String, String)> = f
            .metadata
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        expected.sort();
        assert_eq!(our_tags, expected, "{}: metadata", f.name);
        assert_eq!(ref_tags, expected, "{}: ffprobe metadata", f.name);

        let time_base = ctx.streams[0].time_base;
        let mut idx = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
                    assert_eq!(p.time_base, time_base, "{}: pkt {idx} time base", f.name);
                    assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
                    assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
                    assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
                    assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
                    let rp = r
                        .packets
                        .get(idx)
                        .unwrap_or_else(|| panic!("{}: extra packet {idx}", f.name));
                    assert_eq!(rp.size, p.size(), "{}: pkt {idx} size", f.name);
                    assert_eq!(rp.pos, Some(p.pos), "{}: pkt {idx} pos", f.name);
                    assert_eq!(rp.flags, "___", "{}: ref pkt {idx} flags", f.name);
                    idx += 1;
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "{}: end error", f.name);
                    break;
                }
            }
        }
        assert_eq!(idx, r.packets.len(), "{}: packet count", f.name);
    }
}

#[test]
fn tak_header_errors() {
    for (name, input) in [
        ("tak_dup_streaminfo", "tests/tak/tak_dup_streaminfo.tak.hex"),
        (
            "tak_last_frame_bad_size",
            "tests/tak/tak_last_frame_bad_size.tak.hex",
        ),
        ("tak_md5_bad_size", "tests/tak/tak_md5_bad_size.tak.hex"),
        ("tak_trunc", "tests/tak/tak_trunc.tak.hex"),
    ] {
        let data = load_hex(input);
        let mut demux = TakDemuxer::new();
        let mut ctx = AVFormatContext::new(name);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA,
            "{name}: header error"
        );
        let r = parse_reference(&format!("tests/tak/{name}.tak.ffprobe.txt"));
        assert_eq!(r.rc, 1, "{name}: ffprobe rc");
        assert!(r.packets.is_empty(), "{name}: no packets");
    }
}

#[test]
fn tak_crc_explode() {
    // Default error_recognition (AV_EF_CRCCHECK) only logs; EXPLODE fails.
    let data = load_hex("tests/tak/tak_bad_crc.tak.hex");
    let mut demux = TakDemuxer::new();
    demux.error_recognition = 1 << 3; // AV_EF_EXPLODE
    let mut ctx = AVFormatContext::new("tak_bad_crc");
    let mut io = MemoryIo::from_slice(&data);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn tak_odd_inputs() {
    // "tBaK" only: C reaches the metadata loop and reads an END block at EOF.
    let data = load_hex("tests/tak/tak_hdr_only.tak.hex");
    let mut demux = TakDemuxer::new();
    let mut ctx = AVFormatContext::new("tak_hdr_only");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(demux.metadata, []);
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 0);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1));
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );

    // No "tBaK": seek back, return success, then raw packets from offset 0.
    let data = load_hex("tests/tak/tak_notak.tak.hex");
    let mut demux = TakDemuxer::new();
    assert_eq!(demux.probe(&data), 0);
    let mut ctx = AVFormatContext::new("tak_notak");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.size(), data.len());
    assert_eq!(p.pos, 0);
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );

    // 3 bytes: the -4 seek fails, position stays at 3, no packet.
    let data = load_hex("tests/tak/tak_probe_short.tak.hex");
    let mut demux = TakDemuxer::new();
    assert_eq!(demux.probe(&data), 0);
    let mut ctx = AVFormatContext::new("tak_probe_short");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}
