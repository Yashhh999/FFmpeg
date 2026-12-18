//! Differential oracle test against FFmpeg 9.1 for the Boa demuxer
//! (`libavformat/boadec.c`).
//!
//! Fixture bytes are embedded as hex under `tests/boa/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets`, forced with `-f boa`
//! whenever the probe score is 0).
//!
//! The demuxer sets no timestamps and no time base: ffprobe's `time_base`,
//! `duration_ts` and pts/dts are downstream deductions
//! (`avformat_find_stream_info` / `compute_pkt_fields`), so only demuxer-owned
//! fields are compared: codec parameters, packet size/pos/CORRUPT flag and
//! the payload bytes.
//!
//! `boa_probe_chan` is a 9-channel stream: boadec.c accepts it, but ffprobe
//! exits before printing a stream section because the ADPCM-MS decoder
//! refuses 9 channels. Its header fields are still asserted here.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ADPCM_MS, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::BoaDemuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

#[derive(Debug, Default, Clone)]
struct RefPacket {
    size: usize,
    pos: Option<i64>,
    flags: String,
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }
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
    let mut stream = Vec::new();
    let mut format = Vec::new();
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
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.stream = std::mem::take(&mut stream);
                mode = Mode::None;
            }
            "[FORMAT]" => {
                format.clear();
                mode = Mode::Format;
            }
            "[/FORMAT]" => {
                r.format = std::mem::take(&mut format);
                mode = Mode::None;
            }
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" if v != "N/A" => pkt.pos = v.parse().ok(),
                            "flags" => pkt.flags = v.to_string(),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => format.push((k.to_string(), v.to_string())),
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

/// `AVERROR(ENOSYS)` (POSIX errno), returned for an invalid channel count.
const AVERROR_ENOSYS: i32 = -38;

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    sample_rate: i32,
    channels: i32,
    /// `block_align * channels` after the header.
    block_align: i32,
    /// Where the demuxer starts reading packets.
    data_offset: usize,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "boa_ok",
        input: "tests/boa/boa_ok.boa.hex",
        reference: "tests/boa/boa_ok.boa.ffprobe.txt",
        probe: 50,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        block_align: 128,
        data_offset: 2096,
    },
    Fixture {
        name: "boa_mono",
        input: "tests/boa/boa_mono.boa.hex",
        reference: "tests/boa/boa_mono.boa.ffprobe.txt",
        probe: 50,
        header_error: None,
        sample_rate: 8000,
        channels: 1,
        block_align: 36,
        data_offset: 2096,
    },
    Fixture {
        name: "boa_four",
        input: "tests/boa/boa_four.boa.hex",
        reference: "tests/boa/boa_four.boa.ffprobe.txt",
        probe: 50,
        header_error: None,
        sample_rate: 48000,
        channels: 4,
        block_align: 64,
        data_offset: 2096,
    },
    Fixture {
        name: "boa_empty",
        input: "tests/boa/boa_empty.boa.hex",
        reference: "tests/boa/boa_empty.boa.ffprobe.txt",
        probe: 50,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        block_align: 128,
        data_offset: 2096,
    },
    Fixture {
        name: "boa_ch0",
        input: "tests/boa/boa_ch0.boa.hex",
        reference: "tests/boa/boa_ch0.boa.ffprobe.txt",
        probe: 50,
        header_error: Some(AVERROR_ENOSYS),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        data_offset: 0,
    },
    Fixture {
        name: "boa_ch_neg",
        input: "tests/boa/boa_ch_neg.boa.hex",
        reference: "tests/boa/boa_ch_neg.boa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_ENOSYS),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        data_offset: 0,
    },
    Fixture {
        name: "boa_ch_over",
        input: "tests/boa/boa_ch_over.boa.hex",
        reference: "tests/boa/boa_ch_over.boa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_ENOSYS),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        data_offset: 0,
    },
    Fixture {
        name: "boa_align0",
        input: "tests/boa/boa_align0.boa.hex",
        reference: "tests/boa/boa_align0.boa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        data_offset: 0,
    },
    Fixture {
        name: "boa_align_neg",
        input: "tests/boa/boa_align_neg.boa.hex",
        reference: "tests/boa/boa_align_neg.boa.ffprobe.txt",
        probe: 50,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        data_offset: 0,
    },
    Fixture {
        name: "boa_align_over",
        input: "tests/boa/boa_align_over.boa.hex",
        reference: "tests/boa/boa_align_over.boa.ffprobe.txt",
        probe: 50,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        data_offset: 0,
    },
    Fixture {
        name: "boa_data_offset",
        input: "tests/boa/boa_data_offset.boa.hex",
        reference: "tests/boa/boa_data_offset.boa.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        block_align: 128,
        data_offset: 3000,
    },
    Fixture {
        name: "boa_probe_magic",
        input: "tests/boa/boa_probe_magic.boa.hex",
        reference: "tests/boa/boa_probe_magic.boa.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        block_align: 128,
        data_offset: 2096,
    },
    Fixture {
        name: "boa_probe_rate",
        input: "tests/boa/boa_probe_rate.boa.hex",
        reference: "tests/boa/boa_probe_rate.boa.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 100_001,
        channels: 2,
        block_align: 128,
        data_offset: 2096,
    },
    Fixture {
        // Accepted by the demuxer; ffprobe cannot open a 9-channel
        // ADPCM-MS decoder and prints no stream section.
        name: "boa_probe_chan",
        input: "tests/boa/boa_probe_chan.boa.hex",
        reference: "tests/boa/boa_probe_chan.boa.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 9,
        block_align: 576,
        data_offset: 2096,
    },
    Fixture {
        name: "boa_probe_off",
        input: "tests/boa/boa_probe_off.boa.hex",
        reference: "tests/boa/boa_probe_off.boa.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        block_align: 128,
        data_offset: 1000,
    },
    Fixture {
        name: "boa_probe_align",
        input: "tests/boa/boa_probe_align.boa.hex",
        reference: "tests/boa/boa_probe_align.boa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        data_offset: 0,
    },
    Fixture {
        name: "boa_probe_size",
        input: "tests/boa/boa_probe_size.boa.hex",
        reference: "tests/boa/boa_probe_size.boa.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        block_align: 128,
        data_offset: 2096,
    },
];

#[test]
fn oracle_boa_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let mut demux = BoaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(
                f.header_error, None,
                "{}: unexpected header success",
                f.name
            ),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "boa", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Black Ops Audio",
            "{}: long name",
            f.name
        );
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_MS,
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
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
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            st.codecpar.block_align, f.block_align,
            "{}: block align",
            f.name
        );
        // boadec.c never calls avpriv_set_pts_info.
        assert_eq!(st.time_base, AVRational::new(0, 1), "{}: time base", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(
            io.avio_tell(),
            f.data_offset as i64,
            "{}: data start",
            f.name
        );

        let r = parse_reference(f.reference);
        if !r.format.is_empty() {
            assert_eq!(
                ref_get(&r.format, "format_name"),
                Some("boa"),
                "{}: ffprobe format",
                f.name
            );
            assert_eq!(
                ref_get(&r.format, "format_long_name"),
                Some("Black Ops Audio"),
                "{}: ffprobe long format",
                f.name
            );
            assert_eq!(
                ref_get(&r.format, "probe_score"),
                Some(f.probe.to_string().as_str()),
                "{}: ffprobe probe score",
                f.name
            );
        }
        if !r.stream.is_empty() {
            assert_eq!(
                ref_get(&r.stream, "codec_name"),
                Some("adpcm_ms"),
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
                ref_get(&r.stream, "channel_layout"),
                Some("unknown"),
                "{}: ffprobe layout",
                f.name
            );
        }

        // Packets are plain av_get_packet reads from data_offset: every packet
        // must equal the input bytes at its position.
        let time_base = st.time_base;
        let compare_refs = !r.stream.is_empty();
        let mut start = f.data_offset;
        let mut idx = 0usize;
        while start < data.len() {
            let expect = (data.len() - start).min(f.block_align as usize);
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.time_base, time_base, "{}: pkt {idx} time base", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.size(), expect, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, start as i64, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.data(),
                &data[start..start + expect],
                "{}: pkt {idx} payload",
                f.name
            );
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                expect < f.block_align as usize,
                "{}: pkt {idx} corrupt",
                f.name
            );
            if compare_refs {
                if let Some(rp) = r.packets.get(idx) {
                    assert_eq!(rp.size, expect, "{}: ref pkt {idx} size", f.name);
                    assert_eq!(rp.pos, Some(start as i64), "{}: ref pkt {idx} pos", f.name);
                    assert_eq!(
                        rp.corrupt(),
                        expect < f.block_align as usize,
                        "{}: ref pkt {idx} corrupt",
                        f.name
                    );
                }
            }
            start += expect;
            idx += 1;
        }
        if compare_refs {
            assert_eq!(idx, r.packets.len(), "{}: reference packet count", f.name);
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end error",
            f.name
        );
    }
}

#[test]
fn boa_probe_heuristics() {
    let good = load_hex("tests/boa/boa_ok.boa.hex");
    assert_eq!(BoaDemuxer::new().probe(&good), 50);
    // buf_size < 2096: rejected before any field access.
    assert_eq!(BoaDemuxer::new().probe(&good[..2095]), 0);
    assert_eq!(BoaDemuxer::new().probe(&[]), 0);
}
