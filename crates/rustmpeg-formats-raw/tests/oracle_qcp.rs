//! Differential oracle tests against `FFmpeg` 9.1 for the QCP demuxer
//! (`libavformat/qcp.c`, `ff_qcp_demuxer`).
//!
//! Fixtures are embedded as hex under `tests/qcp/` (crafted from the header
//! logic of qcp.c + RFC 3625; see `tests/qcp/gen_fixtures.py`). The matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_packets -show_streams -show_format`).
//!
//! What the demuxer owns vs. what demux.c adds:
//! * qcp.c never sets packet timestamps or durations: ffprobe's pts/dts/
//!   duration are filled by `compute_pkt_fields()`, so only size/pos/
//!   stream_index (and the CORRUPT flag, which av_get_packet sets on short
//!   reads) are compared.
//! * The `K` flag is added downstream for audio packets; not compared.
//! * qcp.c never calls avpriv_set_pts_info: the stream keeps the default
//!   input time base 1/90000.
//! * Stream `duration_ts`/`bit_rate` come from find_stream_info guesses; the
//!   demuxer leaves `st.duration` at NOPTS (asserted) and only fills
//!   codecpar.bit_rate from the fmt chunk.
//!
//! There is no QCP muxer in FFmpeg 9.1, so the crafted fixtures are the
//! oracle inputs.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_4GV, AV_CODEC_ID_EVRC, AV_CODEC_ID_QCELP, AV_CODEC_ID_SMV, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::QcpDemuxer;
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
    probe: i32,
    header_error: Option<i32>,
    codec_id: i32,
    sample_rate: i32,
    bit_rate: i64,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "qcp_fixed",
        input: "tests/qcp/qcp_fixed.qcp.hex",
        reference: "tests/qcp/qcp_fixed.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_QCELP,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_var",
        input: "tests/qcp/qcp_var.qcp.hex",
        reference: "tests/qcp/qcp_var.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_QCELP,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_vrat",
        input: "tests/qcp/qcp_vrat.qcp.hex",
        reference: "tests/qcp/qcp_vrat.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_QCELP,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_vrat0",
        input: "tests/qcp/qcp_vrat0.qcp.hex",
        reference: "tests/qcp/qcp_vrat0.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_QCELP,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_bad_mode",
        input: "tests/qcp/qcp_bad_mode.qcp.hex",
        reference: "tests/qcp/qcp_bad_mode.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_QCELP,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_small_data",
        input: "tests/qcp/qcp_small_data.qcp.hex",
        reference: "tests/qcp/qcp_small_data.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_QCELP,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_padding",
        input: "tests/qcp/qcp_padding.qcp.hex",
        reference: "tests/qcp/qcp_padding.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_QCELP,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_evrc",
        input: "tests/qcp/qcp_evrc.qcp.hex",
        reference: "tests/qcp/qcp_evrc.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_EVRC,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_smv",
        input: "tests/qcp/qcp_smv.qcp.hex",
        reference: "tests/qcp/qcp_smv.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_SMV,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_4gv",
        input: "tests/qcp/qcp_4gv.qcp.hex",
        reference: "tests/qcp/qcp_4gv.qcp.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_4GV,
        sample_rate: 8000,
        bit_rate: 12200,
    },
    Fixture {
        name: "qcp_unknown_guid",
        input: "tests/qcp/qcp_unknown_guid.qcp.hex",
        reference: "tests/qcp/qcp_unknown_guid.qcp.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        bit_rate: 0,
    },
    Fixture {
        name: "qcp_trunc_fmt",
        input: "tests/qcp/qcp_trunc_fmt.qcp.hex",
        reference: "tests/qcp/qcp_trunc_fmt.qcp.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        bit_rate: 0,
    },
    Fixture {
        name: "qcp_short_guid",
        input: "tests/qcp/qcp_short_guid.qcp.hex",
        reference: "tests/qcp/qcp_short_guid.qcp.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        bit_rate: 0,
    },
    Fixture {
        name: "qcp_empty",
        input: "tests/qcp/qcp_empty.qcp.hex",
        reference: "tests/qcp/qcp_empty.qcp.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        bit_rate: 0,
    },
    Fixture {
        name: "qcp_probe_bad",
        input: "tests/qcp/qcp_probe_bad.qcp.hex",
        reference: "tests/qcp/qcp_probe_bad.qcp.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        bit_rate: 0,
    },
];

#[test]
fn oracle_qcp_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let mut demux = QcpDemuxer::new();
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

        assert_eq!(ctx.format_name, "qcp", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "QCP", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate, f.sample_rate,
            "{}: sample rate",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, 0x4, "{}: channel mask", f.name);
        assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{}: bit rate", f.name);
        assert_eq!(
            st.time_base,
            AVRational::new(1, 90000),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: duration", f.name);

        let r = parse_reference(f.reference);
        assert_eq!(
            ref_get(&r.format, "format_name"),
            Some("qcp"),
            "{}: ffprobe format",
            f.name
        );
        assert_eq!(
            ref_get(&r.format, "format_long_name"),
            Some("QCP"),
            "{}: ffprobe long format",
            f.name
        );
        assert_eq!(
            ref_get(&r.format, "probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ffprobe probe score",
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
            Some("1"),
            "{}: ffprobe channels",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "channel_layout"),
            Some("mono"),
            "{}: ffprobe layout",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "time_base"),
            Some("1/90000"),
            "{}: ffprobe tb",
            f.name
        );

        let mut idx = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
                    let rp = r
                        .packets
                        .get(idx)
                        .unwrap_or_else(|| panic!("{}: extra packet {idx}", f.name));
                    assert_eq!(rp.size, p.size(), "{}: pkt {idx} size", f.name);
                    assert_eq!(rp.pos, Some(p.pos), "{}: pkt {idx} pos", f.name);
                    assert_eq!(
                        p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                        rp.corrupt(),
                        "{}: pkt {idx} corrupt",
                        f.name
                    );
                    idx += 1;
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "{}: end error", f.name);
                    break;
                }
            }
        }
        assert_eq!(idx, r.packets.len(), "{}: packet count", f.name);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);
    }
}
