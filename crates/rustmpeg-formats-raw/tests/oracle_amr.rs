//! Differential oracle tests against `FFmpeg` 9.1 for the AMR container:
//! `libavformat/amr.c` (`ff_amr_demuxer` + `ff_amr_muxer`).
//!
//! Fixtures are embedded as hex under `tests/amr/` (crafted from the header
//! logic of amr.c; see `tests/amr/gen_fixtures.py`). The `*.ffprobe.txt`
//! references are real ffprobe 9.1 output captured with `-fflags noparse`,
//! because `amr.c` sets `need_parsing = AVSTREAM_PARSE_FULL_RAW`: the speech
//! frames are split by the AMR parser in `demux.c`, not by the demuxer, so
//! disabling parsing exposes exactly what `ff_amr_demuxer` produces
//! (1024-byte raw chunks from `ff_raw_read_partial_packet`).
//!
//! What the demuxer owns vs. what demux.c adds:
//! * Packet `pts`/`dts`/`duration` are interpolated by `compute_pkt_fields()`;
//!   the demuxer sets none of them (asserted locally as NOPTS/0).
//! * The `K` flag is added downstream for audio; not compared.
//! * Stream `duration_ts`/`bit_rate` are N/A with noparse; the demuxer leaves
//!   `st.duration` and `codecpar.bit_rate` unset (asserted).
//!
//! The system `amr` muxer exists, so the mux side is checked byte-identical:
//! `tests/amr/gen_fixtures.py` remuxes the crafted streams with
//! `ffmpeg -c copy -f amr` (verified identical to the input) and stores the
//! muxer output as `*.mux.ref.hex`; our `AmrMuxer` must reproduce it exactly.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AMR_NB, AV_CODEC_ID_AMR_WB, AV_CODEC_ID_PCM_S16LE, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{AmrDemuxer, AmrMuxer};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational};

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
    stream_index: i32,
    size: usize,
    pos: Option<i64>,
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
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" if v != "N/A" => pkt.pos = v.parse().ok(),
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
    /// Expected `read_header` result (None = success).
    header_error: Option<i32>,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    /// ffprobe's channel count when the decoder opened by find_stream_info
    /// rewrites codecpar (AMR-WB decoder forces mono), else None = channels.
    ref_channels: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "amr_nb",
        input: "tests/amr/amr_nb.amr.hex",
        reference: "tests/amr/amr_nb.amr.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_AMR_NB,
        codec_tag: u32::from_le_bytes(*b"samr"),
        sample_rate: 8000,
        channels: 1,
        layout_mask: 0x4,
        ref_channels: None,
    },
    Fixture {
        name: "amr_wb",
        input: "tests/amr/amr_wb.amr.hex",
        reference: "tests/amr/amr_wb.amr.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_AMR_WB,
        codec_tag: u32::from_le_bytes(*b"sawb"),
        sample_rate: 16000,
        channels: 1,
        layout_mask: 0x4,
        ref_channels: None,
    },
    Fixture {
        name: "amr_mc",
        input: "tests/amr/amr_mc.amr.hex",
        reference: "tests/amr/amr_mc.amr.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_AMR_NB,
        codec_tag: u32::from_le_bytes(*b"samr"),
        sample_rate: 8000,
        channels: 2,
        layout_mask: 0,
        ref_channels: None,
    },
    Fixture {
        name: "amr_wb_mc",
        input: "tests/amr/amr_wb_mc.amr.hex",
        reference: "tests/amr/amr_wb_mc.amr.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_AMR_WB,
        codec_tag: u32::from_le_bytes(*b"sawb"),
        sample_rate: 16000,
        channels: 3,
        layout_mask: 0,
        ref_channels: Some(1),
    },
    Fixture {
        name: "amr_hdr_only",
        input: "tests/amr/amr_hdr_only.amr.hex",
        reference: "tests/amr/amr_hdr_only.amr.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_AMR_NB,
        codec_tag: u32::from_le_bytes(*b"samr"),
        sample_rate: 8000,
        channels: 1,
        layout_mask: 0x4,
        ref_channels: None,
    },
    Fixture {
        name: "amr_wb_hdr_only",
        input: "tests/amr/amr_wb_hdr_only.amr.hex",
        reference: "tests/amr/amr_wb_hdr_only.amr.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_AMR_WB,
        codec_tag: u32::from_le_bytes(*b"sawb"),
        sample_rate: 16000,
        channels: 1,
        layout_mask: 0x4,
        ref_channels: None,
    },
    Fixture {
        name: "amr_ch0",
        input: "tests/amr/amr_ch0.amr.hex",
        reference: "tests/amr/amr_ch0.amr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        layout_mask: 0,
        ref_channels: None,
    },
    Fixture {
        name: "amr_neg_ch",
        input: "tests/amr/amr_neg_ch.amr.hex",
        reference: "tests/amr/amr_neg_ch.amr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        layout_mask: 0,
        ref_channels: None,
    },
    Fixture {
        name: "amr_mc_hdr_only",
        input: "tests/amr/amr_mc_hdr_only.amr.hex",
        reference: "tests/amr/amr_mc_hdr_only.amr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        layout_mask: 0,
        ref_channels: None,
    },
    Fixture {
        name: "amr_bad",
        input: "tests/amr/amr_bad.amr.hex",
        reference: "tests/amr/amr_bad.amr.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        layout_mask: 0,
        ref_channels: None,
    },
    Fixture {
        name: "amr_short",
        input: "tests/amr/amr_short.amr.hex",
        reference: "tests/amr/amr_short.amr.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        layout_mask: 0,
        ref_channels: None,
    },
];

#[test]
fn oracle_amr_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let mut demux = AmrDemuxer::new();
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

        assert_eq!(ctx.format_name, "amr", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "3GPP AMR", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{}: codec tag", f.name);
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
        assert_eq!(
            st.time_base,
            AVRational::new(1, f.sample_rate),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: duration", f.name);
        assert_eq!(st.codecpar.bit_rate, 0, "{}: bit rate", f.name);

        let r = parse_reference(f.reference);
        assert_eq!(
            ref_get(&r.format, "format_name"),
            Some("amr"),
            "{}: ffprobe format",
            f.name
        );
        assert_eq!(
            ref_get(&r.format, "format_long_name"),
            Some("3GPP AMR"),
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
            ref_get(&r.stream, "codec_tag"),
            Some(format!("0x{:08x}", f.codec_tag).as_str()),
            "{}: ffprobe codec tag",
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
            Some(f.ref_channels.unwrap_or(f.channels).to_string().as_str()),
            "{}: ffprobe channels",
            f.name
        );
        assert_eq!(
            ref_get(&r.stream, "time_base"),
            Some(format!("1/{}", f.sample_rate).as_str()),
            "{}: ffprobe tb",
            f.name
        );

        let time_base = st.time_base;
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
                    assert_eq!(rp.stream_index, 0, "{}: ref pkt {idx} stream", f.name);
                    assert_eq!(rp.size, p.size(), "{}: pkt {idx} size", f.name);
                    assert_eq!(rp.pos, Some(p.pos), "{}: pkt {idx} pos", f.name);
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

// ---------------------------------------------------------------------------
// Muxer (byte-identical against the system amr muxer)
// ---------------------------------------------------------------------------

/// TOC-inclusive AMR frame sizes (ff_amr_frame_size), used only to split the
/// fixture into the packets the parser would hand to the muxer.
const NB_SIZES: [usize; 9] = [13, 14, 16, 18, 20, 21, 27, 32, 6];
const WB_SIZES: [usize; 10] = [18, 24, 33, 37, 41, 47, 51, 59, 61, 6];

fn split_frames(data: &[u8], header_len: usize, sizes: &[usize]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut off = header_len;
    while off < data.len() {
        let toc = data[off];
        let mode = usize::from((toc >> 3) & 0x0F);
        let size = *sizes.get(mode).unwrap_or_else(|| panic!("bad mode {mode}"));
        assert!(size > 0 && off + size <= data.len(), "truncated frame");
        frames.push(data[off..off + size].to_vec());
        off += size;
    }
    frames
}

fn mux_roundtrip(input: &str, reference: &str, header_len: usize, sizes: &[usize], codec_id: i32) {
    let data = load_hex(input);
    let expected = load_hex(reference);
    // The system muxer reference is the input itself (remux is stable).
    assert_eq!(expected, data, "{input}: reference is not the input file");

    let frames = split_frames(&data, header_len, sizes);
    let mut ctx = AVFormatContext::new("out.amr");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = codec_id;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.sample_rate = if codec_id == AV_CODEC_ID_AMR_WB { 16000 } else { 8000 };
    }
    let mut mux = AmrMuxer::new();
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    for frame in &frames {
        let pkt = AVPacket::new(frame);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), expected, "{input}: mux output");
}

#[test]
fn oracle_amr_mux() {
    mux_roundtrip(
        "tests/amr/amr_nb.amr.hex",
        "tests/amr/amr_nb.mux.ref.hex",
        6,
        &NB_SIZES,
        AV_CODEC_ID_AMR_NB,
    );
    mux_roundtrip(
        "tests/amr/amr_wb.amr.hex",
        "tests/amr/amr_wb.mux.ref.hex",
        9,
        &WB_SIZES,
        AV_CODEC_ID_AMR_WB,
    );

    // Unsupported codec: amr_write_header returns -1.
    let mut ctx = AVFormatContext::new("x");
    ctx.new_stream().codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
    let mut mux = AmrMuxer::new();
    let mut io = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -1);
    assert_eq!(io.as_bytes(), b"");
}
