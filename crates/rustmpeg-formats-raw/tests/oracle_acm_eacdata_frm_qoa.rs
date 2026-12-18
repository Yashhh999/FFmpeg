//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for small
//! demuxers ported from release/9.1: Interplay ACM (`acm.c`), Electronic Arts
//! cdata (`eacdata.c`), Megalux Frame (`frmdec.c`) and QOA (`qoadec.c`).
//!
//! Fixture bytes are embedded as hex under `tests/acm`, `tests/eacdata`,
//! `tests/frm` and `tests/qoa`; the matching `*.ffprobe.txt` files are real
//! ffprobe 9.1 output captured at dev time (`ffprobe -show_format
//! -show_streams -show_packets -show_data`, with `-f <fmt>` only where the
//! probe score is 0 by design), so payload hexdumps and `[rc=]` are included.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ffprobe packet `pts`/`dts`/`duration` are interpolated by
//!   `compute_pkt_fields()` unless the demuxer sets them. EA cdata sets `pts`
//!   (a packet counter), QOA sets `duration`; ACM, FRM and the other QOA
//!   fields are left to demux.c. Only demuxer-owned packet fields are
//!   compared, the rest are asserted to stay at their packet defaults.
//! * The `K` flag shown by ffprobe is added by demux.c for intra-only
//!   audio/video codecs, not by these demuxers.
//! * Stream `start_pts`, `duration_ts`, `bit_rate`, `time_base` (FRM) and the
//!   EA cdata packet durations are partly deduced by
//!   `avformat_find_stream_info`; only header-owned values are compared.
//! * When a demuxer packet read fails mid-stream, `av_read_frame` turns the
//!   error into EOF for ffprobe (QOA short/size-4 fixtures show `rc=0`); the
//!   local drain loop observes the real demuxer error and asserts it.
//!
//! None of these formats has a muxer in `FFmpeg` 9.1, so all fixtures are
//! crafted from the C header logic; the ffprobe references are the oracle.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_EA_XAS, AV_CODEC_ID_INTERPLAY_ACM, AV_CODEC_ID_QOA, AV_CODEC_ID_RAWVIDEO,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{AcmDemuxer, EacdataDemuxer, FrmDemuxer, QoaDemuxer};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGRA, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB555};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag,
};

/// `AV_PIX_FMT_RGB0` / `AV_PIX_FMT_BGR0` (pixfmt.h; not re-exported).
const AV_PIX_FMT_RGB0: i32 = 119;
const AV_PIX_FMT_BGR0: i32 = 121;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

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
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    /// Payload from ffprobe `-show_data` hexdumps.
    data: Vec<u8>,
}

impl RefPacket {
    fn key(&self) -> bool {
        self.flags.contains('K')
    }

    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: Option<i32>,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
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
    let mut stream: Vec<(String, String)> = Vec::new();
    let mut in_data = false;
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
                in_data = false;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => {
                r.format.clear();
                mode = Mode::Format;
            }
            "[/FORMAT]" => mode = Mode::None,
            _ => {
                if let Some(rc) = line.strip_prefix("[rc=").and_then(|s| s.strip_suffix(']')) {
                    r.rc = Some(rc.parse().unwrap());
                } else if line == "data=" {
                    in_data = true;
                } else if in_data {
                    // ffprobe -show_data hexdump: "00000000: 0000 0010  ......"
                    let parsed = line.split_once(": ").and_then(|(offset, rest)| {
                        if offset.len() == 8 && offset.chars().all(|c| c.is_ascii_hexdigit()) {
                            let hex = rest.split("  ").next().unwrap_or("").replace(' ', "");
                            let mut bytes = Vec::new();
                            for i in (0..hex.len()).step_by(2) {
                                bytes.push(u8::from_str_radix(&hex[i..i + 2], 16).unwrap());
                            }
                            Some(bytes)
                        } else {
                            None
                        }
                    });
                    if let Some(bytes) = parsed {
                        pkt.data.extend_from_slice(&bytes);
                    } else {
                        in_data = false;
                    }
                } else if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn time_base(&self, idx: usize) -> AVRational {
        let tb = self.stream_field(idx, "time_base").unwrap();
        let (n, d) = tb.split_once('/').unwrap();
        AVRational::new(n.parse().unwrap(), d.parse().unwrap())
    }
}

fn assert_probe_score(label: &str, r: &Reference, probe: i32) {
    if let Some(score) = r.format_field("probe_score") {
        assert_eq!(score.parse::<i32>().unwrap(), probe, "{label}: probe score");
    }
}

/// Drain a demuxer: packets until the first error.
fn drain(
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> (Vec<AVPacket>, i32) {
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    (packets, end)
}

/// Fields every demuxer in this file leaves at the packet default.
fn assert_packet_defaults(label: &str, idx: usize, p: &AVPacket) {
    assert_eq!(
        p.pts, AV_NOPTS_VALUE,
        "{label}: pkt {idx} pts left to demux.c"
    );
    assert_eq!(
        p.dts, AV_NOPTS_VALUE,
        "{label}: pkt {idx} dts left to demux.c"
    );
    assert_eq!(
        p.time_base,
        AVRational::new(0, 1),
        "{label}: pkt {idx} time base"
    );
    // demux.c adds KEY for intra-only codecs.
    assert_eq!(
        p.flags & pkt_flag::KEY,
        0,
        "{label}: pkt {idx} key left to demux.c"
    );
}

/// Fields shared by every reference packet: stream, size, position, payload.
fn assert_packet_common(label: &str, idx: usize, p: &AVPacket, rp: &RefPacket) {
    assert_eq!(p.stream_index, rp.stream_index, "{label}: pkt {idx} stream");
    assert_eq!(p.size(), rp.size, "{label}: pkt {idx} size");
    assert_eq!(Some(p.pos), rp.pos, "{label}: pkt {idx} pos");
    assert_eq!(p.data(), rp.data, "{label}: pkt {idx} payload");
    // ffprobe's KEY flag is added by demux.c for these intra-only codecs.
    assert!(rp.key(), "{label}: pkt {idx} ffprobe key flag");
}

// ---------------------------------------------------------------------------
// ACM
// ---------------------------------------------------------------------------

struct AcmFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const ACM_FIXTURES: &[AcmFixture] = &[
    AcmFixture {
        name: "acm_basic",
        input: "tests/acm/acm_basic.acm.hex",
        reference: "tests/acm/acm_basic.acm.ffprobe.txt",
        probe: 66,
        header_error: None,
    },
    AcmFixture {
        name: "acm_exact",
        input: "tests/acm/acm_exact.acm.hex",
        reference: "tests/acm/acm_exact.acm.ffprobe.txt",
        probe: 66,
        header_error: None,
    },
    AcmFixture {
        name: "acm_odd",
        input: "tests/acm/acm_odd.acm.hex",
        reference: "tests/acm/acm_odd.acm.ffprobe.txt",
        probe: 66,
        header_error: None,
    },
    AcmFixture {
        name: "acm_hdr_only",
        input: "tests/acm/acm_hdr_only.acm.hex",
        reference: "tests/acm/acm_hdr_only.acm.ffprobe.txt",
        probe: 66,
        header_error: None,
    },
    AcmFixture {
        name: "acm_chan0",
        input: "tests/acm/acm_chan0.acm.hex",
        reference: "tests/acm/acm_chan0.acm.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    AcmFixture {
        name: "acm_rate0",
        input: "tests/acm/acm_rate0.acm.hex",
        reference: "tests/acm/acm_rate0.acm.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    AcmFixture {
        name: "acm_short",
        input: "tests/acm/acm_short.acm.hex",
        reference: "tests/acm/acm_short.acm.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
    },
];

#[test]
fn oracle_acm_demux() {
    for f in ACM_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = AcmDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_probe_score(f.name, &r, f.probe);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        assert_eq!(ctx.format_name, "acm", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: long name",
            f.name
        );
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_INTERPLAY_ACM,
            "{}: codec",
            f.name
        );
        assert_eq!(
            st.codecpar.sample_rate,
            r.stream_field_i64(0, "sample_rate").unwrap() as i32,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels,
            r.stream_field_i64(0, "channels").unwrap() as i32,
            "{}: channels",
            f.name
        );
        // The C header only stores the count; ffprobe prints "unknown".
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: layout mask", f.name);
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(
            st.duration,
            r.stream_field_i64(0, "duration_ts").unwrap(),
            "{}: duration",
            f.name
        );
        assert_eq!(
            st.codecpar.extradata.len(),
            r.stream_field_i64(0, "extradata_size").unwrap() as usize,
            "{}: extradata size",
            f.name
        );
        assert_eq!(st.codecpar.block_align, 0, "{}: block align", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 0, "{}: bits", f.name);

        let (packets, end) = drain(&mut demux, &mut ctx, &mut io);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_packet_common(f.name, idx, p, rp);
            assert_packet_defaults(f.name, idx, p);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(rp.pts, None, "{}: pkt {idx} ffprobe pts", f.name);
            assert_eq!(rp.duration, None, "{}: pkt {idx} ffprobe duration", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt",
                f.name
            );
        }
        assert_eq!(end, AVERROR_EOF, "{}: end", f.name);
    }
}

// ---------------------------------------------------------------------------
// EA cdata
// ---------------------------------------------------------------------------

struct EacdataFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Expected `ch_layout.mask` (0 = upstream order UNSPEC).
    mask: u64,
    /// Expected ffprobe `channel_layout` text.
    layout: &'static str,
}

const EACDATA_FIXTURES: &[EacdataFixture] = &[
    EacdataFixture {
        name: "eacdata_stereo",
        input: "tests/eacdata/eacdata_stereo.cdata.hex",
        reference: "tests/eacdata/eacdata_stereo.cdata.ffprobe.txt",
        probe: 12,
        header_error: None,
        mask: 0,
        layout: "unknown",
    },
    EacdataFixture {
        name: "eacdata_mono",
        input: "tests/eacdata/eacdata_mono.cdata.hex",
        reference: "tests/eacdata/eacdata_mono.cdata.ffprobe.txt",
        probe: 12,
        header_error: None,
        mask: 0,
        layout: "unknown",
    },
    EacdataFixture {
        name: "eacdata_quad",
        input: "tests/eacdata/eacdata_quad.cdata.hex",
        reference: "tests/eacdata/eacdata_quad.cdata.ffprobe.txt",
        probe: 12,
        header_error: None,
        mask: 0x33,
        layout: "quad",
    },
    EacdataFixture {
        name: "eacdata_51",
        input: "tests/eacdata/eacdata_51.cdata.hex",
        reference: "tests/eacdata/eacdata_51.cdata.ffprobe.txt",
        probe: 12,
        header_error: None,
        mask: 0x3F,
        layout: "5.1",
    },
    EacdataFixture {
        name: "eacdata_bad_tag",
        input: "tests/eacdata/eacdata_bad_tag.cdata.hex",
        reference: "tests/eacdata/eacdata_bad_tag.cdata.ffprobe.txt",
        probe: 0,
        header_error: Some(-1),
        mask: 0,
        layout: "",
    },
];

#[test]
fn oracle_eacdata_demux() {
    for f in EACDATA_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = EacdataDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_probe_score(f.name, &r, f.probe);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        assert_eq!(ctx.format_name, "ea_cdata", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: long name",
            f.name
        );
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_EA_XAS,
            "{}: codec",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate,
            r.stream_field_i64(0, "sample_rate").unwrap() as i32,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels,
            r.stream_field_i64(0, "channels").unwrap() as i32,
            "{}: channels",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.mask, f.mask,
            "{}: layout mask",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "channel_layout").unwrap(),
            f.layout,
            "{}: ffprobe layout",
            f.name
        );
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        // start_pts is deduced by find_stream_info from the first packet pts.
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: duration", f.name);

        let (packets, end) = drain(&mut demux, &mut ctx, &mut io);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_packet_common(f.name, idx, p, rp);
            // pts is the demuxer's audio packet counter.
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            // demux.c derives dts from pts and duration from the decoder.
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(
                p.time_base,
                AVRational::new(0, 1),
                "{}: pkt {idx} time base",
                f.name
            );
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt",
                f.name
            );
        }
        assert_eq!(end, AVERROR_EOF, "{}: end", f.name);
    }
}

// ---------------------------------------------------------------------------
// FRM
// ---------------------------------------------------------------------------

struct FrmFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    pix_fmt: i32,
}

const FRM_FIXTURES: &[FrmFixture] = &[
    FrmFixture {
        name: "frm_rgb0",
        input: "tests/frm/frm_rgb0.frm.hex",
        reference: "tests/frm/frm_rgb0.frm.ffprobe.txt",
        probe: 25,
        header_error: None,
        pix_fmt: AV_PIX_FMT_RGB0,
    },
    FrmFixture {
        name: "frm_rgb24",
        input: "tests/frm/frm_rgb24.frm.hex",
        reference: "tests/frm/frm_rgb24.frm.ffprobe.txt",
        probe: 25,
        header_error: None,
        pix_fmt: AV_PIX_FMT_RGB24,
    },
    FrmFixture {
        name: "frm_bgr0",
        input: "tests/frm/frm_bgr0.frm.hex",
        reference: "tests/frm/frm_bgr0.frm.ffprobe.txt",
        probe: 25,
        header_error: None,
        pix_fmt: AV_PIX_FMT_BGR0,
    },
    FrmFixture {
        name: "frm_bgra",
        input: "tests/frm/frm_bgra.frm.hex",
        reference: "tests/frm/frm_bgra.frm.ffprobe.txt",
        probe: 25,
        header_error: None,
        pix_fmt: AV_PIX_FMT_BGRA,
    },
    FrmFixture {
        name: "frm_bad_idx0",
        input: "tests/frm/frm_bad_idx0.frm.hex",
        reference: "tests/frm/frm_bad_idx0.frm.ffprobe.txt",
        probe: 25,
        header_error: Some(AVERROR_INVALIDDATA),
        pix_fmt: 0,
    },
    FrmFixture {
        name: "frm_bad_idx6",
        input: "tests/frm/frm_bad_idx6.frm.hex",
        reference: "tests/frm/frm_bad_idx6.frm.ffprobe.txt",
        probe: 25,
        header_error: Some(AVERROR_INVALIDDATA),
        pix_fmt: 0,
    },
    FrmFixture {
        name: "frm_trunc",
        input: "tests/frm/frm_trunc.frm.hex",
        reference: "tests/frm/frm_trunc.frm.ffprobe.txt",
        probe: 25,
        header_error: None,
        pix_fmt: AV_PIX_FMT_RGB24,
    },
    FrmFixture {
        name: "frm_tail",
        input: "tests/frm/frm_tail.frm.hex",
        reference: "tests/frm/frm_tail.frm.ffprobe.txt",
        probe: 25,
        header_error: None,
        pix_fmt: AV_PIX_FMT_RGB24,
    },
];

fn pix_fmt_name(id: i32) -> &'static str {
    match id {
        AV_PIX_FMT_RGB555 => "rgb555",
        AV_PIX_FMT_RGB0 => "rgb0",
        AV_PIX_FMT_RGB24 => "rgb24",
        AV_PIX_FMT_BGR0 => "bgr0",
        AV_PIX_FMT_BGRA => "bgra",
        _ => "?",
    }
}

#[test]
fn oracle_frm_demux() {
    for f in FRM_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = FrmDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_probe_score(f.name, &r, f.probe);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        assert_eq!(ctx.format_name, "frm", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: long name",
            f.name
        );
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO,
            "{}: codec",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.format, f.pix_fmt, "{}: pix fmt", f.name);
        assert_eq!(
            pix_fmt_name(st.codecpar.format),
            r.stream_field(0, "pix_fmt").unwrap(),
            "{}: ffprobe pix fmt",
            f.name
        );
        assert_eq!(
            st.codecpar.width,
            r.stream_field_i64(0, "width").unwrap() as i32,
            "{}: width",
            f.name
        );
        assert_eq!(
            st.codecpar.height,
            r.stream_field_i64(0, "height").unwrap() as i32,
            "{}: height",
            f.name
        );
        // The demuxer never calls avpriv_set_pts_info; find_stream_info
        // deduces 1/90000 for video.
        assert_eq!(st.time_base, AVRational::new(0, 1), "{}: time base", f.name);
        assert_eq!(
            r.time_base(0),
            AVRational::new(1, 90000),
            "{}: ffprobe time base",
            f.name
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);

        let (packets, end) = drain(&mut demux, &mut ctx, &mut io);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        assert_eq!(
            packets.len(),
            1,
            "{}: the count guard stops after one packet",
            f.name
        );
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_packet_common(f.name, idx, p, rp);
            assert_packet_defaults(f.name, idx, p);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(rp.pts, None, "{}: pkt {idx} ffprobe pts", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt",
                f.name
            );
        }
        assert_eq!(end, AVERROR_EOF, "{}: end", f.name);
    }
}

// ---------------------------------------------------------------------------
// QOA
// ---------------------------------------------------------------------------

struct QoaFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Demuxer-owned end error observed by the drain loop (ffprobe hides a
    /// mid-stream packet read error behind EOF, hence the note in the module
    /// docs).
    end: i32,
}

const QOA_FIXTURES: &[QoaFixture] = &[
    QoaFixture {
        name: "qoa_basic",
        input: "tests/qoa/qoa_basic.qoa.hex",
        reference: "tests/qoa/qoa_basic.qoa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    QoaFixture {
        name: "qoa_mono",
        input: "tests/qoa/qoa_mono.qoa.hex",
        reference: "tests/qoa/qoa_mono.qoa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    QoaFixture {
        name: "qoa_short",
        input: "tests/qoa/qoa_short.qoa.hex",
        reference: "tests/qoa/qoa_short.qoa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    QoaFixture {
        name: "qoa_size4",
        input: "tests/qoa/qoa_size4.qoa.hex",
        reference: "tests/qoa/qoa_size4.qoa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EINVAL,
    },
    QoaFixture {
        name: "qoa_trailing",
        input: "tests/qoa/qoa_trailing.qoa.hex",
        reference: "tests/qoa/qoa_trailing.qoa.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    QoaFixture {
        name: "qoa_chan0",
        input: "tests/qoa/qoa_chan0.qoa.hex",
        reference: "tests/qoa/qoa_chan0.qoa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_INVALIDDATA,
    },
    QoaFixture {
        name: "qoa_rate0",
        input: "tests/qoa/qoa_rate0.qoa.hex",
        reference: "tests/qoa/qoa_rate0.qoa.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_INVALIDDATA,
    },
    QoaFixture {
        name: "qoa_samples0",
        input: "tests/qoa/qoa_samples0.qoa.hex",
        reference: "tests/qoa/qoa_samples0.qoa.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_qoa_demux() {
    for f in QOA_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = QoaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_probe_score(f.name, &r, f.probe);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, Some(1), "{}: ffprobe must have failed too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        assert_eq!(ctx.format_name, "qoa", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            r.format_field("format_long_name").unwrap(),
            "{}: long name",
            f.name
        );
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: type",
            f.name
        );
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_QOA, "{}: codec", f.name);
        assert_eq!(
            st.codecpar.ch_layout.nb_channels,
            r.stream_field_i64(0, "channels").unwrap() as i32,
            "{}: channels",
            f.name
        );
        assert_eq!(
            st.codecpar.sample_rate,
            r.stream_field_i64(0, "sample_rate").unwrap() as i32,
            "{}: sample rate",
            f.name
        );
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(
            st.duration,
            r.stream_field_i64(0, "duration_ts").unwrap(),
            "{}: duration",
            f.name
        );

        let (packets, end) = drain(&mut demux, &mut ctx, &mut io);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_packet_common(f.name, idx, p, rp);
            // duration is demuxer-owned for QOA.
            assert_eq!(
                Some(p.duration),
                rp.duration,
                "{}: pkt {idx} duration",
                f.name
            );
            // pts/dts are interpolated by demux.c from the packet duration.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key", f.name);
        }
        assert_eq!(end, f.end, "{}: end", f.name);
        // A demuxer read error is turned into EOF by av_read_frame, so the
        // ffprobe capture still exits 0 for the QOA short/size-4 fixtures.
        if f.end != AVERROR_EOF {
            assert_eq!(r.rc, Some(0), "{}: ffprobe swallows the read error", f.name);
        }
    }
}
