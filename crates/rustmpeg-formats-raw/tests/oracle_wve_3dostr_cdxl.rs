//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers newly ported from release/9.1 into this crate:
//! WVE (`wvedec.c`), 3DO STR (`3dostr.c`) and CDXL (`cdxl.c`).
//!
//! Fixture bytes are embedded as hex under `tests/wve/`, `tests/3dostr/` and
//! `tests/cdxl/`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time (`ffprobe -show_format -show_streams
//! -show_packets -show_data_hash md5`, add `-f <fmt>` when the crafted file
//! does not probe). Every fixture is demuxed by the Rust port and compared
//! field by field against that reference: container name, stream fields the
//! demuxer owns, and the packet list (stream, size, pos, duration, flags,
//! payload MD5).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * `pts`/`dts` (and WVE packet `duration`) are interpolated by
//!   `compute_pkt_fields()`; the demuxers do not set them, so the tests assert
//!   they stay at the AVPacket defaults and only compare fields the demuxer
//!   sets.
//! * `AV_PKT_FLAG_KEY` is added by demux.c for intra-only codecs; only CDXL's
//!   video packet is flagged KEY by the demuxer itself.
//! * Stream `bit_rate`, `sample_fmt`, `bits_per_sample` for codecs without an
//!   `av_get_bits_per_sample` table entry, `r_frame_rate` and `avg_frame_rate`
//!   are filled by `avformat_find_stream_info`, not by these demuxers.
//! * No WVE, 3DO STR or CDXL muxer exists in FFmpeg 9.1, so there is no
//!   byte-exact mux replay to check; the fixtures are crafted from the C
//!   header logic.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_CDXL, AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_S8_PLANAR, AV_CODEC_ID_SDX2_DPCM,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{CdxlDemuxer, ThreeDoStrDemuxer, WveDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, pkt_flag,
};

// ---------------------------------------------------------------------------
// Fixture loading
// ---------------------------------------------------------------------------

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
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
    data_hash: Option<String>,
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }

    fn key(&self) -> bool {
        self.flags.contains('K')
    }
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_rational(v: &str) -> AVRational {
    let (n, d) = v.split_once('/').unwrap_or_else(|| panic!("rational {v}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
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
        Stderr,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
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
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" => mode = Mode::None,
            "[stderr]" => mode = Mode::Stderr,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            "data_hash" => {
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string)
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        _ => {}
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

    fn stream_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn stream_rational(&self, idx: usize, key: &str) -> AVRational {
        parse_rational(self.stream_field(idx, key).unwrap())
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Shared demux driver
// ---------------------------------------------------------------------------

fn demux_all(
    label: &str,
    demux: &mut dyn InputFormat,
    data: &[u8],
) -> (AVFormatContext, Vec<rustmpeg_util::AVPacket>, i32) {
    let mut ctx = AVFormatContext::new(label);
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{label}: header error {e}"));
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    (ctx, packets, end)
}

fn compare_format(label: &str, r: &Reference, ctx: &AVFormatContext, name: &str, long: &str) {
    assert_eq!(ctx.format_name, name, "{label}: format name");
    assert_eq!(ctx.format_long_name, long, "{label}: long name");
    assert_eq!(r.format_field("format_name"), Some(name), "{label}: ref format name");
    assert_eq!(
        r.format_field("format_long_name"),
        Some(long),
        "{label}: ref long name"
    );
}

fn compare_probe(label: &str, r: &Reference, forced: bool, probe: i32) {
    if !forced {
        let want = probe.to_string();
        assert_eq!(
            r.format_field("probe_score"),
            Some(want.as_str()),
            "{label}: probe score"
        );
    }
}

fn compare_payload(label: &str, idx: usize, p: &rustmpeg_util::AVPacket, rp: &RefPacket) {
    if let Some(hash) = &rp.data_hash {
        assert_eq!(md5_hex(p.data()), *hash, "{label}: pkt {idx} md5");
    }
}

// ---------------------------------------------------------------------------
// WVE (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct WveFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// Reference was captured with `-f wve` (probe_score not meaningful).
    forced: bool,
}

const WVE_FIXTURES: &[WveFixture] = &[
    WveFixture { name: "wve_basic", input: "tests/wve/wve_basic.wve.hex", reference: "tests/wve/wve_basic.wve.ffprobe.txt", probe: 100, forced: false },
    WveFixture { name: "wve_odd", input: "tests/wve/wve_odd.wve.hex", reference: "tests/wve/wve_odd.wve.ffprobe.txt", probe: 100, forced: false },
    WveFixture { name: "wve_no_payload", input: "tests/wve/wve_no_payload.wve.hex", reference: "tests/wve/wve_no_payload.wve.ffprobe.txt", probe: 100, forced: false },
    WveFixture { name: "wve_bad_tail", input: "tests/wve/wve_bad_tail.wve.hex", reference: "tests/wve/wve_bad_tail.wve.ffprobe.txt", probe: 0, forced: true },
    WveFixture { name: "wve_tiny_payload", input: "tests/wve/wve_tiny_payload.wve.hex", reference: "tests/wve/wve_tiny_payload.wve.ffprobe.txt", probe: 100, forced: false },
];

#[test]
fn oracle_wve_demux() {
    for f in WVE_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = WveDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let (ctx, packets, end) = demux_all(f.name, &mut demux, &data);
        assert_eq!(end, AVERROR_EOF, "{}: end of stream", f.name);
        compare_format(f.name, &r, &ctx, "wve", "Psion 3 audio");
        compare_probe(f.name, &r, f.forced, f.probe);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("audio"), "{}: ref codec type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_ALAW, "{}: codec id", f.name);
        assert_eq!(r.stream_field(0, "codec_name"), Some("pcm_alaw"), "{}: ref codec name", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.sample_rate, 8000, "{}: sample rate", f.name);
        assert_eq!(r.stream_i64(0, "sample_rate"), Some(8000), "{}: ref sample rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: channels", f.name);
        assert_eq!(r.stream_i64(0, "channels"), Some(1), "{}: ref channels", f.name);
        // wvedec.c assigns nb_channels directly; the mask stays 0.
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(r.stream_field(0, "channel_layout"), Some("unknown"), "{}: ref channel layout", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 8, "{}: bits per coded sample", f.name);
        assert_eq!(r.stream_i64(0, "bits_per_sample"), Some(8), "{}: ref bits per sample", f.name);
        assert_eq!(st.codecpar.block_align, 1, "{}: block align", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 8000), "{}: time base", f.name);
        assert_eq!(r.stream_rational(0, "time_base"), st.time_base, "{}: ref time base", f.name);
        assert_eq!(st.duration, r.stream_i64(0, "duration_ts").unwrap_or(AV_NOPTS_VALUE), "{}: stream duration", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time untouched", f.name);
        assert_eq!(r.stream_i64(0, "start_pts"), None, "{}: ref start pts N/A", f.name);

        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            // ff_pcm_read_packet clears CORRUPT after av_get_packet.
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            assert_eq!(p.flags & pkt_flag::CORRUPT, 0, "{}: pkt {idx} corrupt", f.name);
            // KEY is added by demux.c (intra-only codec), not the demuxer.
            assert!(rp.key(), "{}: pkt {idx} ref key", f.name);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }

    // ff_pcm_read_seek: pos = rescale_rnd(ts * byte_rate, tb.num,
    // tb.den * block_align, UP) * block_align + data_offset. Here
    // byte_rate = block_align * 8000 and the time base is 1/8000, so the byte
    // position equals the timestamp, plus the 32-byte data offset.
    let data = load_hex("tests/wve/wve_basic.wve.hex");
    let mut demux = WveDemuxer::new();
    let mut ctx = AVFormatContext::new("seek");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_seek(&mut ctx, &mut io, 100, false).unwrap();
    assert_eq!(io.avio_tell(), 32 + 100, "seek to ts 100");
    demux.read_seek(&mut ctx, &mut io, -5, false).unwrap();
    assert_eq!(io.avio_tell(), 32, "negative ts clamps to 0");
    demux.read_seek(&mut ctx, &mut io, 1600, true).unwrap();
    assert_eq!(io.avio_tell(), 32 + 1600, "seek ignores the byte flag");
}

// ---------------------------------------------------------------------------
// 3DO STR (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct StrFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
}

const STR_FIXTURES: &[StrFixture] = &[
    StrFixture { name: "tdostr_basic", input: "tests/3dostr/tdostr_basic.str.hex", reference: "tests/3dostr/tdostr_basic.str.ffprobe.txt", probe: 100, forced: false, header_error: None, end: AVERROR_EOF },
    StrFixture { name: "tdostr_ctrl20", input: "tests/3dostr/tdostr_ctrl20.str.hex", reference: "tests/3dostr/tdostr_ctrl20.str.ffprobe.txt", probe: 100, forced: false, header_error: None, end: AVERROR_EOF },
    StrFixture { name: "tdostr_ctrl3", input: "tests/3dostr/tdostr_ctrl3.str.hex", reference: "tests/3dostr/tdostr_ctrl3.str.ffprobe.txt", probe: 100, forced: false, header_error: None, end: AVERROR_EOF },
    StrFixture { name: "tdostr_no_ctrl", input: "tests/3dostr/tdostr_no_ctrl.str.hex", reference: "tests/3dostr/tdostr_no_ctrl.str.ffprobe.txt", probe: 100, forced: false, header_error: None, end: AVERROR_EOF },
    StrFixture { name: "tdostr_shdr_ctrl", input: "tests/3dostr/tdostr_shdr_ctrl.str.hex", reference: "tests/3dostr/tdostr_shdr_ctrl.str.ffprobe.txt", probe: 100, forced: false, header_error: None, end: AVERROR_EOF },
    StrFixture { name: "tdostr_bad_codec", input: "tests/3dostr/tdostr_bad_codec.str.hex", reference: "tests/3dostr/tdostr_bad_codec.str.ffprobe.txt", probe: 0, forced: true, header_error: Some(AVERROR_PATCHWELCOME), end: 0 },
    StrFixture { name: "tdostr_bad_ssmp", input: "tests/3dostr/tdostr_bad_ssmp.str.hex", reference: "tests/3dostr/tdostr_bad_ssmp.str.ffprobe.txt", probe: 100, forced: true, header_error: None, end: AVERROR_INVALIDDATA },
    StrFixture { name: "tdostr_trunc_sdns", input: "tests/3dostr/tdostr_trunc_sdns.str.hex", reference: "tests/3dostr/tdostr_trunc_sdns.str.ffprobe.txt", probe: 0, forced: true, header_error: Some(AVERROR_INVALIDDATA), end: 0 },
    StrFixture { name: "tdostr_bad_rate", input: "tests/3dostr/tdostr_bad_rate.str.hex", reference: "tests/3dostr/tdostr_bad_rate.str.ffprobe.txt", probe: 0, forced: true, header_error: Some(AVERROR_INVALIDDATA), end: 0 },
    StrFixture { name: "tdostr_empty", input: "tests/3dostr/tdostr_empty.str.hex", reference: "tests/3dostr/tdostr_empty.str.ffprobe.txt", probe: 0, forced: true, header_error: Some(AVERROR_INVALIDDATA), end: 0 },
];

#[test]
fn oracle_3dostr_demux() {
    for f in STR_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = ThreeDoStrDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        compare_format(f.name, &r, &ctx, "3dostr", "3DO STR");
        compare_probe(f.name, &r, f.forced, f.probe);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("audio"), "{}: ref codec type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SDX2_DPCM, "{}: codec id", f.name);
        assert_eq!(r.stream_field(0, "codec_name"), Some("sdx2_dpcm"), "{}: ref codec name", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(r.stream_i64(0, "sample_rate"), Some(i64::from(st.codecpar.sample_rate)), "{}: sample rate", f.name);
        assert_eq!(r.stream_i64(0, "channels"), Some(i64::from(st.codecpar.ch_layout.nb_channels)), "{}: channels", f.name);
        // 3dostr sets only nb_channels, so the mask stays 0.
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(r.stream_field(0, "channel_layout"), Some("unknown"), "{}: ref channel layout", f.name);
        assert_eq!(st.codecpar.block_align, st.codecpar.ch_layout.nb_channels, "{}: block align", f.name);
        assert_eq!(r.stream_rational(0, "time_base"), st.time_base, "{}: time base", f.name);
        assert_eq!(st.duration, r.stream_i64(0, "duration_ts").unwrap_or(AV_NOPTS_VALUE), "{}: stream duration", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time untouched", f.name);
        assert_eq!(r.stream_i64(0, "start_pts"), None, "{}: ref start pts N/A", f.name);

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            // 3dostr sets pkt->duration = size / channels.
            assert_eq!(Some(p.duration), rp.duration, "{}: pkt {idx} duration", f.name);
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            assert_eq!(p.flags & pkt_flag::CORRUPT, 0, "{}: pkt {idx} corrupt", f.name);
            // KEY comes from demux.c for the intra-only DPCM codec.
            assert!(rp.key(), "{}: pkt {idx} ref key", f.name);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }
}

// ---------------------------------------------------------------------------
// CDXL (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct CdxlFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    end: i32,
}

const CDXL_FIXTURES: &[CdxlFixture] = &[
    CdxlFixture { name: "cdxl_video_type1", input: "tests/cdxl/cdxl_video_type1.cdxl.hex", reference: "tests/cdxl/cdxl_video_type1.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_av_stereo", input: "tests/cdxl/cdxl_av_stereo.cdxl.hex", reference: "tests/cdxl/cdxl_av_stereo.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_frate_derived", input: "tests/cdxl/cdxl_frate_derived.cdxl.hex", reference: "tests/cdxl/cdxl_frate_derived.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_frate_default", input: "tests/cdxl/cdxl_frate_default.cdxl.hex", reference: "tests/cdxl/cdxl_frate_default.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_srate_option", input: "tests/cdxl/cdxl_srate_option.cdxl.hex", reference: "tests/cdxl/cdxl_srate_option.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_format20", input: "tests/cdxl/cdxl_format20.cdxl.hex", reference: "tests/cdxl/cdxl_format20.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_size_small", input: "tests/cdxl/cdxl_size_small.cdxl.hex", reference: "tests/cdxl/cdxl_size_small.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_INVALIDDATA },
    CdxlFixture { name: "cdxl_palette_big", input: "tests/cdxl/cdxl_palette_big.cdxl.hex", reference: "tests/cdxl/cdxl_palette_big.cdxl.ffprobe.txt", probe: 0, forced: true, end: AVERROR_INVALIDDATA },
    CdxlFixture { name: "cdxl_two_chunks", input: "tests/cdxl/cdxl_two_chunks.cdxl.hex", reference: "tests/cdxl/cdxl_two_chunks.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_audio_trunc", input: "tests/cdxl/cdxl_audio_trunc.cdxl.hex", reference: "tests/cdxl/cdxl_audio_trunc.cdxl.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF },
    CdxlFixture { name: "cdxl_bad_type", input: "tests/cdxl/cdxl_bad_type.cdxl.hex", reference: "tests/cdxl/cdxl_bad_type.cdxl.ffprobe.txt", probe: 0, forced: true, end: AVERROR_INVALIDDATA },
    CdxlFixture { name: "cdxl_short", input: "tests/cdxl/cdxl_short.cdxl.hex", reference: "tests/cdxl/cdxl_short.cdxl.ffprobe.txt", probe: 0, forced: true, end: AVERROR_EOF },
];

/// ffprobe prints `N/A` for a zero `nb_frames` / `duration_ts` sentinel; only
/// the value the demuxer stored is compared here.
fn ref_optional_i64(v: Option<i64>) -> i64 {
    v.unwrap_or(AV_NOPTS_VALUE)
}

#[test]
fn oracle_cdxl_demux() {
    for f in CDXL_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = CdxlDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let (ctx, packets, end) = demux_all(f.name, &mut demux, &data);
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        if r.format.is_empty() {
            // ffprobe found no stream and printed no format block.
            assert_eq!(r.rc, 1, "{}: ffprobe rc", f.name);
            assert!(r.streams.is_empty(), "{}: ref streams", f.name);
            assert!(ctx.streams.is_empty(), "{}: streams", f.name);
            assert!(packets.is_empty(), "{}: packets", f.name);
            continue;
        }
        compare_format(f.name, &r, &ctx, "cdxl", "Commodore CDXL video");
        compare_probe(f.name, &r, f.forced, f.probe);

        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        for (idx, st) in ctx.streams.iter().enumerate() {
            match st.codecpar.codec_id {
                AV_CODEC_ID_CDXL => {
                    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: video type", f.name);
                    assert_eq!(r.stream_field(idx, "codec_type"), Some("video"), "{}: ref video type", f.name);
                    assert_eq!(r.stream_field(idx, "codec_name"), Some("cdxl"), "{}: ref video codec", f.name);
                    assert_eq!(st.codecpar.codec_tag, 0, "{}: video codec tag", f.name);
                    assert_eq!(st.start_time, 0, "{}: video start time", f.name);
                    assert_eq!(r.stream_i64(idx, "start_pts"), Some(0), "{}: ref video start", f.name);
                    let ref_w = r.stream_i64(idx, "width").unwrap() as i32;
                    let ref_h = r.stream_i64(idx, "height").unwrap() as i32;
                    assert_eq!(st.codecpar.width, ref_w, "{}: width", f.name);
                    assert_eq!(st.codecpar.height, ref_h, "{}: height", f.name);
                    assert_eq!(r.stream_rational(idx, "time_base"), st.time_base, "{}: video time base", f.name);
                    // nb_frames = filesize / current_size; ffprobe prints N/A for 0.
                    assert_eq!(
                        if st.nb_frames == 0 { None } else { Some(st.nb_frames) },
                        r.stream_i64(idx, "nb_frames"),
                        "{}: nb_frames",
                        f.name
                    );
                }
                AV_CODEC_ID_PCM_S8_PLANAR => {
                    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: audio type", f.name);
                    assert_eq!(r.stream_field(idx, "codec_type"), Some("audio"), "{}: ref audio type", f.name);
                    assert_eq!(r.stream_field(idx, "codec_name"), Some("pcm_s8_planar"), "{}: ref audio codec", f.name);
                    assert_eq!(st.codecpar.codec_tag, 0, "{}: audio codec tag", f.name);
                    assert_eq!(st.start_time, 0, "{}: audio start time", f.name);
                    assert_eq!(r.stream_i64(idx, "start_pts"), Some(0), "{}: ref audio start", f.name);
                    assert_eq!(r.stream_i64(idx, "sample_rate"), Some(i64::from(st.codecpar.sample_rate)), "{}: audio rate", f.name);
                    assert_eq!(r.stream_i64(idx, "channels"), Some(i64::from(st.codecpar.ch_layout.nb_channels)), "{}: audio channels", f.name);
                    let layout = r.stream_field(idx, "channel_layout").unwrap();
                    let want_mask = match layout {
                        "mono" => 0x4,
                        "stereo" => 0x3,
                        other => panic!("{}: unmapped layout {other}", f.name),
                    };
                    assert_eq!(st.codecpar.ch_layout.mask, want_mask, "{}: audio mask", f.name);
                    assert_eq!(r.stream_rational(idx, "time_base"), st.time_base, "{}: audio time base", f.name);
                    assert_eq!(st.duration, ref_optional_i64(r.stream_i64(idx, "duration_ts")), "{}: audio duration", f.name);
                }
                other => panic!("{}: unexpected codec {other}", f.name),
            }
        }

        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(Some(p.duration), rp.duration, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.flags & pkt_flag::CORRUPT != 0, rp.corrupt(), "{}: pkt {idx} corrupt", f.name);
            if p.stream_index == 0 {
                // Video packets are flagged KEY by the demuxer itself.
                assert_ne!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key", f.name);
            } else {
                // Audio KEY comes from demux.c (PCM is intra-only).
                assert!(rp.key(), "{}: pkt {idx} ref key", f.name);
                assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            }
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }
}
