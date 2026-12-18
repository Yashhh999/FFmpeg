//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers ported from release/9.1 into this crate: APC (CRYO APC,
//! `apc.c`), NSP (Computerized Speech Lab NSP, `nspdec.c`) and SVS (Square
//! SVS, `svs.c`).
//!
//! Fixture bytes are embedded as hex under `tests/apc`, `tests/nsp` and
//! `tests/svs`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time by each directory's `gen_fixtures.py`
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`,
//! with `-f <fmt>` where the crafted file does not probe). Every fixture is
//! demuxed by the Rust port and compared field by field against that
//! reference.
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * None of these three demuxers sets packet `pts`/`dts`/`duration`; only
//!   `stream_index`, `pos`, size and (for APC's short tail) the CORRUPT flag
//!   come from the demuxer. The tests assert the packet timestamps stay at
//!   their defaults and the KEY flag is not set (ffprobe's `K` is added by
//!   demux.c for intra-only audio).
//! * APC and NSP never call `avpriv_set_pts_info`, so `st.time_base` stays
//!   0/1; ffprobe shows 1/90000 because `avformat_find_stream_info` fills it
//!   in. SVS sets 1/sample_rate and that value is compared to ffprobe.
//! * SVS sets `start_time = 0` and a stream duration derived from the file
//!   size; both are compared to ffprobe's `start_pts`/`duration_ts`. APC/NSP
//!   leave start/duration at AV_NOPTS_VALUE (ffprobe deduces duration_ts).
//! * APC's extradata (8 initial predictor bytes) is compared through its
//!   ffprobe `extradata_size`/`extradata_hash`.
//!
//! No APC, NSP or SVS muxer exists in FFmpeg 9.1, so there is no byte-exact
//! mux replay; the fixtures are crafted from the C header logic.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_APC, AV_CODEC_ID_ADPCM_PSX, AV_CODEC_ID_PCM_S16LE, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{ApcDemuxer, NspDemuxer, SvsDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag};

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

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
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
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            "data_hash" => {
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string);
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None | Mode::Stderr => {}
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

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Fixture harness
// ---------------------------------------------------------------------------

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "adpcm_ima_apc" => AV_CODEC_ID_ADPCM_IMA_APC,
        "adpcm_psx" => AV_CODEC_ID_ADPCM_PSX,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        other => panic!("unmapped codec name {other}"),
    }
}

/// `av_get_bits_per_sample()` for the codecs these demuxers create.
fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_IMA_APC => 4,
        AV_CODEC_ID_PCM_S16LE => 16,
        _ => 0,
    }
}

/// `channel_layout` name -> mask. APC calls av_channel_layout_default (mono /
/// stereo); NSP only sets nb_channels (mask stays 0); SVS sets stereo.
fn layout_mask_from_name(name: &str) -> u64 {
    match name {
        "unknown" => 0,
        "mono" => 0x4,
        "stereo" => 0x3,
        other => panic!("unmapped channel layout {other}"),
    }
}

#[derive(Debug, Clone, Copy)]
struct StreamExpect {
    codec_name: &'static str,
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    time_base: AVRational,
    /// True when the demuxer sets the time base (compared to ffprobe); false
    /// when ffprobe's value comes from find_stream_info.
    time_base_from_demuxer: bool,
    start_time: i64,
    duration: i64,
    block_align: i32,
    bits_per_coded_sample: i32,
}

enum Expect {
    HeaderError(i32),
    HeaderOk(StreamExpect),
}

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    expect: Expect,
    end: i32,
    /// Stop after read_header: ffprobe fails during find_stream_info, so
    /// there is no STREAM/PACKET reference to compare (the header fields are
    /// still asserted directly).
    stop_after_header: bool,
}

fn run_fixtures(
    fixtures: &[Fixture],
    make: fn() -> Box<dyn InputFormat>,
    format_name: &str,
    format_long_name: &str,
) {
    for f in fixtures {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = make();

        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        let header = demux.read_header(&mut ctx, &mut io);
        let expect = match &f.expect {
            Expect::HeaderError(expected) => {
                assert_eq!(header.unwrap_err(), *expected, "{}: header error", f.name);
                assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
                continue;
            }
            Expect::HeaderOk(expect) => *expect,
        };
        header.expect("header success");

        assert_eq!(ctx.format_name, format_name, "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, format_long_name,
            "{}: format long name",
            f.name
        );
        // None of these demuxers touches the container-level timing; it is
        // deduced later by avformat_find_stream_info.
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{}: ctx start", f.name);
        assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{}: ctx duration", f.name);
        if !r.format.is_empty() {
            assert_eq!(
                r.format_field("format_name"),
                Some(format_name),
                "{}: ffprobe format name",
                f.name
            );
            assert_eq!(
                r.format_field("format_long_name"),
                Some(format_long_name),
                "{}: ffprobe format long name",
                f.name
            );
        }
        if let Some(score) = r.format_field("probe_score") {
            let expected = if f.forced { 0 } else { f.probe };
            assert_eq!(
                score.parse::<i32>().unwrap(),
                expected,
                "{}: ffprobe probe score",
                f.name
            );
        }

        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(expect.codec_name),
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate, expect.sample_rate,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, expect.channels,
            "{}: channels",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.mask, expect.layout_mask,
            "{}: channel mask",
            f.name
        );
        assert_eq!(st.time_base, expect.time_base, "{}: time base", f.name);
        assert_eq!(st.start_time, expect.start_time, "{}: start time", f.name);
        assert_eq!(st.duration, expect.duration, "{}: duration", f.name);
        assert_eq!(
            st.codecpar.block_align, expect.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, expect.bits_per_coded_sample,
            "{}: bits per coded sample",
            f.name
        );
        // APC is the only one of the three that sets bit_rate.
        if st.codecpar.codec_id == AV_CODEC_ID_ADPCM_IMA_APC {
            assert_eq!(
                Some(st.codecpar.bit_rate),
                r.stream_i64(0, "bit_rate"),
                "{}: bit rate",
                f.name
            );
        } else {
            assert_eq!(st.codecpar.bit_rate, 0, "{}: bit rate untouched", f.name);
        }

        let extradata_hash = md5_hex(&st.codecpar.extradata);
        if let Some(size) = r.stream_i64(0, "extradata_size") {
            assert_eq!(
                st.codecpar.extradata.len() as i64,
                size,
                "{}: extradata size",
                f.name
            );
            assert_eq!(
                r.stream_field(0, "extradata_hash")
                    .and_then(|v| v.strip_prefix("MD5:")),
                Some(extradata_hash.as_str()),
                "{}: extradata hash",
                f.name
            );
        } else {
            assert!(
                st.codecpar.extradata.is_empty(),
                "{}: unexpected extradata",
                f.name
            );
        }

        if !r.streams.is_empty() {
            assert_eq!(
                r.stream_field(0, "codec_name"),
                Some(expect.codec_name),
                "{}: ffprobe codec name",
                f.name
            );
            assert_eq!(
                r.stream_field(0, "codec_type"),
                Some("audio"),
                "{}: ffprobe codec type",
                f.name
            );
            assert_eq!(
                r.stream_i64(0, "sample_rate").unwrap_or(0),
                i64::from(expect.sample_rate),
                "{}: ffprobe sample rate",
                f.name
            );
            assert_eq!(
                r.stream_i64(0, "channels").unwrap_or(0),
                i64::from(expect.channels),
                "{}: ffprobe channels",
                f.name
            );
            assert_eq!(
                layout_mask_from_name(r.stream_field(0, "channel_layout").unwrap_or("unknown")),
                expect.layout_mask,
                "{}: ffprobe channel mask",
                f.name
            );
            if let Some(bits) = r.stream_i64(0, "bits_per_sample") {
                assert_eq!(
                    i64::from(bits_per_sample(st.codecpar.codec_id)),
                    bits,
                    "{}: ffprobe bits per sample",
                    f.name
                );
            }
            if expect.time_base_from_demuxer {
                assert_eq!(
                    parse_rational(r.stream_field(0, "time_base").unwrap()),
                    expect.time_base,
                    "{}: ffprobe time base",
                    f.name
                );
            }
            if expect.start_time != AV_NOPTS_VALUE {
                assert_eq!(
                    r.stream_i64(0, "start_pts"),
                    Some(expect.start_time),
                    "{}: ffprobe start pts",
                    f.name
                );
            } else {
                assert_eq!(
                    r.stream_i64(0, "start_pts"),
                    None,
                    "{}: ffprobe start",
                    f.name
                );
            }
            if expect.duration != AV_NOPTS_VALUE {
                assert_eq!(
                    r.stream_i64(0, "duration_ts"),
                    Some(expect.duration),
                    "{}: ffprobe duration ts",
                    f.name
                );
            }
        }

        if f.stop_after_header {
            assert_eq!(r.rc, 1, "{}: ffprobe rc", f.name);
            // ffprobe bails out in find_stream_info, but the demuxer's packet
            // path is still exercised: drain to the expected end error.
            let mut guard = 0;
            let end = loop {
                guard += 1;
                assert!(guard < 1000, "{}: packet loop", f.name);
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(_) => {}
                    Err(e) => break e,
                }
            };
            assert_eq!(end, f.end, "{}: end of stream", f.name);
            continue;
        }

        let stream_time_base = ctx.streams[0].time_base;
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
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream index",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (ffprobe N/A)", f.name),
            }
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts default", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration default", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY,
                0,
                "{}: pkt {idx} KEY is added downstream",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt flag",
                f.name
            );
            assert_eq!(
                p.time_base, stream_time_base,
                "{}: pkt {idx} time base",
                f.name
            );
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// APC (libavformat/apc.c)
// ---------------------------------------------------------------------------

const APC_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "apc_stereo_tail",
        input: "tests/apc/apc_stereo_tail.apc.hex",
        reference: "tests/apc/apc_stereo_tail.apc.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_ima_apc",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 1,
            bits_per_coded_sample: 4,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "apc_mono_exact",
        input: "tests/apc/apc_mono_exact.apc.hex",
        reference: "tests/apc/apc_mono_exact.apc.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_ima_apc",
            sample_rate: 22050,
            channels: 1,
            layout_mask: 0x4,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 1,
            bits_per_coded_sample: 4,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "apc_mono_short",
        input: "tests/apc/apc_mono_short.apc.hex",
        reference: "tests/apc/apc_mono_short.apc.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_ima_apc",
            sample_rate: 8000,
            channels: 1,
            layout_mask: 0x4,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 1,
            bits_per_coded_sample: 4,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "apc_hdr_only",
        input: "tests/apc/apc_hdr_only.apc.hex",
        reference: "tests/apc/apc_hdr_only.apc.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_ima_apc",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 1,
            bits_per_coded_sample: 4,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "apc_trunc_extra",
        input: "tests/apc/apc_trunc_extra.apc.hex",
        reference: "tests/apc/apc_trunc_extra.apc.ffprobe.txt",
        probe: 100,
        forced: true,
        expect: Expect::HeaderError(AVERROR_INVALIDDATA),
        end: 0,
        stop_after_header: true,
    },
];

#[test]
fn oracle_apc_demux() {
    run_fixtures(
        APC_FIXTURES,
        || Box::new(ApcDemuxer::new()),
        "apc",
        "CRYO APC",
    );
}

// ---------------------------------------------------------------------------
// NSP (libavformat/nspdec.c)
// ---------------------------------------------------------------------------

const NSP_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "nsp_stereo",
        input: "tests/nsp/nsp_stereo.nsp.hex",
        reference: "tests/nsp/nsp_stereo.nsp.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 4,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "nsp_mono",
        input: "tests/nsp/nsp_mono.nsp.hex",
        reference: "tests/nsp/nsp_mono.nsp.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 8000,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 2,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "nsp_note",
        input: "tests/nsp/nsp_note.nsp.hex",
        reference: "tests/nsp/nsp_note.nsp.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 22050,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 4,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "nsp_hdr_only",
        input: "tests/nsp/nsp_hdr_only.nsp.hex",
        reference: "tests/nsp/nsp_hdr_only.nsp.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 4,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "nsp_short_hedr",
        input: "tests/nsp/nsp_short_hedr.nsp.hex",
        reference: "tests/nsp/nsp_short_hedr.nsp.ffprobe.txt",
        probe: 100,
        forced: false,
        expect: Expect::HeaderError(AVERROR_INVALIDDATA),
        end: 0,
        stop_after_header: true,
    },
    Fixture {
        name: "nsp_iff_probe_miss",
        input: "tests/nsp/nsp_iff_probe_miss.nsp.hex",
        reference: "tests/nsp/nsp_iff_probe_miss.nsp.ffprobe.txt",
        probe: 0,
        forced: true,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 4,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "nsp_no_channels",
        input: "tests/nsp/nsp_no_channels.nsp.hex",
        reference: "tests/nsp/nsp_no_channels.nsp.ffprobe.txt",
        probe: 100,
        forced: true,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 0,
            channels: 0,
            layout_mask: 0,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            block_align: 0,
            bits_per_coded_sample: 0,
        }),
        end: -22, // AVERROR(EINVAL) from ff_pcm_default_packet_size
        stop_after_header: true,
    },
];

#[test]
fn oracle_nsp_demux() {
    run_fixtures(
        NSP_FIXTURES,
        || Box::new(NspDemuxer::new()),
        "nsp",
        "Computerized Speech Lab NSP",
    );
}

// ---------------------------------------------------------------------------
// SVS (libavformat/svs.c)
// ---------------------------------------------------------------------------

const SVS_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "svs_48k",
        input: "tests/svs/svs_48k.svs.hex",
        reference: "tests/svs/svs_48k.svs.ffprobe.txt",
        probe: 33,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 48000),
            time_base_from_demuxer: true,
            start_time: 0,
            duration: 15204,
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "svs_exact",
        input: "tests/svs/svs_exact.svs.hex",
        reference: "tests/svs/svs_exact.svs.ffprobe.txt",
        probe: 33,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 24000,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 24000),
            time_base_from_demuxer: true,
            start_time: 0,
            duration: 7168,
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "svs_441k",
        input: "tests/svs/svs_441k.svs.hex",
        reference: "tests/svs/svs_441k.svs.ffprobe.txt",
        probe: 33,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 44098,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 44098),
            time_base_from_demuxer: true,
            start_time: 0,
            duration: 84,
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "svs_hdr_only",
        input: "tests/svs/svs_hdr_only.svs.hex",
        reference: "tests/svs/svs_hdr_only.svs.ffprobe.txt",
        probe: 33,
        forced: false,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 48000),
            time_base_from_demuxer: true,
            start_time: 0,
            duration: 0,
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: false,
    },
    Fixture {
        name: "svs_pitch_zero",
        input: "tests/svs/svs_pitch_zero.svs.hex",
        reference: "tests/svs/svs_pitch_zero.svs.ffprobe.txt",
        probe: 0,
        forced: true,
        expect: Expect::HeaderOk(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 0,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(0, 1),
            time_base_from_demuxer: false,
            start_time: 0,
            duration: 84,
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
        end: AVERROR_EOF,
        stop_after_header: true,
    },
];

#[test]
fn oracle_svs_demux() {
    run_fixtures(
        SVS_FIXTURES,
        || Box::new(SvsDemuxer::new()),
        "svs",
        "Square SVS",
    );
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

#[test]
fn probe_heuristics() {
    // APC: 8-byte magic, zero-padded like the C probe buffer.
    let apc = |data: &[u8]| ApcDemuxer::new().probe(data);
    assert_eq!(apc(&[]), 0);
    assert_eq!(apc(b"CRYO_APC"), 100);
    assert_eq!(apc(b"CRYO_AP"), 0);
    assert_eq!(apc(b"CRYO_APC1.20"), 100);

    // NSP: "FORM" at 0 and "DS16" at 4 (not at the IFF form-type offset 8).
    let nsp = |data: &[u8]| NspDemuxer::new().probe(data);
    assert_eq!(nsp(&[]), 0);
    assert_eq!(nsp(b"FORMDS16"), 100);
    assert_eq!(nsp(b"FORM\x00\x00\x00\x20DS16"), 0);
    assert_eq!(nsp(b"FORM"), 0);

    // SVS: 32-byte minimum, "SVS\0" and a non-zero pitch word.
    let svs = |data: &[u8]| SvsDemuxer::new().probe(data);
    let mut h = vec![0u8; 32];
    h[..4].copy_from_slice(b"SVS\0");
    assert_eq!(svs(&h), 0); // pitch 0
    h[16..20].copy_from_slice(&4096u32.to_le_bytes());
    assert_eq!(svs(&h), 33);
    assert_eq!(svs(&h[..31]), 0);
    h[0] = b'X';
    assert_eq!(svs(&h), 0);
}
