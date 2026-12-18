//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small formats ported from release/9.1: AVR (Audio Visual Research), EPAF
//! (Ensoniq Paris Audio File) and the G.729 BIT container (demux + mux).
//!
//! Fixture bytes are embedded as hex under `tests/avr`, `tests/epaf` and
//! `tests/bit`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time by each directory's `gen_fixtures.py`
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`,
//! with `-f <fmt>` when the probe cannot identify the file). Every fixture is
//! demuxed by the Rust port and compared field by field against that
//! reference: stream fields, packet list, packet positions and payload md5.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * AVR/EPAF read PCM through `ff_pcm_read_packet`: packets carry no
//!   timestamps, no duration and no flags (a short read is explicitly
//!   un-flagged), so only size/pos/stream_index/payload are compared and
//!   pts/dts/duration are asserted to stay at the AVPacket defaults.
//! * BIT sets `duration = 1` and `pos` itself; `pts`/`dts` and the `K` flag
//!   are interpolated later by `compute_pkt_fields()` (the demuxer never sets
//!   them), so duration and pos are compared and pts/dts asserted default.
//! * ffprobe estimates stream `duration_ts` from the packets in
//!   `avformat_find_stream_info`; none of these demuxers sets a stream
//!   duration, so `st.duration` is asserted to stay AV_NOPTS_VALUE.
//!
//! BIT has a real muxer: `gen_fixtures.py` also captures
//! `ffmpeg -f bit -i <file> -c copy -f bit` output and the Rust muxer must
//! reproduce it byte for byte (the second fixture normalizes non-canonical
//! 0x1234 words to 0x7f, so it is not just an input echo).
//!
//! End-of-stream traps:
//! * PCM: at EOF `av_get_packet` returns AVERROR_EOF.
//! * BIT: when the file ends exactly on a frame boundary the next call reads a
//!   zero sync/size at EOF, then `ffio_read_size(0)` turns the latched EOF into
//!   AVERROR_INVALIDDATA (aviobuf.c). After a truly short read the same
//!   AVERROR_INVALIDDATA is returned.
//! * EPAF: `avio_skip(pb, 2024)` follows AVIO's short-seek path for small
//!   files, so a file shorter than the header fails with AVERROR_INVALIDDATA
//!   even though the file protocol could seek past EOF.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_G729, AV_CODEC_ID_PCM_S8, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE,
    AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S64BE, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_PCM_U32BE,
    AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{AvrDemuxer, BitDemuxer, BitMuxer, EpafDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
};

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

/// `channel_layout` name -> mask for the layouts these demuxers can produce.
/// AVR/EPAF/BIT only set `nb_channels`, so ffprobe prints "unknown".
fn layout_mask_from_name(name: &str) -> u64 {
    match name {
        "unknown" => 0,
        "mono" => 0x4,
        "stereo" => 0x3,
        other => panic!("unmapped channel layout {other}"),
    }
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "pcm_s16be" => AV_CODEC_ID_PCM_S16BE,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "pcm_s24be" => AV_CODEC_ID_PCM_S24BE,
        "pcm_s64be" => AV_CODEC_ID_PCM_S64BE,
        "pcm_u32be" => AV_CODEC_ID_PCM_U32BE,
        "pcm_u8" => AV_CODEC_ID_PCM_U8,
        "pcm_s8" => AV_CODEC_ID_PCM_S8,
        "g729" => AV_CODEC_ID_G729,
        other => panic!("unmapped codec name {other}"),
    }
}

/// `av_get_bits_per_sample()` for the codecs these demuxers create.
fn expected_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_U8 => 8,
        AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S16LE => 16,
        AV_CODEC_ID_PCM_S24BE => 24,
        AV_CODEC_ID_PCM_U32BE => 32,
        AV_CODEC_ID_PCM_S64BE => 64,
        _ => 0,
    }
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

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    stderr: String,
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
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string);
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None | Mode::Stderr => {}
                    }
                } else if mode == Mode::Stderr {
                    r.stderr.push_str(line);
                    r.stderr.push('\n');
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
}

// ---------------------------------------------------------------------------
// Fixture harness
// ---------------------------------------------------------------------------

/// Who sets packet duration: PCM leaves it 0, BIT sets 1.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PacketKind {
    Pcm,
    Bit,
}

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// ffprobe was invoked with `-f`, so its `probe_score` is 0 and not
    /// comparable with the read_probe result.
    forced: bool,
    header_error: Option<i32>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    block_align: i32,
    bits_per_coded_sample: i32,
}

/// One demuxer fixture: embedded input + captured ffprobe reference, every
/// demuxer-owned field cross-checked.
fn run_fixtures(
    fixtures: &[Fixture],
    make: fn() -> Box<dyn InputFormat>,
    format_name: &str,
    format_long_name: &str,
    kind: PacketKind,
) {
    for f in fixtures {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = make();

        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
                continue;
            }
            Ok(()) => assert_eq!(
                f.header_error, None,
                "{}: unexpected header success",
                f.name
            ),
        }
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        assert_eq!(ctx.format_name, format_name, "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, format_long_name,
            "{}: format long name",
            f.name
        );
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
        if !f.forced && f.probe > 0 {
            if let Some(score) = r.format_field("probe_score") {
                assert_eq!(
                    score.parse::<i32>().unwrap(),
                    f.probe,
                    "{}: ffprobe probe score",
                    f.name
                );
            }
        }

        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_type"),
            Some("audio"),
            "{}: ffprobe codec type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
            "{}: codec id",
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
            st.codecpar.ch_layout.mask,
            layout_mask_from_name(r.stream_field(0, "channel_layout").unwrap_or("unknown")),
            "{}: channel mask",
            f.name
        );
        assert_eq!(
            st.time_base,
            parse_rational(r.stream_field(0, "time_base").unwrap()),
            "{}: time base",
            f.name
        );
        assert_eq!(
            st.start_time, AV_NOPTS_VALUE,
            "{}: start time untouched",
            f.name
        );
        assert_eq!(
            st.duration, AV_NOPTS_VALUE,
            "{}: stream duration untouched",
            f.name
        );
        assert_eq!(
            st.codecpar.block_align, f.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, f.bits_per_coded_sample,
            "{}: bits per coded sample",
            f.name
        );
        assert!(st.codecpar.extradata.is_empty(), "{}: no extradata", f.name);
        if let Some(bits) = r.stream_field_i64(0, "bits_per_sample") {
            assert_eq!(
                i64::from(expected_bits_per_sample(st.codecpar.codec_id)),
                bits,
                "{}: bits per sample",
                f.name
            );
        }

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
            match kind {
                PacketKind::Pcm => {
                    assert_eq!(p.duration, 0, "{}: pkt {idx} duration default", f.name);
                }
                PacketKind::Bit => {
                    assert_eq!(p.duration, 1, "{}: pkt {idx} duration", f.name);
                    assert_eq!(
                        rp.duration,
                        Some(1),
                        "{}: ffprobe pkt {idx} duration",
                        f.name
                    );
                }
            }
            // Only the KEY flag is added downstream; the demuxers never set
            // CORRUPT (PCM explicitly clears it after a short read).
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
            assert!(
                !rp.flags.contains('C'),
                "{}: ffprobe pkt {idx} corrupt ({})",
                f.name,
                rp.flags
            );
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVR
// ---------------------------------------------------------------------------

const AVR_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "avr_stereo_16be",
        input: "tests/avr/avr_stereo_16be.avr.hex",
        reference: "tests/avr/avr_stereo_16be.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 4,
        bits_per_coded_sample: 16,
    },
    Fixture {
        name: "avr_mono_u8",
        input: "tests/avr/avr_mono_u8.avr.hex",
        reference: "tests/avr/avr_mono_u8.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 1,
        bits_per_coded_sample: 8,
    },
    Fixture {
        name: "avr_mono_s8",
        input: "tests/avr/avr_mono_s8.avr.hex",
        reference: "tests/avr/avr_mono_s8.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 1,
        bits_per_coded_sample: 8,
    },
    Fixture {
        name: "avr_chan2",
        input: "tests/avr/avr_chan2.avr.hex",
        reference: "tests/avr/avr_chan2.avr.ffprobe.txt",
        probe: 50,
        forced: false,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "avr_bps12",
        input: "tests/avr/avr_bps12.avr.hex",
        reference: "tests/avr/avr_bps12.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 3,
        bits_per_coded_sample: 12,
    },
    Fixture {
        name: "avr_bps24",
        input: "tests/avr/avr_bps24.avr.hex",
        reference: "tests/avr/avr_bps24.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 6,
        bits_per_coded_sample: 24,
    },
    Fixture {
        name: "avr_bps32_unsigned",
        input: "tests/avr/avr_bps32_unsigned.avr.hex",
        reference: "tests/avr/avr_bps32_unsigned.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 4,
        bits_per_coded_sample: 32,
    },
    Fixture {
        name: "avr_bps64",
        input: "tests/avr/avr_bps64.avr.hex",
        reference: "tests/avr/avr_bps64.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 16,
        bits_per_coded_sample: 64,
    },
    Fixture {
        name: "avr_rate0",
        input: "tests/avr/avr_rate0.avr.hex",
        reference: "tests/avr/avr_rate0.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "avr_bps0",
        input: "tests/avr/avr_bps0.avr.hex",
        reference: "tests/avr/avr_bps0.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "avr_short",
        input: "tests/avr/avr_short.avr.hex",
        reference: "tests/avr/avr_short.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "avr_bad_magic",
        input: "tests/avr/avr_bad_magic.avr.hex",
        reference: "tests/avr/avr_bad_magic.avr.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "avr_hdr_only",
        input: "tests/avr/avr_hdr_only.avr.hex",
        reference: "tests/avr/avr_hdr_only.avr.ffprobe.txt",
        probe: 25,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 4,
        bits_per_coded_sample: 16,
    },
];

#[test]
fn oracle_avr_demux() {
    run_fixtures(
        AVR_FIXTURES,
        || Box::new(AvrDemuxer::new()),
        "avr",
        "AVR (Audio Visual Research)",
        PacketKind::Pcm,
    );
}

// ---------------------------------------------------------------------------
// EPAF
// ---------------------------------------------------------------------------

const EPAF_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "epaf_le_s16",
        input: "tests/epaf/epaf_le_s16.epaf.hex",
        reference: "tests/epaf/epaf_le_s16.epaf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 4,
        bits_per_coded_sample: 16,
    },
    Fixture {
        name: "epaf_be_s16",
        input: "tests/epaf/epaf_be_s16.epaf.hex",
        reference: "tests/epaf/epaf_be_s16.epaf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 2,
        bits_per_coded_sample: 16,
    },
    Fixture {
        name: "epaf_s8",
        input: "tests/epaf/epaf_s8.epaf.hex",
        reference: "tests/epaf/epaf_s8.epaf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 1,
        bits_per_coded_sample: 8,
    },
    Fixture {
        name: "epaf_codec1",
        input: "tests/epaf/epaf_codec1.epaf.hex",
        reference: "tests/epaf/epaf_codec1.epaf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_codec3",
        input: "tests/epaf/epaf_codec3.epaf.hex",
        reference: "tests/epaf/epaf_codec3.epaf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_ch0",
        input: "tests/epaf/epaf_ch0.epaf.hex",
        reference: "tests/epaf/epaf_ch0.epaf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_ch513",
        input: "tests/epaf/epaf_ch513.epaf.hex",
        reference: "tests/epaf/epaf_ch513.epaf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_rate0",
        input: "tests/epaf/epaf_rate0.epaf.hex",
        reference: "tests/epaf/epaf_rate0.epaf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_le2",
        input: "tests/epaf/epaf_le2.epaf.hex",
        reference: "tests/epaf/epaf_le2.epaf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_word4",
        input: "tests/epaf/epaf_word4.epaf.hex",
        reference: "tests/epaf/epaf_word4.epaf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_paf_probe",
        input: "tests/epaf/epaf_paf_probe.epaf.hex",
        reference: "tests/epaf/epaf_paf_probe.epaf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 4,
        bits_per_coded_sample: 16,
    },
    Fixture {
        name: "epaf_hdr_only",
        input: "tests/epaf/epaf_hdr_only.epaf.hex",
        reference: "tests/epaf/epaf_hdr_only.epaf.ffprobe.txt",
        probe: 75,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 4,
        bits_per_coded_sample: 16,
    },
    Fixture {
        name: "epaf_short",
        input: "tests/epaf/epaf_short.epaf.hex",
        reference: "tests/epaf/epaf_short.epaf.ffprobe.txt",
        probe: 75,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        block_align: 0,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "epaf_bad_magic",
        input: "tests/epaf/epaf_bad_magic.epaf.hex",
        reference: "tests/epaf/epaf_bad_magic.epaf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        block_align: 4,
        bits_per_coded_sample: 16,
    },
];

#[test]
fn oracle_epaf_demux() {
    run_fixtures(
        EPAF_FIXTURES,
        || Box::new(EpafDemuxer::new()),
        "epaf",
        "Ensoniq Paris Audio File",
        PacketKind::Pcm,
    );
}

// ---------------------------------------------------------------------------
// BIT
// ---------------------------------------------------------------------------

const BIT_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "bit_4frames",
        input: "tests/bit/bit_4frames.bit.hex",
        reference: "tests/bit/bit_4frames.bit.ffprobe.txt",
        probe: 49,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_11frames",
        input: "tests/bit/bit_11frames.bit.hex",
        reference: "tests/bit/bit_11frames.bit.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_zero_mid",
        input: "tests/bit/bit_zero_mid.bit.hex",
        reference: "tests/bit/bit_zero_mid.bit.ffprobe.txt",
        probe: 49,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_exact_end",
        input: "tests/bit/bit_exact_end.bit.hex",
        reference: "tests/bit/bit_exact_end.bit.ffprobe.txt",
        probe: 49,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_trunc",
        input: "tests/bit/bit_trunc.bit.hex",
        reference: "tests/bit/bit_trunc.bit.ffprobe.txt",
        probe: 49,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_big",
        input: "tests/bit/bit_big.bit.hex",
        reference: "tests/bit/bit_big.bit.ffprobe.txt",
        probe: 49,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_weird_words",
        input: "tests/bit/bit_weird_words.bit.hex",
        reference: "tests/bit/bit_weird_words.bit.ffprobe.txt",
        probe: 49,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_bad_sync_mid",
        input: "tests/bit/bit_bad_sync_mid.bit.hex",
        reference: "tests/bit/bit_bad_sync_mid.bit.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_hdr_only",
        input: "tests/bit/bit_hdr_only.bit.hex",
        reference: "tests/bit/bit_hdr_only.bit.ffprobe.txt",
        probe: 0,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
    Fixture {
        name: "bit_short_words",
        input: "tests/bit/bit_short_words.bit.hex",
        reference: "tests/bit/bit_short_words.bit.ffprobe.txt",
        probe: 0,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        block_align: 16,
        bits_per_coded_sample: 0,
    },
];

#[test]
fn oracle_bit_demux() {
    run_fixtures(
        BIT_FIXTURES,
        || Box::new(BitDemuxer::new()),
        "bit",
        "G.729 BIT file format",
        PacketKind::Bit,
    );
}

/// Demux a BIT fixture into packets plus the context the muxer needs.
fn demux_bit(name: &str) -> (AVFormatContext, Vec<AVPacket>) {
    let data = load_hex(&format!("tests/bit/{name}.bit.hex"));
    let mut demux = BitDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(_) => break,
        }
    }
    (ctx, packets)
}

#[test]
fn bit_mux_byte_identical_to_ffmpeg() {
    for (name, remux) in [
        ("bit_4frames", "tests/bit/bit_4frames.remux.bit.hex"),
        ("bit_weird_words", "tests/bit/bit_weird_words.remux.bit.hex"),
    ] {
        let expected = load_hex(remux);
        let (mut ctx, packets) = demux_bit(name);
        assert!(!packets.is_empty(), "{name}: no packets");

        let mut mux = BitMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        // ff_bit_muxer init() side effects.
        assert_eq!(ctx.streams[0].codecpar.bits_per_coded_sample, 16);
        assert_eq!(ctx.streams[0].codecpar.block_align, 2);
        for p in &packets {
            mux.write_packet(&mut ctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), expected, "{name}: mux output");
    }
}

#[test]
fn bit_mux_rejects_bad_input() {
    let mut mux = BitMuxer::new();
    let mut out = MemoryIo::new_writable();

    let mut ctx = AVFormatContext::new("channels2");
    ctx.new_stream().codecpar.ch_layout.nb_channels = 2;
    assert_eq!(mux.write_header(&mut ctx, &mut out).unwrap_err(), -22);

    let mut ctx = AVFormatContext::new("ok");
    ctx.new_stream().codecpar.ch_layout.nb_channels = 1;
    mux.write_header(&mut ctx, &mut out).unwrap();
    let pkt = AVPacket::new(&[0u8; 9]);
    assert_eq!(mux.write_packet(&mut ctx, &mut out, &pkt).unwrap_err(), -22);
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

fn avr_probe_header(chan: u16, bps: u16) -> Vec<u8> {
    let mut h = vec![0u8; 16];
    h[..4].copy_from_slice(b"2BIT");
    h[12..14].copy_from_slice(&chan.to_be_bytes());
    h[14..16].copy_from_slice(&bps.to_be_bytes());
    h
}

fn epaf_probe_header(magic: &[u8; 4], le: u32, rate: u32, ch: u32, word4: u32) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(magic);
    h.extend_from_slice(&word4.to_le_bytes());
    h.extend_from_slice(&le.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    h.extend_from_slice(&ch.to_le_bytes());
    h
}

fn bit_words_frame(nwords: usize) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&0x6b21u16.to_le_bytes());
    v.extend_from_slice(&(nwords as u16).to_le_bytes());
    for _ in 0..nwords {
        v.extend_from_slice(&0x7fu16.to_le_bytes());
    }
    v
}

#[test]
fn avr_probe_heuristics() {
    let probe = |data: &[u8]| AvrDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&[0u8; 128]), 0);
    // channels outside 1..=256 halve the score
    assert_eq!(probe(&avr_probe_header(0, 16)), 25);
    assert_eq!(probe(&avr_probe_header(0xFFFF, 16)), 25);
    assert_eq!(probe(&avr_probe_header(257, 16)), 25);
    // valid channel count, bps above 256 halves it too
    assert_eq!(probe(&avr_probe_header(1, 16)), 50);
    assert_eq!(probe(&avr_probe_header(256, 16)), 50);
    assert_eq!(probe(&avr_probe_header(1, 257)), 25);
    // bad magic
    let mut bad = avr_probe_header(1, 16);
    bad[0] = b'X';
    assert_eq!(probe(&bad), 0);
}

#[test]
fn epaf_probe_heuristics() {
    let probe = |data: &[u8]| EpafDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&epaf_probe_header(b"fap ", 1, 44100, 2, 0)), 75);
    assert_eq!(probe(&epaf_probe_header(b" paf", 0, 44100, 2, 0)), 75);
    // the magic selects which endianness word is compared
    assert_eq!(probe(&epaf_probe_header(b"fap ", 0, 44100, 2, 0)), 0);
    assert_eq!(probe(&epaf_probe_header(b" paf", 1, 44100, 2, 0)), 0);
    // word at 4 must be zero, rate and channels non-zero
    assert_eq!(probe(&epaf_probe_header(b"fap ", 1, 44100, 2, 1)), 0);
    assert_eq!(probe(&epaf_probe_header(b"fap ", 1, 0, 2, 0)), 0);
    assert_eq!(probe(&epaf_probe_header(b"fap ", 1, 44100, 0, 0)), 0);
    // short buffer is zero-padded
    assert_eq!(probe(b"fap "), 0);
}

#[test]
fn bit_probe_heuristics() {
    let probe = |data: &[u8]| BitDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&bit_words_frame(80)), 0);
    // > 2 valid frames -> EXTENSION - 1, > 10 -> MAX
    let mut three = Vec::new();
    for _ in 0..3 {
        three.extend_from_slice(&bit_words_frame(80));
    }
    assert_eq!(probe(&three), 49);
    let mut eleven = Vec::new();
    for _ in 0..11 {
        eleven.extend_from_slice(&bit_words_frame(80));
    }
    assert_eq!(probe(&eleven), 100);
    // zero-size frames do not count
    let zero = {
        let mut v = Vec::new();
        v.extend_from_slice(&0x6b21u16.to_le_bytes());
        v.extend_from_slice(&0u16.to_le_bytes());
        v
    };
    let mut zeros = Vec::new();
    for _ in 0..3 {
        zeros.extend_from_slice(&zero);
    }
    assert_eq!(probe(&zeros), 0);
    let mut mixed = zeros.clone();
    mixed.extend_from_slice(&three);
    assert_eq!(probe(&mixed), 49);
    // bad sync / unsupported size abort the walk
    let mut bad_sync = bit_words_frame(80);
    bad_sync[0] ^= 0xFF;
    assert_eq!(probe(&bad_sync), 0);
    let mut bad_size = Vec::new();
    bad_size.extend_from_slice(&0x6b21u16.to_le_bytes());
    bad_size.extend_from_slice(&0x30u16.to_le_bytes());
    bad_size.extend_from_slice(&[0u8; 0x30 * 2]);
    assert_eq!(probe(&bad_size), 0);
}
