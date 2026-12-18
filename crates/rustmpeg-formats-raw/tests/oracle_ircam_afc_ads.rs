//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small formats ported from release/9.1: Berkeley/IRCAM/CARL (demux + mux),
//! AFC (demux) and Sony PS2 ADS/SS2 (demux).
//!
//! Fixture bytes are embedded as hex under `tests/ircam`, `tests/afc` and
//! `tests/ads`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time by each directory's `gen_fixtures.py`
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`,
//! with `-f <fmt>` when the probe cannot identify the file). Every fixture is
//! demuxed by the Rust port and compared field by field against that
//! reference: stream fields, packet list, packet positions, flags and payload
//! md5.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * None of these demuxers sets packet timestamps, durations or flags
//!   themselves: pts/dts and the KEY flag are interpolated later by
//!   `compute_pkt_fields()`, so size/pos/stream_index/payload are compared
//!   and pts/dts/duration are asserted to stay at the AVPacket defaults.
//!   A short read makes `av_get_packet` set AV_PKT_FLAG_CORRUPT, which is
//!   compared against the `C` in ffprobe's flags.
//! * AFC and ADS set a stream duration from their header; IRCAM does not, so
//!   `st.duration` is asserted to stay AV_NOPTS_VALUE there (ffprobe's
//!   duration_ts for IRCAM is only estimated from the bitrate).
//!
//! IRCAM has a real muxer: `gen_fixtures.py` also captures
//! `ffmpeg -f ircam -i <file> -c copy -f ircam` output and the Rust muxer must
//! reproduce it byte for byte (the alternate-magic fixtures are normalized to
//! the canonical `0x0001A364` header, so it is not just an input echo).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_AFC, AV_CODEC_ID_ADPCM_PSX, AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_F32LE,
    AV_CODEC_ID_PCM_F64BE, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE,
    AV_CODEC_ID_PCM_S16LE_PLANAR, AV_CODEC_ID_PCM_S24LE, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{AdsDemuxer, AfcDemuxer, IrcamDemuxer, IrcamMuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, averror, pkt_flag,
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

/// `codec_name` as ffprobe prints it, for the codecs these demuxers create.
fn codec_name(codec_id: i32) -> &'static str {
    match codec_id {
        AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
        AV_CODEC_ID_PCM_S16BE => "pcm_s16be",
        AV_CODEC_ID_PCM_S24LE => "pcm_s24le",
        AV_CODEC_ID_PCM_F32LE => "pcm_f32le",
        AV_CODEC_ID_PCM_F64BE => "pcm_f64be",
        AV_CODEC_ID_PCM_ALAW => "pcm_alaw",
        AV_CODEC_ID_PCM_S16LE_PLANAR => "pcm_s16le_planar",
        AV_CODEC_ID_ADPCM_AFC => "adpcm_afc",
        AV_CODEC_ID_ADPCM_PSX => "adpcm_psx",
        other => panic!("unmapped codec id {other}"),
    }
}

/// `channel_layout` name -> mask for the layouts these demuxers can produce.
/// Only AFC assigns a real layout; the others set `nb_channels` alone, which
/// ffprobe prints as "unknown".
fn layout_mask_from_name(name: &str) -> u64 {
    match name {
        "unknown" => 0,
        "mono" => 0x4,
        "stereo" => 0x3,
        other => panic!("unmapped channel layout {other}"),
    }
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
}

// ---------------------------------------------------------------------------
// Fixture harness
// ---------------------------------------------------------------------------

/// Stream fields owned by the demuxer's read_header.
struct StreamExpect {
    codec_name: &'static str,
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    time_base: AVRational,
    /// Some: `st.duration` is set from the header and equals ffprobe's
    /// duration_ts. None: the demuxer leaves it AV_NOPTS_VALUE.
    duration_ts: Option<i64>,
    extradata: &'static [u8],
    block_align: i32,
    bits_per_coded_sample: i32,
}

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// ffprobe was invoked with `-f`, so its probe_score is 0 and not
    /// comparable with the read_probe result.
    forced: bool,
    header_error: Option<i32>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    stream: Option<StreamExpect>,
}

/// One demuxer fixture: embedded input + captured ffprobe reference, every
/// demuxer-owned field cross-checked.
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

        let s = f
            .stream
            .as_ref()
            .unwrap_or_else(|| panic!("{}: stream", f.name));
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
            codec_name(st.codecpar.codec_id),
            s.codec_name,
            "{}: codec id",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some(s.codec_name),
            "{}: ffprobe codec name",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate, s.sample_rate,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            r.stream_field_i64(0, "sample_rate"),
            Some(i64::from(s.sample_rate)),
            "{}: ffprobe sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, s.channels,
            "{}: channels",
            f.name
        );
        assert_eq!(
            r.stream_field_i64(0, "channels"),
            Some(i64::from(s.channels)),
            "{}: ffprobe channels",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.mask, s.layout_mask,
            "{}: channel mask",
            f.name
        );
        assert_eq!(
            layout_mask_from_name(r.stream_field(0, "channel_layout").unwrap_or("unknown")),
            s.layout_mask,
            "{}: ffprobe channel layout",
            f.name
        );
        assert_eq!(st.time_base, s.time_base, "{}: time base", f.name);
        assert_eq!(
            parse_rational(r.stream_field(0, "time_base").unwrap()),
            s.time_base,
            "{}: ffprobe time base",
            f.name
        );
        match s.duration_ts {
            Some(d) => {
                assert_eq!(st.duration, d, "{}: stream duration", f.name);
                assert_eq!(
                    r.stream_field_i64(0, "duration_ts"),
                    Some(d),
                    "{}: ffprobe duration_ts",
                    f.name
                );
            }
            None => assert_eq!(
                st.duration, AV_NOPTS_VALUE,
                "{}: stream duration untouched",
                f.name
            ),
        }
        assert_eq!(
            st.start_time, AV_NOPTS_VALUE,
            "{}: start time untouched",
            f.name
        );
        assert_eq!(st.codecpar.extradata, s.extradata, "{}: extradata", f.name);
        match r.stream_field_i64(0, "extradata_size") {
            Some(n) => assert_eq!(n, s.extradata.len() as i64, "{}: ffprobe extradata", f.name),
            None => assert!(s.extradata.is_empty(), "{}: unexpected extradata", f.name),
        }
        assert_eq!(
            st.codecpar.block_align, s.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, s.bits_per_coded_sample,
            "{}: bits per coded sample",
            f.name
        );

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
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt flag",
                f.name
            );
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// IRCAM
// ---------------------------------------------------------------------------

const IRCAM_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "ircam_le_s16_mono",
        input: "tests/ircam/ircam_le_s16_mono.sf.hex",
        reference: "tests/ircam/ircam_le_s16_mono.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 44100,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: None,
            extradata: &[],
            block_align: 2,
            bits_per_coded_sample: 16,
        }),
    },
    Fixture {
        name: "ircam_le_s16_stereo_alt",
        input: "tests/ircam/ircam_le_s16_stereo_alt.sf.hex",
        reference: "tests/ircam/ircam_le_s16_stereo_alt.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(1, 48000),
            duration_ts: None,
            extradata: &[],
            block_align: 4,
            bits_per_coded_sample: 16,
        }),
    },
    Fixture {
        name: "ircam_le_f32",
        input: "tests/ircam/ircam_le_f32.sf.hex",
        reference: "tests/ircam/ircam_le_f32.sf.ffprobe.txt",
        // 0x64A30400 is in the probe's second alternative and the channel
        // byte 4 is out of its 1..=3 range, so read_probe is 0; ffprobe still
        // opens the file with a fallback score of 1.
        probe: 0,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_f32le",
            sample_rate: 32000,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(1, 32000),
            duration_ts: None,
            extradata: &[],
            block_align: 8,
            bits_per_coded_sample: 32,
        }),
    },
    Fixture {
        name: "ircam_le_alaw",
        input: "tests/ircam/ircam_le_alaw.sf.hex",
        reference: "tests/ircam/ircam_le_alaw.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_alaw",
            sample_rate: 8000,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 8000),
            duration_ts: None,
            extradata: &[],
            block_align: 1,
            bits_per_coded_sample: 8,
        }),
    },
    Fixture {
        name: "ircam_le_s24",
        input: "tests/ircam/ircam_le_s24.sf.hex",
        reference: "tests/ircam/ircam_le_s24.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_s24le",
            sample_rate: 22050,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 22050),
            duration_ts: None,
            extradata: &[],
            block_align: 3,
            bits_per_coded_sample: 24,
        }),
    },
    Fixture {
        name: "ircam_be_s16",
        input: "tests/ircam/ircam_be_s16.sf.hex",
        reference: "tests/ircam/ircam_be_s16.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_s16be",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: None,
            extradata: &[],
            block_align: 4,
            bits_per_coded_sample: 16,
        }),
    },
    Fixture {
        name: "ircam_be_f64",
        input: "tests/ircam/ircam_be_f64.sf.hex",
        reference: "tests/ircam/ircam_be_f64.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_f64be",
            sample_rate: 48000,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 48000),
            duration_ts: None,
            extradata: &[],
            block_align: 8,
            bits_per_coded_sample: 64,
        }),
    },
    Fixture {
        name: "ircam_be_alaw",
        input: "tests/ircam/ircam_be_alaw.sf.hex",
        reference: "tests/ircam/ircam_be_alaw.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_alaw",
            sample_rate: 8000,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 8000),
            duration_ts: None,
            extradata: &[],
            block_align: 1,
            bits_per_coded_sample: 8,
        }),
    },
    Fixture {
        name: "ircam_probe_first_no_words",
        input: "tests/ircam/ircam_probe_first_no_words.sf.hex",
        reference: "tests/ircam/ircam_probe_first_no_words.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_probe_second_no_words",
        input: "tests/ircam/ircam_probe_second_no_words.sf.hex",
        reference: "tests/ircam/ircam_probe_second_no_words.sf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_bad_magic",
        input: "tests/ircam/ircam_bad_magic.sf.hex",
        reference: "tests/ircam/ircam_bad_magic.sf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_rate0",
        input: "tests/ircam/ircam_rate0.sf.hex",
        reference: "tests/ircam/ircam_rate0.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_chan0",
        input: "tests/ircam/ircam_chan0.sf.hex",
        reference: "tests/ircam/ircam_chan0.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_chan513",
        input: "tests/ircam/ircam_chan513.sf.hex",
        reference: "tests/ircam/ircam_chan513.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(averror(38)),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_unknown_tag",
        input: "tests/ircam/ircam_unknown_tag.sf.hex",
        reference: "tests/ircam/ircam_unknown_tag.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_hdr_only",
        input: "tests/ircam/ircam_hdr_only.sf.hex",
        reference: "tests/ircam/ircam_hdr_only.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_s16le",
            sample_rate: 44100,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: None,
            extradata: &[],
            block_align: 2,
            bits_per_coded_sample: 16,
        }),
    },
    Fixture {
        name: "ircam_short",
        input: "tests/ircam/ircam_short.sf.hex",
        reference: "tests/ircam/ircam_short.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ircam_be_s16_no_mux",
        input: "tests/ircam/ircam_be_s16_no_mux.sf.hex",
        reference: "tests/ircam/ircam_be_s16_no_mux.sf.ffprobe.txt",
        probe: 75,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_s16be",
            sample_rate: 44100,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: None,
            extradata: &[],
            block_align: 2,
            bits_per_coded_sample: 16,
        }),
    },
];

#[test]
fn oracle_ircam_demux() {
    run_fixtures(
        IRCAM_FIXTURES,
        || Box::new(IrcamDemuxer::new()),
        "ircam",
        "Berkeley/IRCAM/CARL Sound Format",
    );
}

/// Demux an IRCAM fixture into packets plus the context the muxer needs.
fn demux_ircam(name: &str) -> (AVFormatContext, Vec<AVPacket>) {
    let data = load_hex(&format!("tests/ircam/{name}.sf.hex"));
    let mut demux = IrcamDemuxer::new();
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
fn ircam_mux_byte_identical_to_ffmpeg() {
    for name in [
        "ircam_le_s16_mono",
        "ircam_le_s16_stereo_alt",
        "ircam_le_f32",
        "ircam_le_alaw",
        "ircam_le_s24",
    ] {
        let expected = load_hex(&format!("tests/ircam/{name}.remux.sf.hex"));
        let (mut ctx, packets) = demux_ircam(name);
        assert!(!packets.is_empty(), "{name}: no packets");

        let mut mux = IrcamMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        for p in &packets {
            mux.write_packet(&mut ctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), expected, "{name}: mux output");
    }
}

#[test]
fn ircam_mux_rejects_unsupported_codec() {
    let mut mux = IrcamMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut ctx = AVFormatContext::new("be");
    ctx.new_stream().codecpar.codec_id = AV_CODEC_ID_PCM_S16BE;
    assert_eq!(mux.write_header(&mut ctx, &mut out).unwrap_err(), -22);
}

#[test]
fn ircam_read_seek_uses_data_offset() {
    let data = load_hex("tests/ircam/ircam_le_s16_mono.sf.hex");
    let mut demux = IrcamDemuxer::new();
    let mut ctx = AVFormatContext::new("seek");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    // 1000 ticks at 1/44100 with block_align 2 and byte_rate 88200:
    // pos = 1000 * 88200 / 88200 = 1000 samples = 2000 bytes,
    // plus the 1024-byte header recorded as data_offset.
    demux.read_seek(&mut ctx, &mut io, 1000, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 1024 + 2000);
    assert_eq!(p.data(), &data[1024 + 2000..1024 + 2000 + p.size()]);
}

// ---------------------------------------------------------------------------
// AFC
// ---------------------------------------------------------------------------

const AFC_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "afc_basic",
        input: "tests/afc/afc_basic.afc.hex",
        reference: "tests/afc/afc_basic.afc.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_afc",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 44100),
            duration_ts: Some(1000),
            extradata: &[16],
            block_align: 0,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "afc_exact",
        input: "tests/afc/afc_exact.afc.hex",
        reference: "tests/afc/afc_exact.afc.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_afc",
            sample_rate: 22050,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 22050),
            duration_ts: Some(2000),
            extradata: &[16],
            block_align: 0,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "afc_past_eof",
        input: "tests/afc/afc_past_eof.afc.hex",
        reference: "tests/afc/afc_past_eof.afc.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_afc",
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 48000),
            duration_ts: Some(3000),
            extradata: &[16],
            block_align: 0,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "afc_empty",
        input: "tests/afc/afc_empty.afc.hex",
        reference: "tests/afc/afc_empty.afc.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_afc",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 44100),
            duration_ts: Some(0),
            extradata: &[16],
            block_align: 0,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "afc_hdr_only",
        input: "tests/afc/afc_hdr_only.afc.hex",
        reference: "tests/afc/afc_hdr_only.afc.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_afc",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0x3,
            time_base: AVRational::new(1, 44100),
            duration_ts: Some(10),
            extradata: &[16],
            block_align: 0,
            bits_per_coded_sample: 0,
        }),
    },
];

#[test]
fn oracle_afc_demux() {
    run_fixtures(AFC_FIXTURES, || Box::new(AfcDemuxer::new()), "afc", "AFC");
}

// ---------------------------------------------------------------------------
// ADS
// ---------------------------------------------------------------------------

const ADS_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "ads_psx",
        input: "tests/ads/ads_psx.ads.hex",
        reference: "tests/ads/ads_psx.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: Some(3528),
            extradata: &[],
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "ads_pcm_planar",
        input: "tests/ads/ads_pcm_planar.ads.hex",
        reference: "tests/ads/ads_pcm_planar.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "pcm_s16le_planar",
            sample_rate: 22050,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 22050),
            duration_ts: None,
            extradata: &[],
            block_align: 8,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "ads_psx_small",
        input: "tests/ads/ads_psx_small.ads.hex",
        reference: "tests/ads/ads_psx_small.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: None,
            extradata: &[],
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "ads_psx_mono",
        input: "tests/ads/ads_psx_mono.ads.hex",
        reference: "tests/ads/ads_psx_mono.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 44100,
            channels: 1,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: Some(112),
            extradata: &[],
            block_align: 16,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "ads_probe_short",
        input: "tests/ads/ads_probe_short.ads.hex",
        reference: "tests/ads/ads_probe_short.ads.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: Some(3528),
            extradata: &[],
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "ads_hdr_only",
        input: "tests/ads/ads_hdr_only.ads.hex",
        reference: "tests/ads/ads_hdr_only.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        stream: Some(StreamExpect {
            codec_name: "adpcm_psx",
            sample_rate: 44100,
            channels: 2,
            layout_mask: 0,
            time_base: AVRational::new(1, 44100),
            duration_ts: Some(3528),
            extradata: &[],
            block_align: 32,
            bits_per_coded_sample: 0,
        }),
    },
    Fixture {
        name: "ads_rate0",
        input: "tests/ads/ads_rate0.ads.hex",
        reference: "tests/ads/ads_rate0.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ads_chan0",
        input: "tests/ads/ads_chan0.ads.hex",
        reference: "tests/ads/ads_chan0.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ads_align0",
        input: "tests/ads/ads_align0.ads.hex",
        reference: "tests/ads/ads_align0.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ads_align_overflow",
        input: "tests/ads/ads_align_overflow.ads.hex",
        reference: "tests/ads/ads_align_overflow.ads.ffprobe.txt",
        probe: 66,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
    Fixture {
        name: "ads_trunc",
        input: "tests/ads/ads_trunc.ads.hex",
        reference: "tests/ads/ads_trunc.ads.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        stream: None,
    },
];

#[test]
fn oracle_ads_demux() {
    run_fixtures(
        ADS_FIXTURES,
        || Box::new(AdsDemuxer::new()),
        "ads",
        "Sony PS2 ADS",
    );
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

fn ircam_words(magic: [u8; 4], word4: u32, word8: u32) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&magic);
    v.extend_from_slice(&word4.to_ne_bytes());
    v.extend_from_slice(&word8.to_ne_bytes());
    v
}

#[test]
fn ircam_probe_heuristics() {
    let probe = |data: &[u8]| IrcamDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&[0x64, 0xA3, 0x01, 0x00]), 75);
    assert_eq!(probe(&[0x64, 0xA3, 0x04, 0x00]), 75);
    // first alternative ignores the words at 4/8 ...
    assert_eq!(probe(&ircam_words([0x64, 0xA3, 0x02, 0x00], 0, 0)), 75);
    // ... the second requires both to be non-zero
    assert_eq!(probe(&ircam_words([0x00, 0x02, 0xA3, 0x64], 0, 0)), 0);
    assert_eq!(probe(&ircam_words([0x00, 0x02, 0xA3, 0x64], 1, 0)), 0);
    assert_eq!(probe(&ircam_words([0x00, 0x02, 0xA3, 0x64], 0, 1)), 0);
    assert_eq!(probe(&ircam_words([0x00, 0x02, 0xA3, 0x64], 1, 1)), 75);
    // second alternative channel byte range is 1..=3
    assert_eq!(probe(&ircam_words([0x00, 0x04, 0xA3, 0x64], 1, 1)), 0);
    // first alternative channel byte range is 1..=4
    assert_eq!(probe(&ircam_words([0x64, 0xA3, 0x05, 0x00], 0, 0)), 0);
    // bad magic
    assert_eq!(probe(&ircam_words([0x11, 0x22, 0x33, 0x44], 1, 1)), 0);
}

fn ads_probe_header(data_magic: [u8; 4]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(b"SShd");
    v.extend_from_slice(&[0u8; 28]);
    v.extend_from_slice(&data_magic);
    v
}

#[test]
fn ads_probe_heuristics() {
    let probe = |data: &[u8]| AdsDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&ads_probe_header(*b"SSbd")), 66);
    assert_eq!(probe(&ads_probe_header(*b"XXXX")), 0);
    // short buffer is zero-padded
    assert_eq!(probe(b"SShd"), 0);
    // "SSbd" cut by one byte
    assert_eq!(probe(&ads_probe_header(*b"SSbd")[..35]), 0);
}

#[test]
fn afc_probe_is_zero() {
    // Upstream has no read_probe for afc.
    assert_eq!(AfcDemuxer::new().probe(b"anything at all"), 0);
    assert_eq!(AfcDemuxer::new().probe(&[]), 0);
}

#[test]
fn afc_invalid_sample_rate_keeps_default_time_base() {
    // avpriv_set_pts_info rejects 1/0; the stream keeps its default 0/1.
    let data = load_hex("tests/afc/afc_rate0.afc.hex");
    let mut demux = AfcDemuxer::new();
    let mut ctx = AVFormatContext::new("afc_rate0");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1));
    // 10 payload bytes -> one packet, then EOF.
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().size(), 10);
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );

    // Truncated header: every field reads as zero, data_end == 32 == the
    // position after the header, so the first packet read is EOF.
    let data = load_hex("tests/afc/afc_short.afc.hex");
    let mut demux = AfcDemuxer::new();
    let mut ctx = AVFormatContext::new("afc_short");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1));
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}
