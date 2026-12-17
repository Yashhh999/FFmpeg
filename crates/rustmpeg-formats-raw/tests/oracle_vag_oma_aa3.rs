//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! small audio containers ported from release/9.1 in this wave: Sony VAG,
//! Sony OpenMG OMA and ATRAC3-in-AA3.
//!
//! Fixture bytes are embedded as hex under `tests/{vag,oma,aa3}/`; the
//! matching `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev
//! time (`ffprobe -show_format -show_streams -show_packets`, forced with
//! `-f <fmt>` where the probe score is 0). Packet expectations are read back
//! from those references field by field. `real_oma_trunc.oma` is the first
//! six packets of a real Sony OpenMG sample (`samples.ffmpeg.org/oma/`) with
//! its ID3v2 tag kept intact; everything else is crafted from the C header
//! logic (none of these formats has a muxer in 9.1).
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ffprobe packet `pts`/`dts`/`duration` are partly produced by
//!   `compute_pkt_fields()` in libavformat/demux.c. The tests compare the
//!   demuxer output to the reference only where the C demuxer itself sets
//!   the field: OMA normal reads set pts = dts from the byte position, AAL
//!   reads set pts and duration. VAG sets nothing (pts/dts stay
//!   AV_NOPTS_VALUE, duration 0). AAL leaves dts unset upstream, so the
//!   reference dts is interpolation and the test expects AV_NOPTS_VALUE.
//! * The `K` flag in ffprobe output is added downstream for most audio
//!   packets; only the CORRUPT flag is compared bit for bit.
//! * AAC/MP3 OMA streams set `need_parsing = FULL_RAW`, so ffprobe reports
//!   parser output, not raw demuxer reads; those fixtures compare total
//!   payload and raw packet count instead of packet boundaries.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_ATRAC3, AV_CODEC_ID_ATRAC3AL, AV_CODEC_ID_ATRAC3P,
    AV_CODEC_ID_ATRAC3PAL, AV_CODEC_ID_ADPCM_PSX, AV_CODEC_ID_MP3, AV_CODEC_ID_NONE,
    AV_CODEC_ID_PCM_S16BE, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{Aa3Demuxer, OmaDemuxer, VagDemuxer};
use rustmpeg_util::{averror, pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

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
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }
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
    let mut format: Vec<(String, String)> = Vec::new();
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
            "[FORMAT]" => {
                format.clear();
                mode = Mode::Format;
            }
            "[/FORMAT]" => {
                r.format = std::mem::take(&mut format);
                mode = Mode::None;
            }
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
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => format.push((k.to_string(), v.to_string())),
                        _ => {}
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

fn ref_format(r: &Reference, key: &str) -> Option<String> {
    r.format
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.clone())
}

fn ref_stream(r: &Reference, key: &str) -> Option<String> {
    r.streams
        .first()
        .and_then(|s| s.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()))
}

/// Byte position and CORRUPT flag of a demuxer packet against the reference.
fn assert_packet_common(
    fmt: &str,
    idx: usize,
    p: &rustmpeg_util::AVPacket,
    rp: &RefPacket,
    time_base: rustmpeg_util::AVRational,
) {
    assert_eq!(p.stream_index, rp.stream_index, "{fmt}: pkt {idx} stream index");
    assert_eq!(p.size(), rp.size, "{fmt}: pkt {idx} size");
    match rp.pos {
        Some(pos) => assert_eq!(p.pos, pos, "{fmt}: pkt {idx} pos"),
        None => assert_eq!(p.pos, -1, "{fmt}: pkt {idx} pos (ffprobe N/A)"),
    }
    assert_eq!(
        p.flags & pkt_flag::CORRUPT != 0,
        rp.corrupt(),
        "{fmt}: pkt {idx} corrupt flag (ffprobe {:?})",
        rp.flags
    );
    assert_eq!(p.time_base, time_base, "{fmt}: pkt {idx} time base");
}

// ---------------------------------------------------------------------------
// VAG
// ---------------------------------------------------------------------------

struct VagFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    channels: i32,
    sample_rate: i32,
    block_align: i32,
    time_base: (i32, i32),
    duration: i64,
}

const VAG_FIXTURES: &[VagFixture] = &[
    VagFixture {
        name: "vag_mono_classic",
        input: "tests/vag/vag_mono_classic.vag.hex",
        reference: "tests/vag/vag_mono_classic.vag.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 1,
        sample_rate: 22050,
        block_align: 16,
        time_base: (1, 22050),
        duration: 560, // 0x140 / 16 * 28
    },
    VagFixture {
        name: "vag_stereo_classic",
        input: "tests/vag/vag_stereo_classic.vag.hex",
        reference: "tests/vag/vag_stereo_classic.vag.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 2,
        sample_rate: 44100,
        block_align: 32,
        time_base: (1, 44100),
        duration: 512, // stereo: duration stays the raw size
    },
    VagFixture {
        name: "vag_mono_big",
        input: "tests/vag/vag_mono_big.vag.hex",
        reference: "tests/vag/vag_mono_big.vag.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 1,
        sample_rate: 22050,
        block_align: 0x1000,
        time_base: (1, 22050),
        duration: 50176, // (0x4000 / 16 * 28) / 16 * 28
    },
    VagFixture {
        name: "vag_stereo_big",
        input: "tests/vag/vag_stereo_big.vag.hex",
        reference: "tests/vag/vag_stereo_big.vag.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 2,
        sample_rate: 44100,
        block_align: 0x2000,
        time_base: (1, 44100),
        duration: 28672, // stereo keeps the raw size, marker divides once
    },
    VagFixture {
        name: "vag_mono_partial",
        input: "tests/vag/vag_mono_partial.vag.hex",
        reference: "tests/vag/vag_mono_partial.vag.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 1,
        sample_rate: 22050,
        block_align: 16,
        time_base: (1, 22050),
        duration: 560,
    },
    VagFixture {
        name: "vag_mono_empty",
        input: "tests/vag/vag_mono_empty.vag.hex",
        reference: "tests/vag/vag_mono_empty.vag.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 1,
        sample_rate: 22050,
        block_align: 16,
        time_base: (1, 22050),
        duration: 0,
    },
    VagFixture {
        name: "vag_rate0",
        input: "tests/vag/vag_rate0.vag.hex",
        reference: "tests/vag/vag_rate0.vag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: (0, 1),
        duration: 0,
    },
    VagFixture {
        name: "vag_truncated",
        input: "tests/vag/vag_truncated.vag.hex",
        reference: "tests/vag/vag_truncated.vag.ffprobe.txt",
        probe: 100, // the first seven bytes still match "VAGp\0\0\0"
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        sample_rate: 0,
        block_align: 0,
        time_base: (0, 1),
        duration: 0,
    },
    VagFixture {
        name: "vag_marker_other",
        input: "tests/vag/vag_marker_other.vag.hex",
        reference: "tests/vag/vag_marker_other.vag.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 1,
        sample_rate: 8000,
        block_align: 16,
        time_base: (1, 8000),
        duration: 560,
    },
];

#[test]
fn oracle_vag_demux() {
    for f in VAG_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = VagDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "vag", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Sony PS2 VAG", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_PSX, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, f.channels,
            "{}: channels",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask (vag sets count only)", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: sample rate", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(
            st.time_base,
            rustmpeg_util::AVRational::new(f.time_base.0, f.time_base.1),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: stream duration", f.name);
        // vag.c never sets start_time.
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        let time_base = st.time_base;

        let r = parse_reference(f.reference);
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_packet_common(f.name, idx, &p, rp, time_base);
            // vag.c sets no timestamps or durations.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end",
            f.name
        );
    }
}

#[test]
fn vag_probe_heuristics() {
    assert_eq!(VagDemuxer::new().probe(b"VAGp\0\0\0"), 100);
    // Version 4 (stereo) still has three zero bytes before the 0x04.
    assert_eq!(VagDemuxer::new().probe(b"VAGp\0\0\0\x04"), 100);
    assert_eq!(VagDemuxer::new().probe(b"VAGp\0\0\x01\x00"), 0);
    assert_eq!(VagDemuxer::new().probe(b"VAGq\0\0\0"), 0);
    assert_eq!(VagDemuxer::new().probe(b"VAG"), 0);
    assert_eq!(VagDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// OMA / AA3
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PktMode {
    /// Fixed-size reads; demuxer sets pts = dts, duration 0.
    Normal,
    /// need_parsing = FULL_RAW upstream: compare totals only.
    Rechunk,
    /// "BLK" chunk reads; demuxer sets pts + duration, dts stays unset.
    Aal,
}

struct OmaFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    mask: u64,
    block_align: i32,
    bit_rate: i64,
    bits_per_coded_sample: i32,
    extradata_size: usize,
    /// ATRAC3 fake-extradata joint stereo flag (None: not an ATRAC3 stream).
    jsflag: Option<i32>,
    time_base: (i32, i32),
    packet_mode: PktMode,
    /// Raw packet count for Rechunk mode.
    raw_packets: usize,
    end: i32,
}

const OMA_ATRAC3_44K: OmaFixture = OmaFixture {
    name: "oma_atrac3_44k",
    input: "tests/oma/oma_atrac3_44k.oma.hex",
    reference: "tests/oma/oma_atrac3_44k.oma.ffprobe.txt",
    probe: 100,
    header_error: None,
    codec_id: AV_CODEC_ID_ATRAC3,
    codec_tag: 0,
    sample_rate: 44100,
    channels: 2,
    mask: 0x3,
    block_align: 192,
    bit_rate: 66150,
    bits_per_coded_sample: 0,
    extradata_size: 14,
    jsflag: Some(1),
    time_base: (1, 44100),
    packet_mode: PktMode::Normal,
    raw_packets: 0,
    end: AVERROR_EOF,
};

const OMA_FIXTURES: &[OmaFixture] = &[
    OMA_ATRAC3_44K,
    OmaFixture {
        name: "oma_atrac3_48k",
        input: "tests/oma/oma_atrac3_48k.oma.hex",
        reference: "tests/oma/oma_atrac3_48k.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 48000,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 72000,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(0),
        time_base: (1, 48000),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_atrac3_96k",
        input: "tests/oma/oma_atrac3_96k.oma.hex",
        reference: "tests/oma/oma_atrac3_96k.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 96000,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 144000,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(0),
        time_base: (1, 96000),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_atrac3_badrate",
        input: "tests/oma/oma_atrac3_badrate.oma.hex",
        reference: "tests/oma/oma_atrac3_badrate.oma.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_atrac3p",
        input: "tests/oma/oma_atrac3p.oma.hex",
        reference: "tests/oma/oma_atrac3p.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3P,
        codec_tag: 1,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 520,
        bit_rate: 89578,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_atrac3p_mono",
        input: "tests/oma/oma_atrac3p_mono.oma.hex",
        reference: "tests/oma/oma_atrac3p_mono.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3P,
        codec_tag: 1,
        sample_rate: 44100,
        channels: 1,
        mask: 0x4,
        block_align: 520,
        bit_rate: 89578,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_atrac3p_4_0",
        input: "tests/oma/oma_atrac3p_4_0.oma.hex",
        reference: "tests/oma/oma_atrac3p_4_0.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3P,
        codec_tag: 1,
        sample_rate: 44100,
        channels: 4,
        mask: 0x107,
        block_align: 520,
        bit_rate: 89578,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_atrac3p_7_1",
        input: "tests/oma/oma_atrac3p_7_1.oma.hex",
        reference: "tests/oma/oma_atrac3p_7_1.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3P,
        codec_tag: 1,
        sample_rate: 44100,
        channels: 8,
        mask: 0x63F,
        block_align: 520,
        bit_rate: 89578,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_atrac3p_ch0",
        input: "tests/oma/oma_atrac3p_ch0.oma.hex",
        reference: "tests/oma/oma_atrac3p_ch0.oma.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_lpcm",
        input: "tests/oma/oma_lpcm.oma.hex",
        reference: "tests/oma/oma_lpcm.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 4,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 1024,
        bit_rate: 1411200,
        bits_per_coded_sample: 16,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_aac",
        input: "tests/oma/oma_aac.oma.hex",
        reference: "tests/oma/oma_aac.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_AAC,
        codec_tag: 2,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 1024,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Rechunk,
        raw_packets: 2,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_mp3",
        input: "tests/oma/oma_mp3.oma.hex",
        reference: "tests/oma/oma_mp3.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_MP3,
        codec_tag: 3,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 1024,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Rechunk,
        raw_packets: 2,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_wma",
        input: "tests/oma/oma_wma.oma.hex",
        reference: "tests/oma/oma_wma.oma.ffprobe.txt",
        probe: 100,
        header_error: Some(averror(38)), // ENOSYS: unsupported codec
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_tag9",
        input: "tests/oma/oma_tag9.oma.hex",
        reference: "tests/oma/oma_tag9.oma.ffprobe.txt",
        probe: 100,
        header_error: Some(averror(38)),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_atrac3al",
        input: "tests/oma/oma_atrac3al.oma.hex",
        reference: "tests/oma/oma_atrac3al.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3AL,
        codec_tag: 34,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 4096,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Aal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_atrac3pal",
        input: "tests/oma/oma_atrac3pal.oma.hex",
        reference: "tests/oma/oma_atrac3pal.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3PAL,
        codec_tag: 33,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 4096,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Aal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_aal_badtag",
        input: "tests/oma/oma_aal_badtag.oma.hex",
        reference: "tests/oma/oma_aal_badtag.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3AL,
        codec_tag: 34,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 4096,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Aal,
        raw_packets: 0,
        end: AVERROR_INVALIDDATA,
    },
    OmaFixture {
        name: "oma_aal_trunc",
        input: "tests/oma/oma_aal_trunc.oma.hex",
        reference: "tests/oma/oma_aal_trunc.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3AL,
        codec_tag: 34,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 4096,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (1, 44100),
        packet_mode: PktMode::Aal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_id3_empty",
        input: "tests/oma/oma_id3_empty.oma.hex",
        reference: "tests/oma/oma_id3_empty.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 66150,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(1),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_id3_text",
        input: "tests/oma/oma_id3_text.oma.hex",
        reference: "tests/oma/oma_id3_text.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 66150,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(1),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_id3_two",
        input: "tests/oma/oma_id3_two.oma.hex",
        reference: "tests/oma/oma_id3_two.oma.ffprobe.txt",
        // The probe only measures the first ID3 tag, so the second tag hides
        // the EA3 header: the demuxer's own probe is 0 (ffprobe falls back to
        // the .oma extension). read_header still skips both tags.
        probe: 0,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 66150,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(1),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_id3_footer",
        input: "tests/oma/oma_id3_footer.oma.hex",
        reference: "tests/oma/oma_id3_footer.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 66150,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(1),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_id3_trunc",
        input: "tests/oma/oma_id3_trunc.oma.hex",
        reference: "tests/oma/oma_id3_trunc.oma.ffprobe.txt",
        probe: 25, // tag_len known but the EA3 header is outside the buffer
        header_error: Some(-1),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_encrypted",
        input: "tests/oma/oma_encrypted.oma.hex",
        reference: "tests/oma/oma_encrypted.oma.ffprobe.txt",
        probe: 100,
        // Documented limit: upstream decrypts with libavutil/des.c; this port
        // has no DES module and rejects encrypted input like a failed key
        // check (-1 = AVERROR(EPERM)).
        header_error: Some(-1),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_eid_neg128",
        input: "tests/oma/oma_eid_neg128.oma.hex",
        reference: "tests/oma/oma_eid_neg128.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 66150,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(1),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        name: "oma_badhdr",
        input: "tests/oma/oma_badhdr.oma.hex",
        reference: "tests/oma/oma_badhdr.oma.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_badmagic",
        input: "tests/oma/oma_badmagic.oma.hex",
        reference: "tests/oma/oma_badmagic.oma.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "oma_shorthdr",
        input: "tests/oma/oma_shorthdr.oma.hex",
        reference: "tests/oma/oma_shorthdr.oma.ffprobe.txt",
        probe: 100,
        header_error: Some(-1), // short avio_read -> -1, not INVALIDDATA
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "real_oma_trunc",
        input: "tests/oma/real_oma_trunc.oma.hex",
        reference: "tests/oma/real_oma_trunc.oma.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 384,
        bit_rate: 132300,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(0),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
];

/// Expected ATRAC3 fake extradata (the C header writes LE16s into 14 bytes).
fn atrac3_extradata(sample_rate: i32, jsflag: i32) -> Vec<u8> {
    let mut e = vec![0u8; 14];
    e[0..2].copy_from_slice(&1u16.to_le_bytes());
    e[2..6].copy_from_slice(&(sample_rate as u32).to_le_bytes());
    e[6..8].copy_from_slice(&(jsflag as u16).to_le_bytes());
    e[8..10].copy_from_slice(&(jsflag as u16).to_le_bytes());
    e[10..12].copy_from_slice(&1u16.to_le_bytes());
    e[12..14].copy_from_slice(&0u16.to_le_bytes());
    e
}

fn run_oma_fixture<D: InputFormat>(f: &OmaFixture, demux: &mut D) {
    let data = load_hex(f.input);
    assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    match demux.read_header(&mut ctx, &mut io) {
        Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
        Err(e) => {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            return;
        }
    }

    let st = &ctx.streams[0];
    // AA3 files select the OMA demuxer upstream (there is no aa3.c), so the
    // context format name is "oma" even through Aa3Demuxer.
    assert_eq!(ctx.format_name, "oma", "{}: format name", f.name);
    assert_eq!(ctx.format_long_name, "Sony OpenMG audio", "{}: long name", f.name);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
    assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{}: codec tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: sample rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
    assert_eq!(st.codecpar.ch_layout.mask, f.mask, "{}: channel mask", f.name);
    assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{}: bit rate", f.name);
    assert_eq!(
        st.codecpar.bits_per_coded_sample, f.bits_per_coded_sample,
        "{}: bits per coded sample",
        f.name
    );
    assert_eq!(st.codecpar.extradata.len(), f.extradata_size, "{}: extradata size", f.name);
    if let Some(js) = f.jsflag {
        assert_eq!(
            st.codecpar.extradata,
            atrac3_extradata(f.sample_rate, js),
            "{}: ATRAC3 extradata",
            f.name
        );
    }
    assert_eq!(
        st.time_base,
        rustmpeg_util::AVRational::new(f.time_base.0, f.time_base.1),
        "{}: time base",
        f.name
    );
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: stream duration (never set)", f.name);
    assert_eq!(st.start_time, 0, "{}: start time", f.name);
    let time_base = st.time_base;
    let codec_id = st.codecpar.codec_id;

    let r = parse_reference(f.reference);
    // Stream facts that ffprobe also prints: cross-check the table above.
    if let Some(v) = ref_format(&r, "format_name") {
        assert_eq!(v, "oma", "{}: ffprobe format name", f.name);
    }
    if let Some(v) = ref_stream(&r, "sample_rate") {
        assert_eq!(v, f.sample_rate.to_string(), "{}: ffprobe sample rate", f.name);
    }
    if let Some(v) = ref_stream(&r, "channels") {
        assert_eq!(v, f.channels.to_string(), "{}: ffprobe channels", f.name);
    }
    if let Some(v) = ref_stream(&r, "time_base") {
        if f.packet_mode != PktMode::Rechunk {
            // AAC/MP3 have no demuxer time base (0/1); ffprobe prints the
            // downstream 1/90000 default instead.
            assert_eq!(
                v,
                format!("{}/{}", f.time_base.0, f.time_base.1),
                "{}: ffprobe time base",
                f.name
            );
        }
    }
    if let Some(v) = ref_stream(&r, "bits_per_sample") {
        assert_eq!(
            v,
            f.bits_per_coded_sample.to_string(),
            "{}: ffprobe bits per sample",
            f.name
        );
    }

    match f.packet_mode {
        PktMode::Rechunk => {
            let mut total = 0usize;
            let mut count = 0usize;
            loop {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(p) => {
                        assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: rechunk pkt pts", f.name);
                        assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: rechunk pkt dts", f.name);
                        total += p.size();
                        count += 1;
                    }
                    Err(e) => {
                        assert_eq!(e, f.end, "{}: rechunk end", f.name);
                        break;
                    }
                }
            }
            let ref_total: usize = r.packets.iter().map(|p| p.size).sum();
            assert_eq!(total, ref_total, "{}: total payload", f.name);
            assert_eq!(count, f.raw_packets, "{}: raw packet count", f.name);
        }
        PktMode::Normal | PktMode::Aal => {
            for (idx, rp) in r.packets.iter().enumerate() {
                let p = demux
                    .read_packet(&mut ctx, &mut io)
                    .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
                assert_packet_common(f.name, idx, &p, rp, time_base);
                if f.packet_mode == PktMode::Aal {
                    assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
                    // aal_read_packet leaves dts unset; ffprobe interpolates it.
                    assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
                    assert_eq!(
                        p.duration,
                        rp.duration.unwrap_or(0),
                        "{}: pkt {idx} duration",
                        f.name
                    );
                    let expected_duration =
                        if codec_id == AV_CODEC_ID_ATRAC3AL { 1024 } else { 2048 };
                    assert_eq!(p.duration, expected_duration, "{}: pkt {idx} duration const", f.name);
                } else {
                    assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
                    assert_eq!(p.dts, rp.dts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} dts", f.name);
                    assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
                }
            }
            assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), f.end, "{}: end", f.name);
        }
    }
}

#[test]
fn oracle_oma_demux() {
    for f in OMA_FIXTURES {
        let mut demux = OmaDemuxer::new();
        run_oma_fixture(f, &mut demux);
    }
}

// ---------------------------------------------------------------------------
// AA3: the ATRAC3 subset of OMA (there is no separate aa3.c upstream)
// ---------------------------------------------------------------------------

const AA3_FIXTURES: &[OmaFixture] = &[
    OmaFixture {
        name: "aa3_atrac3",
        input: "tests/aa3/aa3_atrac3.aa3.hex",
        reference: "tests/aa3/aa3_atrac3.aa3.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 66150,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(1),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
    OmaFixture {
        // The Aa3Demuxer advertises ATRAC3 only; upstream's OMA demuxer
        // accepts ATRAC3+ here (documented specialization limit).
        name: "aa3_atrac3p",
        input: "tests/aa3/aa3_atrac3p.aa3.hex",
        reference: "tests/aa3/aa3_atrac3p.aa3.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        block_align: 0,
        bit_rate: 0,
        bits_per_coded_sample: 0,
        extradata_size: 0,
        jsflag: None,
        time_base: (0, 1),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: 0,
    },
    OmaFixture {
        name: "aa3_id3_atrac3",
        input: "tests/aa3/aa3_id3_atrac3.aa3.hex",
        reference: "tests/aa3/aa3_id3_atrac3.aa3.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        block_align: 192,
        bit_rate: 66150,
        bits_per_coded_sample: 0,
        extradata_size: 14,
        jsflag: Some(1),
        time_base: (1, 44100),
        packet_mode: PktMode::Normal,
        raw_packets: 0,
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_aa3_demux() {
    for f in AA3_FIXTURES {
        let mut demux = Aa3Demuxer::new();
        run_oma_fixture(f, &mut demux);
    }
}

// ---------------------------------------------------------------------------
// Probe heuristics and tables
// ---------------------------------------------------------------------------

/// Minimal EA3 header for probe checks.
fn ea3_probe_header(codec: u8) -> Vec<u8> {
    let mut h = vec![0u8; 96];
    h[0..3].copy_from_slice(b"EA3");
    h[4] = 0;
    h[5] = 96;
    h[6] = 0xff;
    h[7] = 0xff;
    h[32] = codec;
    h
}

#[test]
fn oma_probe_heuristics() {
    assert_eq!(OmaDemuxer::new().probe(&ea3_probe_header(0)), 100);
    assert_eq!(OmaDemuxer::new().probe(&ea3_probe_header(33)), 100);
    assert_eq!(OmaDemuxer::new().probe(b"EA3\0\0\x5f"), 0); // wrong header size
    assert_eq!(OmaDemuxer::new().probe(b"EA3\0\x01\x60"), 0); // buf[4] != 0
    assert_eq!(OmaDemuxer::new().probe(b"XA3\0\0\x60"), 0);
    assert_eq!(OmaDemuxer::new().probe(&[]), 0);

    // "ea3" ID3 tag in front: full score once the EA3 header is visible...
    let mut id3 = b"ea3\x03\x00\x00\x00\x00\x00\x0a".to_vec(); // tag_len 20
    id3.resize(20, 0);
    let mut full = id3.clone();
    full.extend_from_slice(&ea3_probe_header(0));
    assert_eq!(OmaDemuxer::new().probe(&full), 100);
    // ...half the extension score when it is outside the probe buffer.
    assert_eq!(OmaDemuxer::new().probe(&id3), 25);
    // A broken tag size nibble (>= 0x80) is not an ID3 header.
    let mut bad = id3.clone();
    bad[6] = 0x80;
    assert_eq!(OmaDemuxer::new().probe(&bad), 0);
}

#[test]
fn aa3_probe_is_atrac3_only() {
    assert_eq!(Aa3Demuxer::new().probe(&ea3_probe_header(0)), 100);
    assert_eq!(Aa3Demuxer::new().probe(&ea3_probe_header(1)), 0);
    assert_eq!(Aa3Demuxer::new().probe(&ea3_probe_header(34)), 0);
    assert_eq!(Aa3Demuxer::new().probe(b"EA3\0\0\x5f"), 0);
}

#[test]
fn oma_tables_match_oma_c() {
    use rustmpeg_formats_raw::oma::{codec_get_id, OMA_CODEC_TAGS, OMA_SRATE_TAB};
    assert_eq!(OMA_SRATE_TAB, [320, 441, 480, 882, 960, 0, 0, 0]);
    assert_eq!(codec_get_id(0), AV_CODEC_ID_ATRAC3);
    assert_eq!(codec_get_id(1), AV_CODEC_ID_ATRAC3P);
    assert_eq!(codec_get_id(2), AV_CODEC_ID_AAC);
    assert_eq!(codec_get_id(3), AV_CODEC_ID_MP3);
    assert_eq!(codec_get_id(4), AV_CODEC_ID_PCM_S16BE);
    assert_eq!(codec_get_id(33), AV_CODEC_ID_ATRAC3PAL);
    assert_eq!(codec_get_id(34), AV_CODEC_ID_ATRAC3AL);
    assert_eq!(codec_get_id(5), AV_CODEC_ID_NONE); // WMA has no tag entry
    assert_eq!(codec_get_id(9), AV_CODEC_ID_NONE);
    assert_eq!(OMA_CODEC_TAGS.len(), 7);
}

// ---------------------------------------------------------------------------
// Seek
// ---------------------------------------------------------------------------

#[test]
fn oma_pcm_seek_and_aal_reject() {
    // ATRAC3 44.1k: block_align 192, bit_rate 66150 -> byte_rate 8268.
    let data = load_hex(OMA_ATRAC3_44K.input);
    let mut demux = OmaDemuxer::new();
    let mut ctx = AVFormatContext::new("seek");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(demux.content_start(), 96);
    // pos = av_rescale_rnd(1024 * 8268, 1, 44100 * 192, UP) * 192 = 192.
    demux.read_seek(&mut ctx, &mut io, 1024, false).unwrap();
    assert_eq!(io.avio_tell(), 96 + 192);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 1024);
    assert_eq!(p.pos, 96 + 192);

    // AAL streams refuse seeks (-1).
    let data = load_hex("tests/oma/oma_atrac3al.oma.hex");
    let mut demux = OmaDemuxer::new();
    let mut ctx = AVFormatContext::new("seek-aal");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 1024, false), Err(-1));
}
