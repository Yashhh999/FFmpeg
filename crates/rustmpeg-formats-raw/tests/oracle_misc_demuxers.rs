//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! small audio containers ported from release/9.1: Sony MSF, PVF, Lego RSO
//! (demux + mux), SoX native (demux + mux) and Beam SIFF.
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are the real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets`, forced with
//! `-f <fmt>` where the probe score is 0). Packet expectations are read back
//! from those references field by field.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ffprobe packet `pts`/`dts` (and the audio `duration` interpolation for
//!   raw reads) are produced by `compute_pkt_fields()` in libavformat/demux.c,
//!   not by these demuxers. The tests assert the demuxers leave
//!   pts/dts = AV_NOPTS_VALUE and duration = 0, except where the C code sets
//!   them (SIFF audio `duration`, SIFF video key flag).
//! * The `K` flag in ffprobe output is added downstream for most audio
//!   packets; only the CORRUPT flag is compared bit for bit.
//! * MSF codec 7 (MP3) sets `need_parsing`, so ffprobe reports parser
//!   output, not raw demuxer reads; that fixture compares total payload and
//!   packet count instead of packet boundaries.
//!
//! Provenance: RSO/SoX fixtures are genuine FFmpeg 9.1 muxer output (those
//! formats have muxers); MSF/PVF/SIFF have no muxer in 9.1 and are crafted
//! from the C header logic. The FATE SIFF sample was used during development
//! but is too large to embed.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_WAV, AV_CODEC_ID_ADPCM_PSX, AV_CODEC_ID_ATRAC3, AV_CODEC_ID_MP3,
    AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_S24BE,
    AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_S32LE, AV_CODEC_ID_PCM_S64BE, AV_CODEC_ID_PCM_S8,
    AV_CODEC_ID_PCM_U8, AV_CODEC_ID_VB, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{MsfDemuxer, PvfDemuxer, RsoDemuxer, RsoMuxer, SiffDemuxer, SoxDemuxer, SoxMuxer};
use rustmpeg_util::{pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA};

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

/// Compare a demuxer packet against the ffprobe reference packet.
fn assert_packet(
    fmt: &str,
    p: &rustmpeg_util::AVPacket,
    rp: &RefPacket,
    time_base: rustmpeg_util::AVRational,
) {
    assert_eq!(p.stream_index, rp.stream_index, "{fmt}: stream index");
    assert_eq!(p.size(), rp.size, "{fmt}: size");
    match rp.pos {
        Some(pos) => assert_eq!(p.pos, pos, "{fmt}: pos"),
        None => assert_eq!(p.pos, -1, "{fmt}: pos (ffprobe N/A)"),
    }
    assert_eq!(
        p.flags & pkt_flag::CORRUPT != 0,
        rp.corrupt(),
        "{fmt}: corrupt flag (ffprobe {:?})",
        rp.flags
    );
    assert_eq!(p.pts, rustmpeg_util::AV_NOPTS_VALUE, "{fmt}: pts left to demux.c");
    assert_eq!(p.dts, rustmpeg_util::AV_NOPTS_VALUE, "{fmt}: dts left to demux.c");
    assert_eq!(p.time_base, time_base, "{fmt}: packet time base");
}

// ---------------------------------------------------------------------------
// MSF
// ---------------------------------------------------------------------------

struct MsfFixture {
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
    time_base: (i32, i32),
    duration: i64,
    /// ffprobe reports parser output for MSF codec 7; compare totals only.
    parser_rechunks: bool,
    expected_packets: usize,
    end: i32,
}

const MSF_FIXTURES: &[MsfFixture] = &[
    MsfFixture {
        name: "msf_pcm16be_stereo",
        input: "tests/msf/msf_pcm16be_stereo.msf.hex",
        reference: "tests/msf/msf_pcm16be_stereo.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0,
        time_base: (1, 44100),
        duration: 1024,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        name: "msf_pcm16le_mono",
        input: "tests/msf/msf_pcm16le_mono.msf.hex",
        reference: "tests/msf/msf_pcm16le_mono.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        time_base: (1, 8000),
        duration: 512,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        name: "msf_adpcm_psx",
        input: "tests/msf/msf_adpcm_psx.msf.hex",
        reference: "tests/msf/msf_adpcm_psx.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        codec_tag: 0,
        sample_rate: 48000,
        channels: 2,
        mask: 0,
        time_base: (1, 48000),
        duration: 3584,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        name: "msf_atrac3_c4",
        input: "tests/msf/msf_atrac3_c4.msf.hex",
        reference: "tests/msf/msf_atrac3_c4.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0,
        time_base: (1, 44100),
        duration: 10240,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        name: "msf_atrac3_c5",
        input: "tests/msf/msf_atrac3_c5.msf.hex",
        reference: "tests/msf/msf_atrac3_c5.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 22050,
        channels: 1,
        mask: 0,
        time_base: (1, 22050),
        duration: 2048,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        name: "msf_atrac3_c6",
        input: "tests/msf/msf_atrac3_c6.msf.hex",
        reference: "tests/msf/msf_atrac3_c6.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 32000,
        channels: 1,
        mask: 0,
        time_base: (1, 32000),
        duration: 2048,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        // channels > UINT16_MAX / 2048 -> INVALIDDATA after the stream exists.
        name: "msf_atrac3_ch32",
        input: "tests/msf/msf_atrac3_ch32.msf.hex",
        reference: "tests/msf/msf_atrac3_ch32.ffprobe.txt",
        probe: 66,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        time_base: (0, 1),
        duration: 0,
        parser_rechunks: false,
        expected_packets: 0,
        end: 0,
    },
    MsfFixture {
        // need_parsing = FULL_RAW: ffprobe packetisation comes from the parser.
        name: "msf_mp3",
        input: "tests/msf/msf_mp3.msf.hex",
        reference: "tests/msf/msf_mp3.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_MP3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0,
        time_base: (1, 44100),
        duration: 1152,
        parser_rechunks: true,
        expected_packets: 3,
        end: AVERROR_EOF,
    },
    MsfFixture {
        name: "msf_mp3_lowrate",
        input: "tests/msf/msf_mp3_lowrate.msf.hex",
        reference: "tests/msf/msf_mp3_lowrate.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_MP3,
        codec_tag: 0,
        sample_rate: 22050,
        channels: 1,
        mask: 0,
        time_base: (1, 22050),
        duration: 576,
        parser_rechunks: true,
        expected_packets: 1,
        end: AVERROR_EOF,
    },
    MsfFixture {
        name: "msf_codec2",
        input: "tests/msf/msf_codec2.msf.hex",
        reference: "tests/msf/msf_codec2.ffprobe.txt",
        probe: 66,
        header_error: Some(rustmpeg_util::AVERROR_PATCHWELCOME),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        time_base: (0, 1),
        duration: 0,
        parser_rechunks: false,
        expected_packets: 0,
        end: 0,
    },
    MsfFixture {
        // codec > 16: probe score drops to AVPROBE_SCORE_MAX / 5.
        name: "msf_unknown_codec",
        input: "tests/msf/msf_unknown_codec.msf.hex",
        reference: "tests/msf/msf_unknown_codec.ffprobe.txt",
        probe: 20,
        header_error: Some(rustmpeg_util::AVERROR_PATCHWELCOME),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        time_base: (0, 1),
        duration: 0,
        parser_rechunks: false,
        expected_packets: 0,
        end: 0,
    },
    MsfFixture {
        name: "msf_bad_channels",
        input: "tests/msf/msf_bad_channels.msf.hex",
        reference: "tests/msf/msf_bad_channels.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        time_base: (0, 1),
        duration: 0,
        parser_rechunks: false,
        expected_packets: 0,
        end: 0,
    },
    MsfFixture {
        name: "msf_bad_rate",
        input: "tests/msf/msf_bad_rate.msf.hex",
        reference: "tests/msf/msf_bad_rate.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        time_base: (0, 1),
        duration: 0,
        parser_rechunks: false,
        expected_packets: 0,
        end: 0,
    },
    MsfFixture {
        name: "msf_hdr_only",
        input: "tests/msf/msf_hdr_only.msf.hex",
        reference: "tests/msf/msf_hdr_only.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        time_base: (1, 8000),
        duration: 50,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        // only 6 header bytes: the rb32 reads return zeros -> channels 0.
        name: "msf_truncated_header",
        input: "tests/msf/msf_truncated_header.msf.hex",
        reference: "tests/msf/msf_truncated_header.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        mask: 0,
        time_base: (0, 1),
        duration: 0,
        parser_rechunks: false,
        expected_packets: 0,
        end: 0,
    },
    MsfFixture {
        // last av_get_packet read is short -> CORRUPT flag kept by msf.c.
        name: "msf_packet_partial",
        input: "tests/msf/msf_packet_partial.msf.hex",
        reference: "tests/msf/msf_packet_partial.ffprobe.txt",
        probe: 66,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        time_base: (1, 8000),
        duration: 256,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
    MsfFixture {
        // "MSX" magic: probe 0, but the demuxer itself does not check it.
        name: "msf_magic_bad",
        input: "tests/msf/msf_magic_bad.msf.hex",
        reference: "tests/msf/msf_magic_bad.ffprobe.txt",
        probe: 0,
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        time_base: (1, 8000),
        duration: 50,
        parser_rechunks: false,
        expected_packets: 0,
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_msf_demux() {
    for f in MSF_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = MsfDemuxer::new();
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

        assert_eq!(ctx.format_name, "msf", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Sony PS3 MSF", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: sample rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, f.mask, "{}: channel mask", f.name);
        assert_eq!(
            st.time_base,
            rustmpeg_util::AVRational::new(f.time_base.0, f.time_base.1),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: stream duration", f.name);
        let time_base = st.time_base;

        let r = parse_reference(f.reference);
        if f.parser_rechunks {
            let mut total = 0usize;
            let mut count = 0usize;
            loop {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(p) => {
                        total += p.size();
                        count += 1;
                    }
                    Err(e) => {
                        assert_eq!(e, f.end, "{}: end error", f.name);
                        break;
                    }
                }
            }
            let ref_total: usize = r.packets.iter().map(|p| p.size).sum();
            assert_eq!(total, ref_total, "{}: total payload", f.name);
            assert_eq!(count, f.expected_packets, "{}: raw packet count", f.name);
        } else {
            for (idx, rp) in r.packets.iter().enumerate() {
                let p = demux
                    .read_packet(&mut ctx, &mut io)
                    .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
                assert_packet(f.name, &p, rp, time_base);
                assert_eq!(p.duration, 0, "{}: packet {idx} duration", f.name);
            }
            assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), f.end, "{}: end", f.name);
        }
    }
}

#[test]
fn msf_probe_heuristics() {
    let hdr = |codec: u32, channels: u32, rate: u32| {
        let mut b = b"MSF\x00".to_vec();
        b.extend_from_slice(&codec.to_be_bytes());
        b.extend_from_slice(&channels.to_be_bytes());
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(&rate.to_be_bytes());
        b
    };
    assert_eq!(MsfDemuxer::new().probe(&hdr(0, 1, 8000)), 66);
    assert_eq!(MsfDemuxer::new().probe(&hdr(16, 1, 8000)), 66);
    assert_eq!(MsfDemuxer::new().probe(&hdr(17, 1, 8000)), 20);
    assert_eq!(MsfDemuxer::new().probe(&hdr(0, 0, 8000)), 0);
    assert_eq!(MsfDemuxer::new().probe(&hdr(0, 1, 0)), 0);
    assert_eq!(MsfDemuxer::new().probe(b"MSX"), 0);
    // The probe buffer is zero padded upstream: short "MSF" still reads words 0.
    assert_eq!(MsfDemuxer::new().probe(b"MSF"), 0);
    assert_eq!(MsfDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// PVF
// ---------------------------------------------------------------------------

struct PvfFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    header_error: Option<i32>,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    time_base: (i32, i32),
    block_align: i32,
    bits: i32,
    /// Error after the last ffprobe packet (bps = 1 gives block_align 0 ->
    /// ff_pcm_read_packet returns AVERROR(EINVAL)).
    end: i32,
}

const PVF_FIXTURES: &[PvfFixture] = &[
    PvfFixture {
        name: "pvf_s16be_stereo",
        input: "tests/pvf/pvf_s16be_stereo.pvf.hex",
        reference: "tests/pvf/pvf_s16be_stereo.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 44100,
        channels: 2,
        time_base: (1, 44100),
        block_align: 4,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        // bps 8 -> ff_get_pcm_codec_id(8, 0, 1, 0xFFFF) = PCM_S8 (signed!).
        name: "pvf_u8_mono",
        input: "tests/pvf/pvf_u8_mono.pvf.hex",
        reference: "tests/pvf/pvf_u8_mono.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S8,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 1,
        bits: 8,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_s24be_stereo",
        input: "tests/pvf/pvf_s24be_stereo.pvf.hex",
        reference: "tests/pvf/pvf_s24be_stereo.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S24BE,
        sample_rate: 48000,
        channels: 2,
        time_base: (1, 48000),
        block_align: 6,
        bits: 24,
        end: AVERROR_EOF,
    },
    PvfFixture {
        // 12 bits rounds up to a 16-bit codec, block_align stays 12*ch/8.
        name: "pvf_bps12",
        input: "tests/pvf/pvf_bps12.pvf.hex",
        reference: "tests/pvf/pvf_bps12.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 1,
        bits: 12,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_bps20",
        input: "tests/pvf/pvf_bps20.pvf.hex",
        reference: "tests/pvf/pvf_bps20.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S24BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 2,
        bits: 20,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_bps32",
        input: "tests/pvf/pvf_bps32.pvf.hex",
        reference: "tests/pvf/pvf_bps32.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 4,
        bits: 32,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_bps64",
        input: "tests/pvf/pvf_bps64.pvf.hex",
        reference: "tests/pvf/pvf_bps64.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S64BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 8,
        bits: 64,
        end: AVERROR_EOF,
    },
    PvfFixture {
        // bps > 64 -> ff_get_pcm_codec_id returns NONE, header still succeeds.
        name: "pvf_bps65",
        input: "tests/pvf/pvf_bps65.pvf.hex",
        reference: "tests/pvf/pvf_bps65.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_NONE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 8,
        bits: 65,
        end: AVERROR_EOF,
    },
    PvfFixture {
        // block_align = 1*1/8 = 0 -> ff_pcm_default_packet_size EINVAL.
        name: "pvf_bps1",
        input: "tests/pvf/pvf_bps1.pvf.hex",
        reference: "tests/pvf/pvf_bps1.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S8,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 0,
        bits: 1,
        end: -22,
    },
    PvfFixture {
        name: "pvf_bad_channels0",
        input: "tests/pvf/pvf_bad_channels0.pvf.hex",
        reference: "tests/pvf/pvf_bad_channels0.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        name: "pvf_bad_channels513",
        input: "tests/pvf/pvf_bad_channels513.pvf.hex",
        reference: "tests/pvf/pvf_bad_channels513.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        name: "pvf_bad_rate0",
        input: "tests/pvf/pvf_bad_rate0.pvf.hex",
        reference: "tests/pvf/pvf_bad_rate0.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        name: "pvf_bad_bps0",
        input: "tests/pvf/pvf_bad_bps0.pvf.hex",
        reference: "tests/pvf/pvf_bad_bps0.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        name: "pvf_garbage_line",
        input: "tests/pvf/pvf_garbage_line.pvf.hex",
        reference: "tests/pvf/pvf_garbage_line.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        name: "pvf_short_line",
        input: "tests/pvf/pvf_short_line.pvf.hex",
        reference: "tests/pvf/pvf_short_line.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        // ff_get_line stops storing after maxlen-1 = 31 chars.
        name: "pvf_long_line",
        input: "tests/pvf/pvf_long_line.pvf.hex",
        reference: "tests/pvf/pvf_long_line.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        name: "pvf_crlf",
        input: "tests/pvf/pvf_crlf.pvf.hex",
        reference: "tests/pvf/pvf_crlf.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 2,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        // lone '\r': the following payload byte is pushed back.
        name: "pvf_cr_only",
        input: "tests/pvf/pvf_cr_only.pvf.hex",
        reference: "tests/pvf/pvf_cr_only.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 2,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_no_newline_eof",
        input: "tests/pvf/pvf_no_newline_eof.pvf.hex",
        reference: "tests/pvf/pvf_no_newline_eof.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 2,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_hdr_only",
        input: "tests/pvf/pvf_hdr_only.pvf.hex",
        reference: "tests/pvf/pvf_hdr_only.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 2,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_spaces",
        input: "tests/pvf/pvf_spaces.pvf.hex",
        reference: "tests/pvf/pvf_spaces.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 44100,
        channels: 2,
        time_base: (1, 44100),
        block_align: 4,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_plus_sign",
        input: "tests/pvf/pvf_plus_sign.pvf.hex",
        reference: "tests/pvf/pvf_plus_sign.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 44100,
        channels: 2,
        time_base: (1, 44100),
        block_align: 4,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_negative",
        input: "tests/pvf/pvf_negative.pvf.hex",
        reference: "tests/pvf/pvf_negative.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bits: 0,
        end: 0,
    },
    PvfFixture {
        // sscanf stops after three conversions; trailing text is ignored.
        name: "pvf_extra_line",
        input: "tests/pvf/pvf_extra_line.pvf.hex",
        reference: "tests/pvf/pvf_extra_line.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 2,
        bits: 16,
        end: AVERROR_EOF,
    },
    PvfFixture {
        name: "pvf_max_rate",
        input: "tests/pvf/pvf_max_rate.pvf.hex",
        reference: "tests/pvf/pvf_max_rate.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        sample_rate: i32::MAX,
        channels: 1,
        time_base: (1, i32::MAX),
        block_align: 2,
        bits: 16,
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_pvf_demux() {
    for f in PVF_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = PvfDemuxer::new();
        assert_eq!(demux.probe(&data), 100, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "pvf", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "PVF (Portable Voice Format)", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: sample rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{}: bits per coded sample", f.name);
        assert_eq!(
            st.time_base,
            rustmpeg_util::AVRational::new(f.time_base.0, f.time_base.1),
            "{}: time base",
            f.name
        );
        // pvfdec.c never touches AVStream.duration.
        assert_eq!(st.duration, rustmpeg_util::AV_NOPTS_VALUE, "{}: stream duration", f.name);
        let time_base = st.time_base;

        let r = parse_reference(f.reference);
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_packet(f.name, &p, rp, time_base);
            assert_eq!(p.duration, 0, "{}: packet {idx} duration", f.name);
            assert_eq!(p.flags, 0, "{}: packet {idx} flags (pcm clears CORRUPT)", f.name);
        }
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), f.end, "{}: end", f.name);
    }
}

#[test]
fn pvf_probe_heuristics() {
    assert_eq!(PvfDemuxer::new().probe(b"PVF1\n"), 100);
    assert_eq!(PvfDemuxer::new().probe(b"PVF1\n123 456 789\n"), 100);
    // Zero-padded probe buffer: 4 bytes are "PVF1\0", not "PVF1\n".
    assert_eq!(PvfDemuxer::new().probe(b"PVF1"), 0);
    assert_eq!(PvfDemuxer::new().probe(b"PVF1\r"), 0);
    assert_eq!(PvfDemuxer::new().probe(b"PVF2\n"), 0);
    assert_eq!(PvfDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// RSO
// ---------------------------------------------------------------------------

struct RsoFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    header_error: Option<i32>,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    time_base: (i32, i32),
    duration: i64,
    end: i32,
}

const RSO_FIXTURES: &[RsoFixture] = &[
    RsoFixture {
        name: "rso_u8_mono_8k",
        input: "tests/rso/rso_u8_mono_8k.rso.hex",
        reference: "tests/rso/rso_u8_mono_8k.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0x0100,
        sample_rate: 8000,
        time_base: (1, 8000),
        duration: 3000,
        end: AVERROR_EOF,
    },
    RsoFixture {
        name: "rso_u8_mono_44k1",
        input: "tests/rso/rso_u8_mono_44k1.rso.hex",
        reference: "tests/rso/rso_u8_mono_44k1.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0x0100,
        sample_rate: 44100,
        time_base: (1, 44100),
        duration: 5000,
        end: AVERROR_EOF,
    },
    RsoFixture {
        name: "rso_u8_empty",
        input: "tests/rso/rso_u8_empty.rso.hex",
        reference: "tests/rso/rso_u8_empty.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0x0100,
        sample_rate: 8000,
        time_base: (1, 8000),
        duration: 0,
        end: AVERROR_EOF,
    },
    RsoFixture {
        name: "rso_u8_exact_512",
        input: "tests/rso/rso_u8_exact_512.rso.hex",
        reference: "tests/rso/rso_u8_exact_512.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0x0100,
        sample_rate: 8000,
        time_base: (1, 8000),
        duration: 1024,
        end: AVERROR_EOF,
    },
    RsoFixture {
        // avpriv_set_pts_info(1, 0) is rejected -> time_base stays 0/1.
        name: "rso_rate0",
        input: "tests/rso/rso_rate0.rso.hex",
        reference: "tests/rso/rso_rate0.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0x0100,
        sample_rate: 0,
        time_base: (0, 1),
        duration: 100,
        end: AVERROR_EOF,
    },
    RsoFixture {
        name: "rso_adpcm_tag",
        input: "tests/rso/rso_adpcm_tag.rso.hex",
        reference: "tests/rso/rso_adpcm_tag.ffprobe.txt",
        header_error: Some(rustmpeg_util::AVERROR_PATCHWELCOME),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        time_base: (0, 1),
        duration: 0,
        end: 0,
    },
    RsoFixture {
        name: "rso_unknown_tag",
        input: "tests/rso/rso_unknown_tag.rso.hex",
        reference: "tests/rso/rso_unknown_tag.ffprobe.txt",
        header_error: Some(rustmpeg_util::AVERROR_PATCHWELCOME),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        time_base: (0, 1),
        duration: 0,
        end: 0,
    },
    RsoFixture {
        name: "rso_odd_tag",
        input: "tests/rso/rso_odd_tag.rso.hex",
        reference: "tests/rso/rso_odd_tag.ffprobe.txt",
        header_error: Some(rustmpeg_util::AVERROR_PATCHWELCOME),
        codec_id: 0,
        codec_tag: 0,
        sample_rate: 0,
        time_base: (0, 1),
        duration: 0,
        end: 0,
    },
    RsoFixture {
        name: "rso_hdr_only",
        input: "tests/rso/rso_hdr_only.rso.hex",
        reference: "tests/rso/rso_hdr_only.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0x0100,
        sample_rate: 8000,
        time_base: (1, 8000),
        duration: 0,
        end: AVERROR_EOF,
    },
    RsoFixture {
        // 2 bytes: id ok, the rest reads 0 at EOF -> rate 0, time base 0/1.
        name: "rso_truncated",
        input: "tests/rso/rso_truncated.rso.hex",
        reference: "tests/rso/rso_truncated.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 0x0100,
        sample_rate: 0,
        time_base: (0, 1),
        duration: 0,
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_rso_demux() {
    for f in RSO_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = RsoDemuxer::new();
        // No read_probe upstream: RSO is only selected by extension.
        assert_eq!(demux.probe(&data), 0, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "rso", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Lego Mindstorms RSO", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: sample rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, 0x4, "{}: mono mask", f.name);
        assert_eq!(st.codecpar.block_align, 1, "{}: block align", f.name);
        assert_eq!(
            st.time_base,
            rustmpeg_util::AVRational::new(f.time_base.0, f.time_base.1),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: stream duration", f.name);
        let time_base = st.time_base;

        let r = parse_reference(f.reference);
        if matches!(f.name, "rso_rate0" | "rso_truncated") {
            // sample rate 0: ffprobe aborts when opening the pcm decoder and
            // never reads a packet, so the reference cannot cover the packet
            // loop. Check the demuxer's own sequence: all payload bytes come
            // out and then EOF.
            let mut total = 0usize;
            loop {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(p) => {
                        assert_eq!(p.flags, 0, "{}: flags", f.name);
                        total += p.size();
                    }
                    Err(e) => {
                        assert_eq!(e, AVERROR_EOF, "{}: end", f.name);
                        break;
                    }
                }
            }
            assert_eq!(total, data.len().saturating_sub(8), "{}: payload bytes", f.name);
            continue;
        }
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_packet(f.name, &p, rp, time_base);
            assert_eq!(p.duration, 0, "{}: packet {idx} duration", f.name);
            assert_eq!(p.flags, 0, "{}: packet {idx} flags", f.name);
        }
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), f.end, "{}: end", f.name);
    }
}

#[test]
fn rso_muxer_is_byte_exact_with_ffmpeg() {
    // The reference files are real FFmpeg 9.1 rso muxer output; feed the same
    // payload through the port in odd chunks (the muxer is a raw writer).
    let cases = [
        ("tests/rso/rso_u8_mono_8k.rso.hex", 8000, 3000usize),
        ("tests/rso/rso_u8_mono_44k1.rso.hex", 44100, 5000),
        ("tests/rso/rso_u8_empty.rso.hex", 8000, 0),
        ("tests/rso/rso_u8_exact_512.rso.hex", 8000, 1024),
    ];
    for (path, rate, payload_len) in cases {
        let data = load_hex(path);
        let mut io = MemoryIo::new_writable();
        let mut ctx = AVFormatContext::new("out.rso");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
            st.codecpar.codec_tag = 0x0100;
            st.codecpar.sample_rate = rate;
            st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
                mask: 0x4,
                nb_channels: 1,
            };
        }
        let mut mux = RsoMuxer::new();
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(io.avio_tell(), 8);
        let payload = &data[8..];
        assert_eq!(payload.len(), payload_len);
        for chunk in payload.chunks(700) {
            let pkt = rustmpeg_util::AVPacket::new(chunk);
            mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        }
        mux.write_trailer_seekable(&mut io).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(io.into_bytes(), data, "{path}: byte exact");
    }
}

#[test]
fn rso_muxer_error_paths() {
    let mut m = RsoMuxer::new();
    let mut io = MemoryIo::new_writable();
    let mut ctx = AVFormatContext::new("x.rso");
    // Upstream would dereference streams[0]; the port reports INVALIDDATA.
    assert_eq!(m.write_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
    st.codecpar.codec_tag = 0;
    st.codecpar.sample_rate = 8000;
    st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
        mask: 0x4,
        nb_channels: 1,
    };
    // codec_tag 0 -> INVALIDDATA
    assert_eq!(m.write_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

    ctx.streams[0].codecpar.codec_tag = 0x0100;
    ctx.streams[0].codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
        mask: 0x3,
        nb_channels: 2,
    };
    // stereo -> INVALIDDATA
    assert_eq!(m.write_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

    ctx.streams[0].codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
        mask: 0x4,
        nb_channels: 1,
    };
    ctx.streams[0].codecpar.sample_rate = 1 << 16;
    // rate >= 65536 -> INVALIDDATA
    assert_eq!(m.write_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

    ctx.streams[0].codecpar.sample_rate = 8000;
    ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_WAV;
    ctx.streams[0].codecpar.codec_tag = 0x0101;
    // ADPCM in RSO -> PATCHWELCOME
    assert_eq!(
        m.write_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );
}

#[test]
fn rso_codec_tag_table() {
    use rustmpeg_formats_raw::rso::{codec_get_id, codec_get_tag};
    assert_eq!(codec_get_id(0x0100), AV_CODEC_ID_PCM_U8);
    assert_eq!(codec_get_id(0x0101), AV_CODEC_ID_ADPCM_IMA_WAV);
    assert_eq!(codec_get_id(0x0102), AV_CODEC_ID_NONE);
    assert_eq!(codec_get_tag(AV_CODEC_ID_PCM_U8), 0x0100);
    assert_eq!(codec_get_tag(AV_CODEC_ID_ADPCM_IMA_WAV), 0x0101);
    assert_eq!(codec_get_tag(AV_CODEC_ID_MP3), 0);
}

// ---------------------------------------------------------------------------
// SoX
// ---------------------------------------------------------------------------

struct SoxFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    header_error: Option<i32>,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    time_base: (i32, i32),
    block_align: i32,
    bit_rate: i64,
    comment: Option<&'static str>,
    end: i32,
}

const SOX_FIXTURES: &[SoxFixture] = &[
    SoxFixture {
        name: "sox_s32le_mono_8k",
        input: "tests/sox/sox_s32le_mono_8k.sox.hex",
        reference: "tests/sox/sox_s32le_mono_8k.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 4,
        bit_rate: 256000,
        comment: None,
        end: AVERROR_EOF,
    },
    SoxFixture {
        name: "sox_s32le_stereo_44k1",
        input: "tests/sox/sox_s32le_stereo_44k1.sox.hex",
        reference: "tests/sox/sox_s32le_stereo_44k1.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        sample_rate: 44100,
        channels: 2,
        time_base: (1, 44100),
        block_align: 8,
        bit_rate: 2822400,
        comment: None,
        end: AVERROR_EOF,
    },
    SoxFixture {
        name: "sox_s32le_comment",
        input: "tests/sox/sox_s32le_comment.sox.hex",
        reference: "tests/sox/sox_s32le_comment.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 4,
        bit_rate: 256000,
        comment: Some("hello sox"),
        end: AVERROR_EOF,
    },
    SoxFixture {
        name: "sox_s32be_mono_8k",
        input: "tests/sox/sox_s32be_mono_8k.sox.hex",
        reference: "tests/sox/sox_s32be_mono_8k.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32BE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 4,
        bit_rate: 256000,
        comment: None,
        end: AVERROR_EOF,
    },
    SoxFixture {
        name: "sox_s32le_empty",
        input: "tests/sox/sox_s32le_empty.sox.hex",
        reference: "tests/sox/sox_s32le_empty.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 4,
        bit_rate: 256000,
        comment: None,
        end: AVERROR_EOF,
    },
    SoxFixture {
        // fractional sample rate is truncated to int.
        name: "sox_fractional_rate",
        input: "tests/sox/sox_fractional_rate.sox.hex",
        reference: "tests/sox/sox_fractional_rate.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 4,
        bit_rate: 256000,
        comment: None,
        end: AVERROR_EOF,
    },
    SoxFixture {
        // header_size 36 > 28: the demuxer skips the extra 8 bytes.
        name: "sox_extra_skip",
        input: "tests/sox/sox_extra_skip.sox.hex",
        reference: "tests/sox/sox_extra_skip.ffprobe.txt",
        header_error: None,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        sample_rate: 8000,
        channels: 1,
        time_base: (1, 8000),
        block_align: 4,
        bit_rate: 256000,
        comment: None,
        end: AVERROR_EOF,
    },
    SoxFixture {
        name: "sox_nan_rate",
        input: "tests/sox/sox_nan_rate.sox.hex",
        reference: "tests/sox/sox_nan_rate.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_inf_rate",
        input: "tests/sox/sox_inf_rate.sox.hex",
        reference: "tests/sox/sox_inf_rate.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_neg_rate",
        input: "tests/sox/sox_neg_rate.sox.hex",
        reference: "tests/sox/sox_neg_rate.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_bad_align",
        input: "tests/sox/sox_bad_align.sox.hex",
        reference: "tests/sox/sox_bad_align.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_hdr_lt_fixed",
        input: "tests/sox/sox_hdr_lt_fixed.sox.hex",
        reference: "tests/sox/sox_hdr_lt_fixed.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_channels0",
        input: "tests/sox/sox_channels0.sox.hex",
        reference: "tests/sox/sox_channels0.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_channels65536",
        input: "tests/sox/sox_channels65536.sox.hex",
        reference: "tests/sox/sox_channels65536.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_comment_truncated",
        input: "tests/sox/sox_comment_truncated.sox.hex",
        reference: "tests/sox/sox_comment_truncated.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_comment_huge",
        input: "tests/sox/sox_comment_huge.sox.hex",
        reference: "tests/sox/sox_comment_huge.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
    SoxFixture {
        name: "sox_be_hdr_short",
        input: "tests/sox/sox_be_hdr_short.sox.hex",
        reference: "tests/sox/sox_be_hdr_short.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        time_base: (0, 1),
        block_align: 0,
        bit_rate: 0,
        comment: None,
        end: 0,
    },
];

#[test]
fn oracle_sox_demux() {
    for f in SOX_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = SoxDemuxer::new();
        // sox_probe checks the native word at offset 24 (the channel count):
        // zero channels and the 8-byte big-endian stub fail the probe.
        let probe = match f.name {
            "sox_channels0" | "sox_be_hdr_short" => 0,
            _ => 100,
        };
        assert_eq!(demux.probe(&data), probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "sox", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "SoX (Sound eXchange) native", "{}: long name", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{}: sample rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 32, "{}: bits per coded sample", f.name);
        assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{}: bit rate", f.name);
        assert_eq!(
            st.time_base,
            rustmpeg_util::AVRational::new(f.time_base.0, f.time_base.1),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, rustmpeg_util::AV_NOPTS_VALUE, "{}: stream duration", f.name);
        match f.comment {
            Some(c) => assert_eq!(demux.comment.as_deref(), Some(c.as_bytes()), "{}: comment", f.name),
            None => assert_eq!(demux.comment, None, "{}: comment", f.name),
        }
        let time_base = st.time_base;

        let r = parse_reference(f.reference);
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_packet(f.name, &p, rp, time_base);
            assert_eq!(p.duration, 0, "{}: packet {idx} duration", f.name);
            assert_eq!(p.flags, 0, "{}: packet {idx} flags", f.name);
        }
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), f.end, "{}: end", f.name);
    }
}

#[test]
fn sox_muxer_is_byte_exact_with_ffmpeg() {
    struct MuxCase {
        path: &'static str,
        codec_id: i32,
        sample_rate: i32,
        channels: i32,
        comment: Option<&'static str>,
    }
    let cases = [
        MuxCase { path: "tests/sox/sox_s32le_mono_8k.sox.hex", codec_id: AV_CODEC_ID_PCM_S32LE, sample_rate: 8000, channels: 1, comment: None },
        MuxCase { path: "tests/sox/sox_s32le_stereo_44k1.sox.hex", codec_id: AV_CODEC_ID_PCM_S32LE, sample_rate: 44100, channels: 2, comment: None },
        MuxCase { path: "tests/sox/sox_s32le_comment.sox.hex", codec_id: AV_CODEC_ID_PCM_S32LE, sample_rate: 8000, channels: 1, comment: Some("hello sox") },
        MuxCase { path: "tests/sox/sox_s32be_mono_8k.sox.hex", codec_id: AV_CODEC_ID_PCM_S32BE, sample_rate: 8000, channels: 1, comment: None },
        MuxCase { path: "tests/sox/sox_s32le_empty.sox.hex", codec_id: AV_CODEC_ID_PCM_S32LE, sample_rate: 8000, channels: 1, comment: None },
    ];
    for c in cases {
        let data = load_hex(c.path);
        // Parse the reference header size to find the payload start.
        let (header_size, le) = if &data[..4] == b".SoX" {
            (u32::from_le_bytes([data[4], data[5], data[6], data[7]]), true)
        } else {
            (u32::from_be_bytes([data[4], data[5], data[6], data[7]]), false)
        };
        let payload_start = (header_size as usize) + 4;

        let mut io = MemoryIo::new_writable();
        let mut ctx = AVFormatContext::new("out.sox");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = c.codec_id;
            st.codecpar.sample_rate = c.sample_rate;
            st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
                mask: if c.channels == 1 { 0x4 } else { 0x3 },
                nb_channels: c.channels,
            };
        }
        let mut mux = match c.comment {
            Some(comment) => SoxMuxer::new().with_comment(comment.as_bytes()),
            None => SoxMuxer::new(),
        };
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(io.avio_tell() as usize, payload_start);
        for chunk in data[payload_start..].chunks(997) {
            let pkt = rustmpeg_util::AVPacket::new(chunk);
            mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        }
        mux.write_trailer_seekable(&mut io).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        assert_eq!(out, data, "{}: byte exact (le={le})", c.path);
    }
}

#[test]
fn sox_muxer_error_paths() {
    let mut m = SoxMuxer::new();
    let mut io = MemoryIo::new_writable();
    let mut ctx = AVFormatContext::new("x.sox");
    assert_eq!(m.write_header(&mut ctx, &mut io).unwrap_err(), -22);

    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
    st.codecpar.sample_rate = 8000;
    st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
        mask: 0x4,
        nb_channels: 1,
    };
    // only pcm_s32le / pcm_s32be are accepted.
    assert_eq!(m.write_header(&mut ctx, &mut io).unwrap_err(), -22);
}

#[test]
fn sox_probe_heuristics() {
    let mut le = Vec::new();
    le.extend_from_slice(b".SoX");
    le.extend_from_slice(&28u32.to_le_bytes());
    le.extend_from_slice(&[0u8; 8]);
    le.extend_from_slice(&0x40bf_4000_0000_0000u64.to_le_bytes()); // 8000.0
    le.extend_from_slice(&1u32.to_le_bytes());
    le.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(SoxDemuxer::new().probe(&le), 100);

    let mut be = le.clone();
    be[0..4].copy_from_slice(b"XoS.");
    be[4..8].copy_from_slice(&28u32.to_be_bytes());
    be[16..24].copy_from_slice(&0x40bf_4000_0000_0000u64.to_be_bytes());
    be[24..28].copy_from_slice(&1u32.to_be_bytes());
    be[28..32].copy_from_slice(&0u32.to_be_bytes());
    assert_eq!(SoxDemuxer::new().probe(&be), 100);

    // zero sample count word at offset 4
    let mut z = le.clone();
    z[4..8].copy_from_slice(&[0; 4]);
    assert_eq!(SoxDemuxer::new().probe(&z), 0);
    // zero rate word at offset 24
    let mut z = le.clone();
    z[24..28].copy_from_slice(&[0; 4]);
    assert_eq!(SoxDemuxer::new().probe(&z), 0);
    assert_eq!(SoxDemuxer::new().probe(b"nope"), 0);
    assert_eq!(SoxDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// SIFF
// ---------------------------------------------------------------------------

struct SiffStream {
    codec_id: i32,
    codec_type: i32,
    time_base: (i32, i32),
    sample_rate: i32,
    channels: i32,
    mask: u64,
    bits_per_coded_sample: i32,
    width: i32,
    height: i32,
    codec_tag: u32,
    duration: i64,
    nb_frames: i64,
}

struct SiffFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    streams: &'static [SiffStream],
    end: i32,
}

const fn v_stream(frames: i64) -> SiffStream {
    SiffStream {
        codec_id: AV_CODEC_ID_VB,
        codec_type: AVMEDIA_TYPE_VIDEO,
        time_base: (1, 12),
        sample_rate: 0,
        channels: 0,
        mask: 0,
        bits_per_coded_sample: 0,
        width: 320,
        height: 200,
        codec_tag: u32::from_le_bytes(*b"VBV1"),
        duration: frames,
        nb_frames: frames,
    }
}

const fn a_stream(rate: i32, time_base: (i32, i32)) -> SiffStream {
    SiffStream {
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_type: AVMEDIA_TYPE_AUDIO,
        time_base,
        sample_rate: rate,
        channels: 1,
        mask: 0x4,
        bits_per_coded_sample: 8,
        width: 0,
        height: 0,
        codec_tag: 0,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        nb_frames: 0,
    }
}

const V1: &[SiffStream] = &[v_stream(1)];
const V2: &[SiffStream] = &[v_stream(2)];
const V2A: &[SiffStream] = &[v_stream(2), a_stream(8000, (1, 8000))];
const V1A: &[SiffStream] = &[v_stream(1), a_stream(8000, (1, 8000))];
const A_ONLY: &[SiffStream] = &[a_stream(8000, (1, 8000))];

const SIFF_FIXTURES: &[SiffFixture] = &[
    SiffFixture {
        name: "siff_vbv1_video_only",
        input: "tests/siff/siff_vbv1_video_only.vb.hex",
        reference: "tests/siff/siff_vbv1_video_only.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V2,
        end: AVERROR_EOF,
    },
    SiffFixture {
        name: "siff_vbv1_av",
        input: "tests/siff/siff_vbv1_av.vb.hex",
        reference: "tests/siff/siff_vbv1_av.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V2A,
        end: AVERROR_EOF,
    },
    SiffFixture {
        name: "siff_vbv1_gmc",
        input: "tests/siff/siff_vbv1_gmc.vb.hex",
        reference: "tests/siff/siff_vbv1_gmc.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V2,
        end: AVERROR_EOF,
    },
    SiffFixture {
        name: "siff_vbv1_av_gmc",
        input: "tests/siff/siff_vbv1_av_gmc.vb.hex",
        reference: "tests/siff/siff_vbv1_av_gmc.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V2A,
        end: AVERROR_EOF,
    },

    SiffFixture {
        name: "siff_vbv1_frames0",
        input: "tests/siff/siff_vbv1_frames0.vb.hex",
        reference: "tests/siff/siff_vbv1_frames0.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_vbv1_bad_vbhd",
        input: "tests/siff/siff_vbv1_bad_vbhd.vb.hex",
        reference: "tests/siff/siff_vbv1_bad_vbhd.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_vbv1_bad_size",
        input: "tests/siff/siff_vbv1_bad_size.vb.hex",
        reference: "tests/siff/siff_vbv1_bad_size.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_vbv1_bad_version",
        input: "tests/siff/siff_vbv1_bad_version.vb.hex",
        reference: "tests/siff/siff_vbv1_bad_version.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_missing_body",
        input: "tests/siff/siff_missing_body.vb.hex",
        reference: "tests/siff/siff_missing_body.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_bad_tag",
        input: "tests/siff/siff_bad_tag.vb.hex",
        reference: "tests/siff/siff_bad_tag.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_soun",
        input: "tests/siff/siff_soun.son.hex",
        reference: "tests/siff/siff_soun.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: A_ONLY,
        // the final av_get_packet at EOF is negative (not 0), and siff.c
        // maps every negative result to AVERROR_INVALIDDATA.
        end: AVERROR_INVALIDDATA,
    },
    SiffFixture {
        // rate 0 -> block_align 0 -> av_get_packet(0) -> empty -> EOF.
        name: "siff_soun_rate0",
        input: "tests/siff/siff_soun_rate0.son.hex",
        reference: "tests/siff/siff_soun_rate0.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: &[a_stream(0, (0, 1))],
        end: AVERROR_EOF,
    },
    SiffFixture {
        name: "siff_soun_bad_shdr",
        input: "tests/siff/siff_soun_bad_shdr.son.hex",
        reference: "tests/siff/siff_soun_bad_shdr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_soun_bad_size",
        input: "tests/siff/siff_soun_bad_size.son.hex",
        reference: "tests/siff/siff_soun_bad_size.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        streams: &[],
        end: 0,
    },
    SiffFixture {
        name: "siff_vbv1_pktsize_lt4",
        input: "tests/siff/siff_vbv1_pktsize_lt4.vb.hex",
        reference: "tests/siff/siff_vbv1_pktsize_lt4.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V1,
        end: AVERROR_INVALIDDATA,
    },
    SiffFixture {
        // ffio_limit() truncates the oversized video chunk to the bytes left.
        name: "siff_vbv1_truncated_video",
        input: "tests/siff/siff_vbv1_truncated_video.vb.hex",
        reference: "tests/siff/siff_vbv1_truncated_video.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V1,
        end: AVERROR_EOF,
    },
    SiffFixture {
        // sndsize - 4 = -2 -> av_get_packet EINVAL -> INVALIDDATA.
        name: "siff_vbv1_sndsize_lt4",
        input: "tests/siff/siff_vbv1_sndsize_lt4.vb.hex",
        reference: "tests/siff/siff_vbv1_sndsize_lt4.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V1A,
        end: AVERROR_INVALIDDATA,
    },
    SiffFixture {
        // audio read is short (CORRUPT); the next video chunk fails the
        // pktsize sanity check.
        name: "siff_vbv1_sndsize_gt_pkt",
        input: "tests/siff/siff_vbv1_sndsize_gt_pkt.vb.hex",
        reference: "tests/siff/siff_vbv1_sndsize_gt_pkt.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V1A,
        end: AVERROR_INVALIDDATA,
    },
    SiffFixture {
        // short audio read leaves AVIO at EOF; the zero-length video read
        // then returns AVERROR_EOF -> INVALIDDATA (aviobuf.c semantics).
        name: "siff_vbv1_partial_audio",
        input: "tests/siff/siff_vbv1_partial_audio.vb.hex",
        reference: "tests/siff/siff_vbv1_partial_audio.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V1A,
        end: AVERROR_INVALIDDATA,
    },
    SiffFixture {
        // frames = 1: the extra frame in the file is never read.
        name: "siff_vbv1_extra_data",
        input: "tests/siff/siff_vbv1_extra_data.vb.hex",
        reference: "tests/siff/siff_vbv1_extra_data.ffprobe.txt",
        probe: 100,
        header_error: None,
        streams: V1,
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_siff_demux() {
    for f in SIFF_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = SiffDemuxer::new();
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

        assert_eq!(ctx.format_name, "siff", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Beam Software SIFF", "{}: long name", f.name);
        assert_eq!(ctx.streams.len(), f.streams.len(), "{}: stream count", f.name);
        for (got, exp) in ctx.streams.iter().zip(f.streams) {
            let cp = &got.codecpar;
            assert_eq!(cp.codec_id, exp.codec_id, "{}: codec id", f.name);
            assert_eq!(cp.codec_type, exp.codec_type, "{}: codec type", f.name);
            assert_eq!(got.time_base, rustmpeg_util::AVRational::new(exp.time_base.0, exp.time_base.1), "{}: time base", f.name);
            assert_eq!(cp.sample_rate, exp.sample_rate, "{}: sample rate", f.name);
            assert_eq!(cp.ch_layout.nb_channels, exp.channels, "{}: channels", f.name);
            assert_eq!(cp.ch_layout.mask, exp.mask, "{}: channel mask", f.name);
            assert_eq!(cp.bits_per_coded_sample, exp.bits_per_coded_sample, "{}: bits", f.name);
            assert_eq!(cp.width, exp.width, "{}: width", f.name);
            assert_eq!(cp.height, exp.height, "{}: height", f.name);
            assert_eq!(cp.codec_tag, exp.codec_tag, "{}: codec tag", f.name);
            assert_eq!(got.duration, exp.duration, "{}: stream duration", f.name);
            assert_eq!(got.nb_frames, exp.nb_frames, "{}: nb frames", f.name);
        }
        let r = parse_reference(f.reference);
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            let st = &ctx.streams[p.stream_index as usize];
            assert_packet(f.name, &p, rp, st.time_base);
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                assert_eq!(Some(p.duration), rp.duration, "{}: packet {idx} audio duration", f.name);
            } else {
                // video duration is interpolated by demux.c.
                assert_eq!(p.duration, 0, "{}: packet {idx} video duration", f.name);
            }
        }
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), f.end, "{}: end", f.name);
    }
}

#[test]
fn siff_probe_heuristics() {
    let mut b = b"SIFF\x00\x00\x00\x00VBV1".to_vec();
    assert_eq!(SiffDemuxer::new().probe(&b), 100);
    b[8..12].copy_from_slice(b"SOUN");
    assert_eq!(SiffDemuxer::new().probe(&b), 100);
    b[8..12].copy_from_slice(b"XXXX");
    assert_eq!(SiffDemuxer::new().probe(&b), 0);
    b[0..4].copy_from_slice(b"SIFF");
    b[8..12].copy_from_slice(b"VBV1");
    b[0] = b'X';
    assert_eq!(SiffDemuxer::new().probe(&b), 0);
    assert_eq!(SiffDemuxer::new().probe(b"SIFF"), 0);
    assert_eq!(SiffDemuxer::new().probe(&[]), 0);
}

#[test]
fn pcm_read_seek_matches_ff_pcm_read_seek() {
    // RSO: data_offset 8, block_align 1, byte_rate = sample_rate = 8000.
    let data = load_hex("tests/rso/rso_u8_mono_8k.rso.hex");
    let mut demux = RsoDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.rso");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    // timestamp 512 (1/8000) -> byte position 512 of the payload.
    demux.read_seek(&mut ctx, &mut io, 512, false).unwrap();
    assert_eq!(AvioRead::avio_tell(&mut io), 8 + 512);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 8 + 512);
    assert_eq!(p.size(), 512);
    // negative timestamps clamp to 0.
    demux.read_seek(&mut ctx, &mut io, -100, false).unwrap();
    assert_eq!(AvioRead::avio_tell(&mut io), 8);
    // past EOF: the seek itself succeeds, the next read is EOF.
    demux.read_seek(&mut ctx, &mut io, 1_000_000, false).unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

    // SoX with a comment: data_offset is 48 (32-byte header + 16-byte
    // aligned comment), block_align 4, byte_rate 32000.
    let data = load_hex("tests/sox/sox_s32le_comment.sox.hex");
    let mut demux = SoxDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.sox");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    // timestamp 100 -> 400 payload bytes.
    demux.read_seek(&mut ctx, &mut io, 100, false).unwrap();
    assert_eq!(AvioRead::avio_tell(&mut io), 48 + 400);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 48 + 400);
}
