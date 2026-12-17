//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! VAG-family demuxers ported from release/9.1: Konami SVAG, Sony XVAG and
//! Simon & Schuster Interactive KVAG.
//!
//! Fixture bytes are embedded as hex under `tests/{svag,xvag,kvag}/`; the
//! matching `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev
//! time (`ffprobe -show_format -show_streams -show_packets`, forced with
//! `-f <fmt>` where the probe score is 0). Packet expectations are read back
//! from those references field by field.
//!
//! `real_kvag_mull1` / `real_kvag_credits` are the FATE-suite samples used by
//! `fate-adpcm-ima-ssi-mono` / `-stereo` (mono and stereo, 125000 payload
//! bytes each); everything else is crafted from the C header logic (no SVAG
//! or XVAG sample exists in the FATE suite or on samples.ffmpeg.org).
//!
//! What the demuxer owns vs. what demux.c adds:
//! * None of the three demuxers sets pts/dts. ffprobe's `pts`/`dts` (and the
//!   duration of SVAG/XVAG packets) are produced by `compute_pkt_fields()` in
//!   libavformat/demux.c, so the tests expect AV_NOPTS_VALUE from the demuxer
//!   and only compare demuxer-owned fields with the reference: size, pos,
//!   CORRUPT flag and - KVAG only - duration.
//! * The `K` flag in ffprobe output is added downstream for most audio
//!   packets; only the CORRUPT flag is compared bit for bit.
//! * xvag_mp3 sets `need_parsing = FULL_RAW` upstream, so ffprobe reports
//!   parser output (3 frames) while this crate has no parser (1 raw block);
//!   that fixture compares the total payload instead of packet boundaries.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_IMA_SSI, AV_CODEC_ID_ADPCM_PSX, AV_CODEC_ID_MP3,
};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{KvagDemuxer, SvagDemuxer, XvagDemuxer};
use rustmpeg_util::{
    pkt_flag, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE,
};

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

/// Fields every demuxer packet owns: stream index, position, CORRUPT flag and
/// the harness time base. pts/dts are always unset by these demuxers.
fn assert_common_packet(
    fmt: &str,
    idx: usize,
    p: &rustmpeg_util::AVPacket,
    rp: Option<&RefPacket>,
    time_base: AVRational,
) {
    assert_eq!(p.stream_index, 0, "{fmt}: pkt {idx} stream index");
    assert_eq!(p.time_base, time_base, "{fmt}: pkt {idx} time base");
    assert_eq!(p.pts, AV_NOPTS_VALUE, "{fmt}: pkt {idx} pts");
    assert_eq!(p.dts, AV_NOPTS_VALUE, "{fmt}: pkt {idx} dts");
    if let Some(rp) = rp {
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
    }
}

// ---------------------------------------------------------------------------
// SVAG: libavformat/svag.c
// ---------------------------------------------------------------------------

struct SvagFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    sample_rate: i32,
    channels: i32,
    block_align: i32,
    duration: i64,
    /// Bytes available after the 0x800-byte header region.
    payload_len: usize,
}

const SVAG_FIXTURES: &[SvagFixture] = &[
    SvagFixture {
        name: "svag_mono",
        input: "tests/svag/svag_mono.svag.hex",
        reference: "tests/svag/svag_mono.svag.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        block_align: 16,
        duration: 112, // 64 / 16 * 28
        payload_len: 64,
    },
    SvagFixture {
        name: "svag_stereo",
        input: "tests/svag/svag_stereo.svag.hex",
        reference: "tests/svag/svag_stereo.svag.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 44100,
        channels: 2,
        block_align: 64, // align 32 * 2
        duration: 112,   // 128 / 32 * 28
        payload_len: 128,
    },
    SvagFixture {
        // ffprobe fails to open the PSX ADPCM decoder for 8 channels without
        // a channel layout, but the demuxer itself accepts the stream.
        name: "svag_ch8",
        input: "tests/svag/svag_ch8.svag.hex",
        reference: "tests/svag/svag_ch8.svag.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 8000,
        channels: 8,
        block_align: 32, // align 4 * 8
        duration: 56,    // 256 / 128 * 28
        payload_len: 64,
    },
    SvagFixture {
        name: "svag_partial",
        input: "tests/svag/svag_partial.svag.hex",
        reference: "tests/svag/svag_partial.svag.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        block_align: 16,
        duration: 56,
        payload_len: 10,
    },
    SvagFixture {
        name: "svag_empty",
        input: "tests/svag/svag_empty.svag.hex",
        reference: "tests/svag/svag_empty.svag.ffprobe.txt",
        probe: 100,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        block_align: 16,
        duration: 56,
        payload_len: 0,
    },
    SvagFixture {
        name: "svag_rate0",
        input: "tests/svag/svag_rate0.svag.hex",
        reference: "tests/svag/svag_rate0.svag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        payload_len: 0,
    },
    SvagFixture {
        name: "svag_ch0",
        input: "tests/svag/svag_ch0.svag.hex",
        reference: "tests/svag/svag_ch0.svag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        payload_len: 0,
    },
    SvagFixture {
        name: "svag_ch9",
        input: "tests/svag/svag_ch9.svag.hex",
        reference: "tests/svag/svag_ch9.svag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        payload_len: 0,
    },
    SvagFixture {
        name: "svag_align0",
        input: "tests/svag/svag_align0.svag.hex",
        reference: "tests/svag/svag_align0.svag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        payload_len: 0,
    },
    SvagFixture {
        name: "svag_align_over",
        input: "tests/svag/svag_align_over.svag.hex",
        reference: "tests/svag/svag_align_over.svag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        payload_len: 0,
    },
    SvagFixture {
        name: "svag_truncated",
        input: "tests/svag/svag_truncated.svag.hex",
        reference: "tests/svag/svag_truncated.svag.ffprobe.txt",
        probe: 100, // "Svag" is the whole probe
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        payload_len: 0,
    },
    SvagFixture {
        name: "svag_short_hdr",
        input: "tests/svag/svag_short_hdr.svag.hex",
        reference: "tests/svag/svag_short_hdr.svag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        payload_len: 0,
    },
];

#[test]
fn oracle_svag_demux() {
    for f in SVAG_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = SvagDemuxer::new();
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

        assert_eq!(ctx.format_name, "svag", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Konami PS2 SVAG",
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
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_PSX,
            "{}: codec id",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, f.channels,
            "{}: channels",
            f.name
        );
        // svag.c sets only nb_channels (no channel mask).
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            st.codecpar.sample_rate, f.sample_rate,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.block_align, f.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(
            st.time_base,
            AVRational::new(1, f.sample_rate),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: stream duration", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(io.avio_tell(), 0x800, "{}: data start", f.name);

        let time_base = st.time_base;
        let r = parse_reference(f.reference);
        if let Some(v) = ref_format(&r, "format_name") {
            assert_eq!(v, "svag", "{}: ffprobe format name", f.name);
        }
        // Cross-check the fixture table against the captured ffprobe output.
        if let Some(v) = ref_stream(&r, "sample_rate") {
            assert_eq!(
                v,
                f.sample_rate.to_string(),
                "{}: ffprobe sample rate",
                f.name
            );
        }
        if let Some(v) = ref_stream(&r, "channels") {
            assert_eq!(v, f.channels.to_string(), "{}: ffprobe channels", f.name);
        }
        if let Some(v) = ref_stream(&r, "time_base") {
            assert_eq!(
                v,
                format!("1/{}", f.sample_rate),
                "{}: ffprobe time base",
                f.name
            );
        }
        if let Some(v) = ref_stream(&r, "duration_ts") {
            assert_eq!(v, f.duration.to_string(), "{}: ffprobe duration_ts", f.name);
        }

        let mut left = f.payload_len;
        let mut idx = 0usize;
        let mut pos = 0x800i64;
        while left > 0 {
            let expect = left.min(f.block_align as usize);
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_common_packet(f.name, idx, &p, r.packets.get(idx), time_base);
            assert_eq!(p.size(), expect, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                expect < f.block_align as usize,
                "{}: pkt {idx} corrupt",
                f.name
            );
            // svag.c sets no durations.
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            pos += expect as i64;
            left -= expect;
            idx += 1;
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
fn svag_probe_heuristics() {
    assert_eq!(SvagDemuxer::new().probe(b"Svag"), 100);
    assert_eq!(SvagDemuxer::new().probe(b"Svag\0\0\0\0"), 100);
    assert_eq!(SvagDemuxer::new().probe(b"SVA"), 0);
    assert_eq!(SvagDemuxer::new().probe(b"Sva"), 0);
    assert_eq!(SvagDemuxer::new().probe(b"XVAG"), 0);
    assert_eq!(SvagDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// XVAG: libavformat/xvag.c
// ---------------------------------------------------------------------------

struct XvagFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    block_align: i32,
    duration: i64,
    /// Position of the first packet (after the marker rewind).
    data_offset: i64,
    /// Bytes the demuxer can read from `data_offset`.
    payload_len: usize,
    /// Upstream parses this stream (need_parsing), so packet boundaries
    /// differ: compare the total payload only.
    rechunk: bool,
}

const XVAG_FIXTURES: &[XvagFixture] = &[
    XvagFixture {
        name: "xvag_le",
        input: "tests/xvag/xvag_le.xvag.hex",
        reference: "tests/xvag/xvag_le.xvag.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        sample_rate: 48000,
        channels: 2,
        block_align: 32,
        duration: 0x1234,
        data_offset: 0x40,
        payload_len: 96,
        rechunk: false,
    },
    XvagFixture {
        // Same header written big-endian: the offset word detects it.
        name: "xvag_be",
        input: "tests/xvag/xvag_be.xvag.hex",
        reference: "tests/xvag/xvag_be.xvag.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        sample_rate: 48000,
        channels: 2,
        block_align: 32,
        duration: 0x1234,
        data_offset: 0x40,
        payload_len: 96,
        rechunk: false,
    },
    XvagFixture {
        // FF_SANE_NB_CHANNELS is 512: the boundary value is accepted.
        name: "xvag_ch512",
        input: "tests/xvag/xvag_ch512.xvag.hex",
        reference: "tests/xvag/xvag_ch512.xvag.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        sample_rate: 48000,
        channels: 512,
        block_align: 8192,
        duration: 0x1234,
        // No payload: the marker read hits EOF without advancing, then the
        // unconditional -2 rewind leaves the cursor two bytes before the end.
        data_offset: 0x40 - 2,
        payload_len: 2,
        rechunk: false,
    },
    XvagFixture {
        name: "xvag_ch513",
        input: "tests/xvag/xvag_ch513.xvag.hex",
        reference: "tests/xvag/xvag_ch513.xvag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        data_offset: 0,
        payload_len: 0,
        rechunk: false,
    },
    XvagFixture {
        name: "xvag_ch0",
        input: "tests/xvag/xvag_ch0.xvag.hex",
        reference: "tests/xvag/xvag_ch0.xvag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        data_offset: 0,
        payload_len: 0,
        rechunk: false,
    },
    XvagFixture {
        name: "xvag_rate0",
        input: "tests/xvag/xvag_rate0.xvag.hex",
        reference: "tests/xvag/xvag_rate0.xvag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        data_offset: 0,
        payload_len: 0,
        rechunk: false,
    },
    XvagFixture {
        name: "xvag_codec_other",
        input: "tests/xvag/xvag_codec_other.xvag.hex",
        reference: "tests/xvag/xvag_codec_other.xvag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        data_offset: 0,
        payload_len: 0,
        rechunk: false,
    },
    XvagFixture {
        // 0xFFFB at the data offset switches to MP3 and 0x1000-byte reads.
        name: "xvag_mp3",
        input: "tests/xvag/xvag_mp3.xvag.hex",
        reference: "tests/xvag/xvag_mp3.xvag.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_MP3,
        sample_rate: 48000,
        channels: 2,
        block_align: 0x1000,
        duration: 0x1234,
        data_offset: 0x40,
        payload_len: 3 * 417,
        rechunk: true,
    },
    XvagFixture {
        // offset 0: the negative skip lands back on the header, the marker
        // check reads "XV" and rewinds, packets start at 0.
        name: "xvag_offset0",
        input: "tests/xvag/xvag_offset0.xvag.hex",
        reference: "tests/xvag/xvag_offset0.xvag.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        sample_rate: 48000,
        channels: 1,
        block_align: 16,
        duration: 0x1234,
        data_offset: 0,
        payload_len: 96,
        rechunk: false,
    },
    XvagFixture {
        // Offset past EOF: the seek succeeds, the marker read hits EOF and
        // the -2 rewind lands at offset - 2.
        name: "xvag_offset_past",
        input: "tests/xvag/xvag_offset_past.xvag.hex",
        reference: "tests/xvag/xvag_offset_past.xvag.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        sample_rate: 48000,
        channels: 2,
        block_align: 32,
        duration: 0x1234,
        data_offset: 0x100 - 2,
        payload_len: 2,
        rechunk: false,
    },
    XvagFixture {
        // offset 0x10000 is stored little-endian, but 0x10000 >
        // bswap(0x10000) = 0x100, so the heuristic flips to big-endian and
        // the header parse fails on the bogus channel count.
        name: "xvag_offset_swap",
        input: "tests/xvag/xvag_offset_swap.xvag.hex",
        reference: "tests/xvag/xvag_offset_swap.xvag.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        data_offset: 0,
        payload_len: 0,
        rechunk: false,
    },
    XvagFixture {
        name: "xvag_partial",
        input: "tests/xvag/xvag_partial.xvag.hex",
        reference: "tests/xvag/xvag_partial.xvag.ffprobe.txt",
        probe: 100,
        header_error: None,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        sample_rate: 48000,
        channels: 1,
        block_align: 16,
        duration: 0x1234,
        data_offset: 0x40,
        payload_len: 10,
        rechunk: false,
    },
    XvagFixture {
        name: "xvag_truncated",
        input: "tests/xvag/xvag_truncated.xvag.hex",
        reference: "tests/xvag/xvag_truncated.xvag.ffprobe.txt",
        probe: 0, // "fmat" at 32 is missing (probe buffer reads as 0)
        header_error: Some(AVERROR_INVALIDDATA),
        codec_id: 0,
        sample_rate: 0,
        channels: 0,
        block_align: 0,
        duration: 0,
        data_offset: 0,
        payload_len: 0,
        rechunk: false,
    },
];

#[test]
fn oracle_xvag_demux() {
    for f in XVAG_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = XvagDemuxer::new();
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

        assert_eq!(ctx.format_name, "xvag", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Sony PS3 XVAG",
            "{}: long name",
            f.name
        );
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, f.channels,
            "{}: channels",
            f.name
        );
        // xvag.c sets only nb_channels (no channel mask).
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            st.codecpar.sample_rate, f.sample_rate,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.block_align, f.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(
            st.time_base,
            AVRational::new(1, f.sample_rate),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: stream duration", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(io.avio_tell(), f.data_offset, "{}: data start", f.name);

        let time_base = st.time_base;
        let r = parse_reference(f.reference);
        if let Some(v) = ref_format(&r, "format_name") {
            assert_eq!(v, "xvag", "{}: ffprobe format name", f.name);
        }
        if !f.rechunk {
            // Parser output upstream can rewrite these fields (the MP3
            // parser replaces the sample rate with the frame rate).
            if let Some(v) = ref_stream(&r, "sample_rate") {
                assert_eq!(
                    v,
                    f.sample_rate.to_string(),
                    "{}: ffprobe sample rate",
                    f.name
                );
            }
            if let Some(v) = ref_stream(&r, "channels") {
                assert_eq!(v, f.channels.to_string(), "{}: ffprobe channels", f.name);
            }
        }
        if let Some(v) = ref_stream(&r, "duration_ts") {
            assert_eq!(v, f.duration.to_string(), "{}: ffprobe duration_ts", f.name);
        }

        let mut left = f.payload_len;
        let mut idx = 0usize;
        let mut pos = f.data_offset;
        let mut total = 0usize;
        while left > 0 {
            let expect = left.min(f.block_align as usize);
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            let rp = if f.rechunk { None } else { r.packets.get(idx) };
            assert_common_packet(f.name, idx, &p, rp, time_base);
            assert_eq!(p.size(), expect, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                expect < f.block_align as usize,
                "{}: pkt {idx} corrupt",
                f.name
            );
            // xvag.c sets no durations.
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            total += p.size();
            pos += expect as i64;
            left -= expect;
            idx += 1;
        }
        if f.rechunk {
            // Parser output upstream: the total payload still matches.
            let ref_total: usize = r.packets.iter().map(|p| p.size).sum();
            assert_eq!(total, ref_total, "{}: total payload", f.name);
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end",
            f.name
        );
    }
}

fn xvag_header(data_offset: u32) -> Vec<u8> {
    let mut h = vec![0u8; 0x40];
    h[0..4].copy_from_slice(b"XVAG");
    h[4..8].copy_from_slice(&data_offset.to_le_bytes());
    h[32..36].copy_from_slice(b"fmat");
    h[36..40].copy_from_slice(&0x1Cu32.to_le_bytes());
    h[40..44].copy_from_slice(&2u32.to_le_bytes());
    h[48..52].copy_from_slice(&0x1234u32.to_le_bytes());
    h[60..64].copy_from_slice(&48000u32.to_le_bytes());
    h
}

#[test]
fn xvag_probe_heuristics() {
    assert_eq!(XvagDemuxer::new().probe(&xvag_header(0x40)), 100);
    // "fmat" is required at offset 32.
    let mut no_fmat = xvag_header(0x40);
    no_fmat[32..36].copy_from_slice(b"fmax");
    assert_eq!(XvagDemuxer::new().probe(&no_fmat), 0);
    // Short inputs are zero-padded: "XVAG" alone cannot match "fmat".
    assert_eq!(XvagDemuxer::new().probe(b"XVAG"), 0);
    assert_eq!(XvagDemuxer::new().probe(b"xvag"), 0);
    assert_eq!(XvagDemuxer::new().probe(&[]), 0);
}

// ---------------------------------------------------------------------------
// KVAG: libavformat/kvag.c (demuxer half)
// ---------------------------------------------------------------------------

struct KvagFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    sample_rate: i32,
    channels: i32,
    mask: u64,
    duration: i64,
    /// Bytes available after the 14-byte header.
    payload_len: usize,
}

const KVAG_FIXTURES: &[KvagFixture] = &[
    KvagFixture {
        // FATE sample used by fate-adpcm-ima-ssi-mono.
        name: "real_kvag_mull1",
        input: "tests/kvag/real_kvag_mull1.vag.hex",
        reference: "tests/kvag/real_kvag_mull1.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        mask: 0x4,
        duration: 250000,
        payload_len: 125000,
    },
    KvagFixture {
        // FATE sample used by fate-adpcm-ima-ssi-stereo.
        name: "real_kvag_credits",
        input: "tests/kvag/real_kvag_credits.vag.hex",
        reference: "tests/kvag/real_kvag_credits.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 22050,
        channels: 2,
        mask: 0x3,
        duration: 125000,
        payload_len: 125000,
    },
    KvagFixture {
        name: "kvag_mono",
        input: "tests/kvag/kvag_mono.vag.hex",
        reference: "tests/kvag/kvag_mono.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        mask: 0x4,
        duration: 200,
        payload_len: 100,
    },
    KvagFixture {
        name: "kvag_stereo",
        input: "tests/kvag/kvag_stereo.vag.hex",
        reference: "tests/kvag/kvag_stereo.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 44100,
        channels: 2,
        mask: 0x3,
        duration: 101, // 101 * 2 / 2
        payload_len: 101,
    },
    KvagFixture {
        // Any nonzero stereo word means two channels.
        name: "kvag_stereo_nonone",
        input: "tests/kvag/kvag_stereo_nonone.vag.hex",
        reference: "tests/kvag/kvag_stereo_nonone.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 32000,
        channels: 2,
        mask: 0x3,
        duration: 10,
        payload_len: 10,
    },
    KvagFixture {
        name: "kvag_multi",
        input: "tests/kvag/kvag_multi.vag.hex",
        reference: "tests/kvag/kvag_multi.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        mask: 0x4,
        duration: 20000,
        payload_len: 10000,
    },
    KvagFixture {
        name: "kvag_rate0",
        input: "tests/kvag/kvag_rate0.vag.hex",
        reference: "tests/kvag/kvag_rate0.vag.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        mask: 0,
        duration: 0,
        payload_len: 0,
    },
    KvagFixture {
        // Negative rate: uint32 read assigned to int.
        name: "kvag_rate_neg",
        input: "tests/kvag/kvag_rate_neg.vag.hex",
        reference: "tests/kvag/kvag_rate_neg.vag.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        mask: 0,
        duration: 0,
        payload_len: 0,
    },
    KvagFixture {
        // ffio_read_size: short header -> INVALIDDATA (not EOF).
        name: "kvag_trunc",
        input: "tests/kvag/kvag_trunc.vag.hex",
        reference: "tests/kvag/kvag_trunc.vag.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        sample_rate: 0,
        channels: 0,
        mask: 0,
        duration: 0,
        payload_len: 0,
    },
    KvagFixture {
        name: "kvag_empty",
        input: "tests/kvag/kvag_empty.vag.hex",
        reference: "tests/kvag/kvag_empty.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        mask: 0x4,
        duration: 200,
        payload_len: 0,
    },
    KvagFixture {
        // uint32_t data_size * 2 wraps before being widened to int64_t.
        name: "kvag_wrap",
        input: "tests/kvag/kvag_wrap.vag.hex",
        reference: "tests/kvag/kvag_wrap.vag.ffprobe.txt",
        probe: 51,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        mask: 0x4,
        duration: 4294967294,
        payload_len: 0,
    },
    KvagFixture {
        // The magic is read but never re-validated: probe 0, header OK.
        name: "kvag_bad_magic",
        input: "tests/kvag/kvag_bad_magic.vag.hex",
        reference: "tests/kvag/kvag_bad_magic.vag.ffprobe.txt",
        probe: 0,
        header_error: None,
        sample_rate: 22050,
        channels: 1,
        mask: 0x4,
        duration: 200,
        payload_len: 100,
    },
];

#[test]
fn oracle_kvag_demux() {
    for f in KVAG_FIXTURES {
        let data = load_hex(f.input);
        let mut demux = KvagDemuxer::new();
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

        assert_eq!(ctx.format_name, "kvag", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Simon & Schuster Interactive VAG",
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
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_IMA_SSI,
            "{}: codec id",
            f.name
        );
        assert_eq!(
            st.codecpar.format,
            rustmpeg_util::AV_SAMPLE_FMT_S16,
            "{}: sample format",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, f.channels,
            "{}: channels",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.mask, f.mask,
            "{}: channel mask",
            f.name
        );
        assert_eq!(
            st.codecpar.sample_rate, f.sample_rate,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, 4,
            "{}: bits/coded sample",
            f.name
        );
        assert_eq!(st.codecpar.block_align, 1, "{}: block align", f.name);
        assert_eq!(
            st.codecpar.bit_rate,
            i64::from(f.channels) * i64::from(f.sample_rate) * 4,
            "{}: bit rate",
            f.name
        );
        assert_eq!(
            st.time_base,
            AVRational::new(1, f.sample_rate),
            "{}: time base",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: stream duration", f.name);
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(io.avio_tell(), 14, "{}: data start", f.name);

        let time_base = st.time_base;
        let r = parse_reference(f.reference);
        if let Some(v) = ref_format(&r, "format_name") {
            assert_eq!(v, "kvag", "{}: ffprobe format name", f.name);
        }
        if let Some(v) = ref_stream(&r, "sample_rate") {
            assert_eq!(
                v,
                f.sample_rate.to_string(),
                "{}: ffprobe sample rate",
                f.name
            );
        }
        if let Some(v) = ref_stream(&r, "channels") {
            assert_eq!(v, f.channels.to_string(), "{}: ffprobe channels", f.name);
        }
        if let Some(v) = ref_stream(&r, "duration_ts") {
            assert_eq!(v, f.duration.to_string(), "{}: ffprobe duration_ts", f.name);
        }

        let mut left = f.payload_len;
        let mut idx = 0usize;
        let mut pos = 14i64;
        while left > 0 {
            let expect = left.min(4096);
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            let rp = r.packets.get(idx);
            assert_common_packet(f.name, idx, &p, rp, time_base);
            assert_eq!(p.size(), expect, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name);
            // kvag_read_packet clears CORRUPT even on a short final read.
            assert_eq!(
                p.flags & pkt_flag::CORRUPT,
                0,
                "{}: pkt {idx} corrupt",
                f.name
            );
            let duration = (expect as i32 * 2 / f.channels) as i64;
            assert_eq!(p.duration, duration, "{}: pkt {idx} duration", f.name);
            if let Some(rp) = rp {
                assert_eq!(
                    rp.duration,
                    Some(duration),
                    "{}: pkt {idx} ffprobe duration",
                    f.name
                );
            }
            pos += expect as i64;
            left -= expect;
            idx += 1;
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end",
            f.name
        );
        // Every ffprobe packet was consumed.
        assert_eq!(idx, r.packets.len(), "{}: packet count", f.name);
    }
}

#[test]
fn kvag_probe_heuristics() {
    assert_eq!(KvagDemuxer::new().probe(b"KVAG"), 51);
    assert_eq!(KvagDemuxer::new().probe(b"KVAG\0\0\0\0"), 51);
    assert_eq!(KvagDemuxer::new().probe(b"KVA"), 0);
    assert_eq!(KvagDemuxer::new().probe(b"KVAX"), 0);
    assert_eq!(KvagDemuxer::new().probe(b"VAGp"), 0);
    assert_eq!(KvagDemuxer::new().probe(&[]), 0);
}

#[test]
fn kvag_seek_rewinds_to_payload() {
    let data = load_hex("tests/kvag/kvag_multi.vag.hex");
    let mut demux = KvagDemuxer::new();
    let mut ctx = AVFormatContext::new("kvag_seek");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(io.avio_tell(), 14 + 4096);

    // Only pts 0 is accepted; upsteam returns AVERROR(EINVAL) otherwise.
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 1, false), Err(-22));
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, true), Ok(()));
    assert_eq!(io.avio_tell(), 14);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 14);
    assert_eq!(p.size(), 4096);
}
