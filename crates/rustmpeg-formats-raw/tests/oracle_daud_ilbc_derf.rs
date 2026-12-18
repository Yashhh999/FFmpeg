//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small formats ported from release/9.1: D-Cinema audio (`dauddec.c` +
//! `daudenc.c`), iLBC storage (`ilbc.c`) and Xilam DERF (`derf.c`).
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -f <fmt> -show_format -show_streams -show_packets`) in the same
//! `[SECTION]/key=value` form the other oracle tests parse. Every fixture is
//! demuxed by the Rust port and compared field by field against that oracle
//! reference: stream fields, packet list (size/pos/corrupt/duration) and the
//! payload.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * `pts`/`dts` (and packet `duration` for daud/derf) are interpolated by
//!   `compute_pkt_fields()`; the demuxers do not set them, so the tests assert
//!   they stay at the AVPacket defaults and compare only what the demuxer
//!   sets. iLBC does set `duration` (160/240 samples), so it is compared.
//! * A trailing zero-size packet: when the file ends exactly on a packet
//!   boundary the daud packet reader returns one empty packet before the AVIO
//!   EOF latch makes the next call fail. ffprobe does not print it, so the
//!   harness drains empty packets after the last compared one and requires EOF.
//!
//! Byte-exact mux replay: `daud_basic.daud` / `daud_trunc.daud` were produced
//! by the system `daud` muxer (via `ffmpeg`), and `ilbc_mode20.lbc` /
//! `ilbc_mode30.lbc` by the system `ilbc` muxer (`-c:a libilbc`). Feeding the
//! packets demuxed from those files back through the Rust muxers must
//! reproduce the files byte for byte. DERF has no muxer/encoder in FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DERF_DPCM, AV_CODEC_ID_ILBC, AV_CODEC_ID_PCM_S24DAUD, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::daud::CH_LAYOUT_5POINT1;
use rustmpeg_formats_raw::ilbc::{MODE20_HEADER, MODE30_HEADER};
use rustmpeg_formats_raw::{DaudDemuxer, DaudMuxer, DerfDemuxer, IlbcDemuxer, IlbcMuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AV_SAMPLE_FMT_S16, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket,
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

fn assert_bytes_eq(label: &str, got: &[u8], want: &[u8]) {
    if got != want {
        let off = got.iter().zip(want).position(|(a, b)| a != b);
        panic!(
            "{label}: bytes differ at {off:?} (len {} vs {})",
            got.len(),
            want.len()
        );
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
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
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

/// `channel_layout` name -> native mask (only the layouts these demuxers set).
fn layout_mask_from_name(name: &str) -> u64 {
    match name {
        "mono" => 0x4,
        "stereo" => 0x3,
        "5.1(side)" => CH_LAYOUT_5POINT1,
        other => panic!("unmapped channel layout {other}"),
    }
}

/// `av_get_bits_per_sample()` for the codecs these demuxers create.
fn expected_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DERF_DPCM => 8,
        AV_CODEC_ID_PCM_S24DAUD => 24,
        _ => 0,
    }
}

/// Demux with a bounded packet count, then drain trailing zero-size packets
/// (daud's packet reader emits one when the AVIO EOF latch is hit by the size
/// read; ffprobe does not print it).
fn demux_all(
    label: &str,
    demux: &mut dyn InputFormat,
    data: &[u8],
) -> (AVFormatContext, Vec<AVPacket>, i32) {
    let mut ctx = AVFormatContext::new(label);
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{label}: header error {e}"));
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.size() != 0 {
                    packets.push(p);
                }
            }
            Err(e) => break e,
        }
    };
    (ctx, packets, end)
}

/// Which stream fields the demuxer itself sets (the rest are filled in by
/// `avformat_find_stream_info`, e.g. duration/bitrate estimates).
struct Owned {
    duration: bool,
    start_time: bool,
    bit_rate: bool,
}

/// Compare the fields every one-stream demuxer owns against the reference.
fn compare_stream(
    label: &str,
    r: &Reference,
    st: &rustmpeg_format_core::context::AVStream,
    codec_id: i32,
    owned: &Owned,
) {
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{label}: codec type");
    assert_eq!(r.stream_field(0, "codec_type"), Some("audio"), "{label}: ref codec type");
    assert_eq!(st.codecpar.codec_id, codec_id, "{label}: codec id");
    assert_eq!(
        st.codecpar.sample_rate,
        r.stream_field_i64(0, "sample_rate").unwrap() as i32,
        "{label}: sample rate"
    );
    assert_eq!(
        st.codecpar.ch_layout.nb_channels,
        r.stream_field_i64(0, "channels").unwrap() as i32,
        "{label}: channels"
    );
    assert_eq!(
        st.codecpar.ch_layout.mask,
        layout_mask_from_name(r.stream_field(0, "channel_layout").unwrap()),
        "{label}: channel layout mask"
    );
    assert_eq!(
        st.time_base,
        {
            let tb = r.stream_field(0, "time_base").unwrap();
            let (n, d) = tb.split_once('/').unwrap();
            rustmpeg_util::AVRational::new(n.parse().unwrap(), d.parse().unwrap())
        },
        "{label}: time base"
    );
    if owned.duration {
        assert_eq!(
            st.duration,
            match r.stream_field_i64(0, "duration_ts") {
                Some(v) => v,
                None => AV_NOPTS_VALUE,
            },
            "{label}: stream duration"
        );
    } else {
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{label}: duration left to find_stream_info");
    }
    if owned.start_time {
        assert_eq!(
            st.start_time,
            match r.stream_field_i64(0, "start_pts") {
                Some(v) => v,
                None => AV_NOPTS_VALUE,
            },
            "{label}: stream start time"
        );
    } else {
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{label}: start time untouched");
    }
    if owned.bit_rate {
        assert_eq!(
            st.codecpar.bit_rate,
            r.stream_field_i64(0, "bit_rate").unwrap_or(0),
            "{label}: bit rate"
        );
    } else {
        assert_eq!(st.codecpar.bit_rate, 0, "{label}: bit rate left to find_stream_info");
    }
    if let Some(bits) = r.stream_field_i64(0, "bits_per_sample") {
        assert_eq!(
            i64::from(expected_bits_per_sample(st.codecpar.codec_id)),
            bits,
            "{label}: bits per sample"
        );
    }
    match r.stream_field_i64(0, "extradata_size") {
        Some(n) => assert_eq!(st.codecpar.extradata.len() as i64, n, "{label}: extradata size"),
        None => assert!(st.codecpar.extradata.is_empty(), "{label}: unexpected extradata"),
    }
}

fn compare_format(label: &str, r: &Reference, ctx: &AVFormatContext, name: &str, long: &str) {
    assert_eq!(ctx.format_name, name, "{label}: format name");
    assert_eq!(ctx.format_long_name, long, "{label}: long name");
    assert_eq!(r.format_field("format_name"), Some(name), "{label}: ref format name");
    assert_eq!(r.format_field("format_long_name"), Some(long), "{label}: ref long name");
}

// ---------------------------------------------------------------------------
// DERF (demux only; no muxer/encoder upstream)
// ---------------------------------------------------------------------------

struct DerfFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
    block_align: i32,
}

const DERF_FIXTURES: &[DerfFixture] = &[
    DerfFixture { name: "derf_mono", input: "tests/derf/derf_mono.adp.hex", reference: "tests/derf/derf_mono.adp.ffprobe.txt", probe: 66, header_error: None, end: AVERROR_EOF, block_align: 1 },
    DerfFixture { name: "derf_stereo", input: "tests/derf/derf_stereo.adp.hex", reference: "tests/derf/derf_stereo.adp.ffprobe.txt", probe: 66, header_error: None, end: AVERROR_EOF, block_align: 1 },
    DerfFixture { name: "derf_odd_size", input: "tests/derf/derf_odd_size.adp.hex", reference: "tests/derf/derf_odd_size.adp.ffprobe.txt", probe: 66, header_error: None, end: AVERROR_EOF, block_align: 1 },
    DerfFixture { name: "derf_channels0", input: "tests/derf/derf_channels0.adp.hex", reference: "tests/derf/derf_channels0.adp.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    DerfFixture { name: "derf_channels3", input: "tests/derf/derf_channels3.adp.hex", reference: "tests/derf/derf_channels3.adp.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    DerfFixture { name: "derf_short_hdr", input: "tests/derf/derf_short_hdr.adp.hex", reference: "tests/derf/derf_short_hdr.adp.ffprobe.txt", probe: 66, header_error: None, end: AVERROR_EOF, block_align: 1 },
    DerfFixture { name: "derf_hdr_only", input: "tests/derf/derf_hdr_only.adp.hex", reference: "tests/derf/derf_hdr_only.adp.ffprobe.txt", probe: 66, header_error: None, end: AVERROR_EOF, block_align: 1 },
    DerfFixture { name: "derf_empty", input: "tests/derf/derf_empty.adp.hex", reference: "tests/derf/derf_empty.adp.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
];

#[test]
fn oracle_derf_demux() {
    for f in DERF_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = DerfDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_ne!(r.rc, 0, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        compare_format(f.name, &r, &ctx, "derf", "Xilam DERF");
        compare_stream(f.name, &r, &ctx.streams[0], AV_CODEC_ID_DERF_DPCM, &Owned { duration: true, start_time: false, bit_rate: false });
        assert_eq!(ctx.streams[0].codecpar.format, AV_SAMPLE_FMT_S16, "{}: sample fmt", f.name);
        assert_eq!(ctx.streams[0].codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(ctx.streams[0].codecpar.codec_tag, 0, "{}: codec tag", f.name);

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        let mut payload = Vec::new();
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos", f.name),
            }
            assert_eq!(p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0, rp.corrupt(), "{}: pkt {idx} corrupt", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
            payload.extend_from_slice(p.data());
        }
        // ff_pcm_read_packet returns the raw payload after the 12-byte header.
        assert_eq!(payload, data.get(12..).unwrap_or(&[]), "{}: payload", f.name);
    }
}

// ---------------------------------------------------------------------------
// DAUD (demux + mux)
// ---------------------------------------------------------------------------

struct DaudFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Whether muxing the demuxed packets reproduces the input file.
    roundtrip: bool,
}

const DAUD_FIXTURES: &[DaudFixture] = &[
    DaudFixture { name: "daud_basic", input: "tests/daud/daud_basic.daud.hex", reference: "tests/daud/daud_basic.daud.ffprobe.txt", roundtrip: true },
    DaudFixture { name: "daud_trunc", input: "tests/daud/daud_trunc.daud.hex", reference: "tests/daud/daud_trunc.daud.ffprobe.txt", roundtrip: false },
    DaudFixture { name: "daud_empty", input: "tests/daud/daud_empty.daud.hex", reference: "tests/daud/daud_empty.daud.ffprobe.txt", roundtrip: true },
];

#[test]
fn oracle_daud_demux_and_mux() {
    for f in DAUD_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = DaudDemuxer::new();
        assert_eq!(demux.probe(&data), 0, "{}: no read_probe upstream", f.name);

        let (mut ctx, packets, end) = demux_all(f.name, &mut demux, &data);
        assert_eq!(end, AVERROR_EOF, "{}: end of stream", f.name);
        compare_format(f.name, &r, &ctx, "daud", "D-Cinema audio");
        compare_stream(f.name, &r, &ctx.streams[0], AV_CODEC_ID_PCM_S24DAUD, &Owned { duration: false, start_time: false, bit_rate: true });
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_tag, rustmpeg_formats_raw::daud::DAUD_CODEC_TAG, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.block_align, 18, "{}: block align", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 24, "{}: bits per coded sample", f.name);

        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap(), "{}: pkt {idx} pos", f.name);
            assert_eq!(p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0, rp.corrupt(), "{}: pkt {idx} corrupt", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
        }

        if f.roundtrip {
            let mut mux = DaudMuxer::new();
            let mut out = MemoryIo::new_writable();
            mux.write_header(&mut ctx, &mut out).unwrap_or_else(|e| panic!("{}: mux header {e}", f.name));
            for (i, p) in packets.iter().enumerate() {
                mux.write_packet(&mut ctx, &mut out, p).unwrap_or_else(|e| panic!("{}: mux pkt {i} {e}", f.name));
            }
            mux.write_trailer(&mut ctx, &mut out).unwrap();
            assert_bytes_eq(f.name, &out.into_bytes(), &data);
        }
    }

    // daud_init(): 6 channels at 96000 Hz are mandatory.
    let mut mux = DaudMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut empty = AVFormatContext::new("empty");
    assert_eq!(mux.write_header(&mut empty, &mut out).unwrap_err(), -22);
    let mut ctx = AVFormatContext::new("bad");
    let st = ctx.new_stream();
    st.codecpar.ch_layout.nb_channels = 2;
    st.codecpar.sample_rate = 44100;
    assert_eq!(mux.write_header(&mut ctx, &mut out).unwrap_err(), -22);
}

// ---------------------------------------------------------------------------
// iLBC (demux + mux)
// ---------------------------------------------------------------------------

struct IlbcFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
    /// Whether muxing the demuxed packets reproduces the input file.
    roundtrip: bool,
}

const ILBC_FIXTURES: &[IlbcFixture] = &[
    IlbcFixture { name: "ilbc_mode20", input: "tests/ilbc/ilbc_mode20.lbc.hex", reference: "tests/ilbc/ilbc_mode20.lbc.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF, roundtrip: true },
    IlbcFixture { name: "ilbc_mode30", input: "tests/ilbc/ilbc_mode30.lbc.hex", reference: "tests/ilbc/ilbc_mode30.lbc.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF, roundtrip: true },
    IlbcFixture { name: "ilbc_bad_magic", input: "tests/ilbc/ilbc_bad_magic.lbc.hex", reference: "tests/ilbc/ilbc_bad_magic.lbc.ffprobe.txt", probe: 100, header_error: Some(AVERROR_INVALIDDATA), end: 0, roundtrip: false },
    IlbcFixture { name: "ilbc_trunc_frame", input: "tests/ilbc/ilbc_trunc_frame.lbc.hex", reference: "tests/ilbc/ilbc_trunc_frame.lbc.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_INVALIDDATA, roundtrip: false },
    IlbcFixture { name: "ilbc_hdr_only", input: "tests/ilbc/ilbc_hdr_only.lbc.hex", reference: "tests/ilbc/ilbc_hdr_only.lbc.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF, roundtrip: true },
    IlbcFixture { name: "ilbc_short_hdr", input: "tests/ilbc/ilbc_short_hdr.lbc.hex", reference: "tests/ilbc/ilbc_short_hdr.lbc.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: 0, roundtrip: false },
    IlbcFixture { name: "ilbc_empty", input: "tests/ilbc/ilbc_empty.lbc.hex", reference: "tests/ilbc/ilbc_empty.lbc.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: 0, roundtrip: false },
];

#[test]
fn oracle_ilbc_demux_and_mux() {
    for f in ILBC_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = IlbcDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_ne!(r.rc, 0, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        compare_format(f.name, &r, &ctx, "ilbc", "iLBC storage");
        compare_stream(f.name, &r, &ctx.streams[0], AV_CODEC_ID_ILBC, &Owned { duration: false, start_time: true, bit_rate: true });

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
            assert_eq!(p.pos, rp.pos.unwrap(), "{}: pkt {idx} pos", f.name);
            assert_eq!(p.duration, rp.duration.unwrap(), "{}: pkt {idx} duration", f.name);
            assert_eq!(p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0, rp.corrupt(), "{}: pkt {idx} corrupt", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
        }

        if f.roundtrip {
            let mut mux = IlbcMuxer::new();
            let mut out = MemoryIo::new_writable();
            mux.write_header(&mut ctx, &mut out).unwrap_or_else(|e| panic!("{}: mux header {e}", f.name));
            for (i, p) in packets.iter().enumerate() {
                mux.write_packet(&mut ctx, &mut out, p).unwrap_or_else(|e| panic!("{}: mux pkt {i} {e}", f.name));
            }
            mux.write_trailer(&mut ctx, &mut out).unwrap();
            assert_bytes_eq(f.name, &out.into_bytes(), &data);
        }
    }

    // write_header selects the mode from block_align and rejects the rest.
    for (align, want) in [(38, MODE20_HEADER), (50, MODE30_HEADER)] {
        let mut ctx = AVFormatContext::new("mode");
        ctx.new_stream().codecpar.block_align = align;
        let mut out = MemoryIo::new_writable();
        IlbcMuxer::new().write_header(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), want, "block_align {align}: header");
    }
    let mut ctx = AVFormatContext::new("bad");
    ctx.new_stream().codecpar.block_align = 40;
    assert_eq!(
        IlbcMuxer::new().write_header(&mut ctx, &mut MemoryIo::new_writable()).unwrap_err(),
        -22
    );
}
