//! Differential oracle test for the WavArc demuxer against FFmpeg 9.1.
//!
//! No WavArc sample exists in the FATE suite or on samples.ffmpeg.org (the
//! release/9.1 tree has no `wavarc` test data either), so the fixtures were
//! crafted from the header logic of `libavformat/wavarc.c`:
//!
//! * `filename_len`, filename, zero separator, codec tag;
//! * a 36-byte block whose `[4..8)` u32 drives `data_end = tell + 16 + value`
//!   and whose `[16..)` is the `RIFF....WAVEfmt ` header;
//! * the fmt body (`fmt_len` bytes) that becomes extradata after those 36
//!   bytes (channels at +38, sample rate at +40, bits at +50);
//! * chunks up to `data`, then the payload chopped into 1024-byte packets.
//!
//! Each `tests/wavarc/<name>.wa.hex` is the input; the matching
//! `<name>.ffprobe.txt` was captured at dev time with
//! `ffprobe -show_format -show_streams -show_packets -show_data_hash md5`
//! (FFmpeg 9.1, Gyan full build). Packet expectations (size, pos, corrupt
//! flag, payload md5) and stream fields are read back field by field from
//! those references.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * owned: codec id/tag, channel layout, sample rate, stream time base,
//!   start_time 0, packet size/pos, `AV_PKT_FLAG_CORRUPT` on short reads, EOF.
//! * added later by `compute_pkt_fields()`/`ff_is_intra_only()`: the KEY flag
//!   (`K__` in ffprobe). WavArc is `AVFMT_NOTIMESTAMPS` and the demuxer sets no
//!   timestamps, so pts/dts/duration stay `N/A` in ffprobe and at their
//!   defaults (AV_NOPTS_VALUE / AV_NOPTS_VALUE / 0) here.
//!
//! Four fixtures (bad codec tag, 3 channels, fmt_len 12, sample rate 0) pass
//! the demuxer header but cannot be opened by the WavArc decoder, so ffprobe
//! exits 1 without printing a stream. Their expectations are marked
//! `self_stream` and were cross-checked against ffmpeg's log output
//! (`48000 Hz, stereo`, `32000 Hz, 2.1`, `11025 Hz, mono`, `stereo` with the
//! time base left at 0/1) and against the C code.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_WAVARC, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::WavArcDemuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, mktag, pkt_flag,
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

fn parse_tag(s: &str) -> u32 {
    let b = s.as_bytes();
    assert_eq!(b.len(), 4, "fourcc {s}");
    mktag(b[0], b[1], b[2], b[3]) as u32
}

fn parse_rational(s: &str) -> (i32, i32) {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("rational {s}"));
    (n.parse().unwrap(), d.parse().unwrap())
}

/// `av_channel_layout_default` name -> mask for the layouts used here.
fn layout_mask(name: &str) -> u64 {
    match name {
        "mono" => 0x4,
        "stereo" => 0x3,
        "2.1" => 0xB,
        other => panic!("unhandled channel layout {other}"),
    }
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProbePacket {
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: i64,
    /// ffprobe's K/C/D/T flag string.
    flags: String,
    /// `MD5:...` payload hash (without prefix).
    data_hash: Option<String>,
}

#[derive(Debug, Clone)]
struct ProbeStream {
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    channel_layout: String,
    time_base: (i32, i32),
    start_pts: Option<i64>,
}

#[derive(Debug, Clone)]
struct ProbeFormat {
    format_name: String,
    format_long_name: String,
    probe_score: Option<i32>,
}

#[derive(Debug, Default)]
struct ProbeRef {
    rc: i32,
    format: Option<ProbeFormat>,
    stream: Option<ProbeStream>,
    packets: Vec<ProbePacket>,
}

fn parse_ffprobe(path: &str) -> ProbeRef {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = ProbeRef::default();
    let mut section = String::new();
    let mut packet: Option<ProbePacket> = None;
    let mut stream: Vec<(String, String)> = Vec::new();
    let mut format: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        match line {
            "[PACKET]" => {
                packet = Some(ProbePacket {
                    pts: None,
                    dts: None,
                    duration: None,
                    size: 0,
                    pos: 0,
                    flags: String::new(),
                    data_hash: None,
                })
            }
            "[/PACKET]" => out.packets.push(packet.take().expect("packet block")),
            "[STREAM]" => {
                section = "stream".into();
                stream.clear();
            }
            "[/STREAM]" => {
                let get = |k: &str| {
                    stream
                        .iter()
                        .find(|(key, _)| key == k)
                        .map(|(_, v)| v.clone())
                        .unwrap_or_else(|| panic!("{path}: stream missing {k}"))
                };
                out.stream = Some(ProbeStream {
                    codec_tag: parse_tag(&get("codec_tag_string")),
                    sample_rate: get("sample_rate").parse().unwrap(),
                    channels: get("channels").parse().unwrap(),
                    channel_layout: get("channel_layout"),
                    time_base: parse_rational(&get("time_base")),
                    start_pts: get("start_pts").parse().ok(),
                });
                section.clear();
            }
            "[FORMAT]" => {
                section = "format".into();
                format.clear();
            }
            "[/FORMAT]" => {
                let get = |k: &str| {
                    format
                        .iter()
                        .find(|(key, _)| key == k)
                        .map(|(_, v)| v.clone())
                };
                out.format = Some(ProbeFormat {
                    format_name: get("format_name").unwrap_or_default(),
                    format_long_name: get("format_long_name").unwrap_or_default(),
                    probe_score: get("probe_score").and_then(|v| v.parse().ok()),
                });
                section.clear();
            }
            _ => {
                let Some((key, val)) = line.split_once('=') else {
                    continue;
                };
                if let Some(p) = packet.as_mut() {
                    let num = |v: &str| v.parse::<i64>().ok();
                    match key {
                        "pts" => p.pts = num(val),
                        "dts" => p.dts = num(val),
                        "duration" => p.duration = num(val),
                        "size" => p.size = val.parse().expect("size"),
                        "pos" => p.pos = val.parse().expect("pos"),
                        "flags" => p.flags = val.to_string(),
                        "data_hash" => p.data_hash = val.strip_prefix("MD5:").map(str::to_string),
                        _ => {}
                    }
                } else if section == "stream" {
                    stream.push((key.to_string(), val.to_string()));
                } else if section == "format" {
                    format.push((key.to_string(), val.to_string()));
                } else if key == "rc" && val.ends_with(']') {
                    out.rc = val.trim_end_matches(']').parse().unwrap();
                }
            }
        }
    }
    if let Some(last) = text.lines().last() {
        if let Some(rc) = last.trim().strip_prefix("[rc=") {
            out.rc = rc.trim_end_matches(']').parse().unwrap();
        }
    }
    assert!(packet.is_none(), "{path}: unterminated packet block");
    out
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Explicit stream expectation for files ffprobe cannot fully open because
/// the WavArc decoder rejects them (verified against ffmpeg's stderr log).
struct SelfStream {
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    mask: u64,
    time_base: (i32, i32),
}

struct SelfPacket {
    size: usize,
    pos: i64,
    corrupt: bool,
    md5: &'static str,
}

struct Fixture {
    name: &'static str,
    /// `wavarc_probe` score.
    probe: i32,
    /// `wavarc_read_header` error (None = success).
    header_error: Option<i32>,
    /// Used instead of the ffprobe [STREAM] block when the decoder rejects the
    /// file (ffprobe exits 1 without printing a stream).
    self_stream: Option<SelfStream>,
    self_packets: &'static [SelfPacket],
}

const fn ok(name: &'static str, probe: i32) -> Fixture {
    Fixture {
        name,
        probe,
        header_error: None,
        self_stream: None,
        self_packets: &[],
    }
}

const fn hdr_err(name: &'static str, probe: i32) -> Fixture {
    Fixture {
        name,
        probe,
        header_error: Some(AVERROR_INVALIDDATA),
        self_stream: None,
        self_packets: &[],
    }
}

const FIXTURES: &[Fixture] = &[
    // Full ffprobe oracle (header succeeds, decoder opens).
    ok("wa_0cpy_stereo_48k", 66),
    ok("wa_0cpy_mono_8k_exact", 66),
    ok("wa_0cpy_u8_mono", 66),
    ok("wa_1dif_stereo_44k1", 66),
    ok("wa_2slp_mono_16k", 66),
    ok("wa_5elp_stereo_22k", 66),
    ok("wa_tag_0CPY", 66),
    ok("wa_tag_1DIF", 66),
    ok("wa_tag_2SLP", 66),
    ok("wa_tag_3NLP", 66),
    ok("wa_tag_4ALP", 66),
    ok("wa_tag_5ELP", 66),
    // Chunk walking / data_end edge cases.
    ok("wa_junk_chunk", 66),
    ok("wa_chunk_past_eof", 66),
    ok("wa_no_data_chunk", 66),
    ok("wa_data_end_before_data", 66),
    ok("wa_data_end_past_eof", 66),
    ok("wa_data_size_mismatch", 66),
    ok("wa_data_huge_declared", 66),
    ok("wa_long_name", 66),
    // Header errors (ffprobe also exits 1).
    hdr_err("wa_bad_riff", 66),
    hdr_err("wa_bad_wave", 66),
    hdr_err("wa_bad_fmt", 66),
    hdr_err("wa_fmt_len_11", 66),
    hdr_err("wa_truncated_fmt", 66),
    hdr_err("wa_empty_filename", 0),
    hdr_err("wa_nonzero_sep", 0),
    hdr_err("wa_truncated_name", 0),
    hdr_err("wa_probe_short", 0),
    hdr_err("wa_probe_len0", 0),
    // Header succeeds but the decoder rejects the stream; ffprobe exits 1.
    Fixture {
        name: "wa_bad_id",
        probe: 0,
        header_error: None,
        self_stream: Some(SelfStream {
            codec_tag: mktag(b'Z', b'Z', b'Z', b'Z') as u32,
            sample_rate: 48000,
            channels: 2,
            mask: 0x3,
            time_base: (1, 48000),
        }),
        self_packets: &[SelfPacket {
            size: 40,
            pos: 67,
            corrupt: false,
            md5: "ea25cefb271109b8100c2126c98e6aa7",
        }],
    },
    Fixture {
        name: "wa_channels_3",
        probe: 66,
        header_error: None,
        self_stream: Some(SelfStream {
            codec_tag: mktag(b'0', b'C', b'P', b'Y') as u32,
            sample_rate: 32000,
            channels: 3,
            mask: 0xB,
            time_base: (1, 32000),
        }),
        self_packets: &[SelfPacket {
            size: 50,
            pos: 67,
            corrupt: false,
            md5: "d7f1b9d9495389504f765e77891e7283",
        }],
    },
    Fixture {
        name: "wa_fmt_len_12",
        probe: 66,
        header_error: None,
        self_stream: Some(SelfStream {
            codec_tag: mktag(b'0', b'C', b'P', b'Y') as u32,
            sample_rate: 11025,
            channels: 1,
            mask: 0x4,
            time_base: (1, 11025),
        }),
        self_packets: &[SelfPacket {
            size: 32,
            pos: 63,
            corrupt: false,
            md5: "70bc8f4b72a86921468bf8e8441dce51",
        }],
    },
    Fixture {
        // avpriv_set_pts_info() rejects 1/0, so the stream keeps time_base
        // 0/1 (ffmpeg logs "Ignoring attempt to set invalid timebase 1/0").
        name: "wa_rate_0",
        probe: 66,
        header_error: None,
        self_stream: Some(SelfStream {
            codec_tag: mktag(b'0', b'C', b'P', b'Y') as u32,
            sample_rate: 0,
            channels: 2,
            mask: 0x3,
            time_base: (0, 1),
        }),
        self_packets: &[SelfPacket {
            size: 30,
            pos: 67,
            corrupt: false,
            md5: "e1ddc330a34b1ee918060462bb1a8bb3",
        }],
    },
];

// ---------------------------------------------------------------------------
// Test
// ---------------------------------------------------------------------------

#[test]
fn oracle_wavarc_demux_fields_and_packets() {
    for f in FIXTURES {
        let base = format!("tests/wavarc/{}", f.name);
        let data = load_hex(&format!("{base}.wa.hex"));
        let reference = parse_ffprobe(&format!("{base}.ffprobe.txt"));

        let mut demux = WavArcDemuxer::new();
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
                // ffprobe fails on every fixture whose header does not parse.
                assert_eq!(reference.rc, 1, "{}: ffprobe should fail too", f.name);
                continue;
            }
        }

        assert_eq!(ctx.format_name, "wavarc", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Waveform Archiver",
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
            st.codecpar.codec_id, AV_CODEC_ID_WAVARC,
            "{}: codec id",
            f.name
        );
        assert_eq!(st.start_time, 0, "{}: start time", f.name);

        // Extradata = the 36-byte block + the fmt body; the RIFF header sits at
        // offset 16 and the fmt size at 32.
        let ex = &st.codecpar.extradata;
        assert!(ex.len() >= 36, "{}: extradata", f.name);
        assert_eq!(&ex[16..20], b"RIFF", "{}: extradata RIFF", f.name);
        assert_eq!(&ex[24..28], b"WAVE", "{}: extradata WAVE", f.name);
        assert_eq!(&ex[28..32], b"fmt ", "{}: extradata fmt", f.name);
        let fmt_len = u32::from_le_bytes([ex[32], ex[33], ex[34], ex[35]]);
        assert_eq!(
            ex.len(),
            36 + fmt_len as usize,
            "{}: extradata size",
            f.name
        );

        let time_base;
        match &f.self_stream {
            Some(ss) => {
                assert!(reference.stream.is_none(), "{}: ffprobe stream", f.name);
                assert_eq!(reference.rc, 1, "{}: ffprobe rc", f.name);
                assert_eq!(st.codecpar.codec_tag, ss.codec_tag, "{}: codec tag", f.name);
                assert_eq!(
                    st.codecpar.sample_rate, ss.sample_rate,
                    "{}: sample rate",
                    f.name
                );
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels, ss.channels,
                    "{}: channels",
                    f.name
                );
                assert_eq!(
                    st.codecpar.ch_layout.mask, ss.mask,
                    "{}: channel mask",
                    f.name
                );
                assert_eq!(
                    st.time_base,
                    AVRational::new(ss.time_base.0, ss.time_base.1),
                    "{}: time base",
                    f.name
                );
                time_base = st.time_base;
                for (idx, exp) in f.self_packets.iter().enumerate() {
                    let p = demux
                        .read_packet(&mut ctx, &mut io)
                        .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
                    assert_eq!(p.size(), exp.size, "{}: packet {idx} size", f.name);
                    assert_eq!(p.pos, exp.pos, "{}: packet {idx} pos", f.name);
                    assert_eq!(
                        p.flags & pkt_flag::CORRUPT != 0,
                        exp.corrupt,
                        "{}: packet {idx} corrupt",
                        f.name
                    );
                    assert_eq!(md5_hex(p.data()), exp.md5, "{}: packet {idx} md5", f.name);
                    assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: packet {idx} pts", f.name);
                    assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: packet {idx} dts", f.name);
                    assert_eq!(p.duration, 0, "{}: packet {idx} duration", f.name);
                    assert_eq!(p.time_base, time_base, "{}: packet {idx} time base", f.name);
                }
            }
            None => {
                assert_eq!(reference.rc, 0, "{}: ffprobe rc", f.name);
                let fmt = reference.format.as_ref().expect("format block");
                assert_eq!(fmt.format_name, "wavarc", "{}: ffprobe format", f.name);
                assert_eq!(
                    fmt.format_long_name, "Waveform Archiver",
                    "{}: ffprobe long name",
                    f.name
                );
                assert_eq!(
                    fmt.probe_score,
                    Some(f.probe),
                    "{}: ffprobe probe score",
                    f.name
                );

                let rs = reference.stream.as_ref().expect("stream block");
                assert_eq!(st.codecpar.codec_tag, rs.codec_tag, "{}: codec tag", f.name);
                assert_eq!(
                    st.codecpar.sample_rate, rs.sample_rate,
                    "{}: sample rate",
                    f.name
                );
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels, rs.channels,
                    "{}: channels",
                    f.name
                );
                assert_eq!(
                    st.codecpar.ch_layout.mask,
                    layout_mask(&rs.channel_layout),
                    "{}: channel mask ({})",
                    f.name,
                    rs.channel_layout
                );
                assert_eq!(
                    st.time_base,
                    AVRational::new(rs.time_base.0, rs.time_base.1),
                    "{}: time base",
                    f.name
                );
                assert_eq!(rs.start_pts, Some(0), "{}: ffprobe start pts", f.name);
                time_base = st.time_base;

                for (idx, exp) in reference.packets.iter().enumerate() {
                    let p = demux
                        .read_packet(&mut ctx, &mut io)
                        .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
                    assert_eq!(p.stream_index, 0, "{}: packet {idx} stream", f.name);
                    assert_eq!(p.size(), exp.size, "{}: packet {idx} size", f.name);
                    assert_eq!(p.pos, exp.pos, "{}: packet {idx} pos", f.name);
                    // No timestamps in this format: ffprobe prints N/A.
                    assert_eq!(exp.pts, None, "{}: ffprobe packet {idx} pts", f.name);
                    assert_eq!(exp.dts, None, "{}: ffprobe packet {idx} dts", f.name);
                    assert_eq!(
                        exp.duration, None,
                        "{}: ffprobe packet {idx} duration",
                        f.name
                    );
                    assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: packet {idx} pts", f.name);
                    assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: packet {idx} dts", f.name);
                    assert_eq!(p.duration, 0, "{}: packet {idx} duration", f.name);
                    // Only CORRUPT is set by av_get_packet(); KEY is added by
                    // demux.c for intra-only codecs.
                    assert_eq!(
                        p.flags & !pkt_flag::CORRUPT,
                        0,
                        "{}: packet {idx} flags",
                        f.name
                    );
                    assert_eq!(
                        p.flags & pkt_flag::CORRUPT != 0,
                        exp.flags.contains('C'),
                        "{}: packet {idx} corrupt",
                        f.name
                    );
                    if let Some(hash) = &exp.data_hash {
                        assert_eq!(md5_hex(p.data()), *hash, "{}: packet {idx} md5", f.name);
                    }
                    assert_eq!(p.time_base, time_base, "{}: packet {idx} time base", f.name);
                }
            }
        }

        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end of stream",
            f.name
        );
    }
}

#[test]
fn wavarc_probe_heuristics() {
    let tags = [b"0CPY", b"1DIF", b"2SLP", b"3NLP", b"4ALP", b"5ELP"];
    for tag in tags {
        let mut buf = vec![1u8, b'f', 0];
        buf.extend_from_slice(tag);
        buf.extend_from_slice(&[0u8; 8]);
        assert_eq!(WavArcDemuxer::new().probe(&buf), 66, "tag {tag:?}");
    }
    // Unknown tag.
    let mut bad = vec![1u8, b'f', 0];
    bad.extend_from_slice(b"ZZZZ");
    bad.extend_from_slice(&[0u8; 8]);
    assert_eq!(WavArcDemuxer::new().probe(&bad), 0);
    // Nonzero separator.
    assert_eq!(
        WavArcDemuxer::new().probe(&[1, b'f', 1, b'0', b'C', b'P', b'Y', 0]),
        0
    );
    // len == 0.
    assert_eq!(
        WavArcDemuxer::new().probe(&[0, 0, b'0', b'C', b'P', b'Y', 0]),
        0
    );
    // len + 6 >= buf_size (exactly 6 bytes after len is not enough).
    assert_eq!(
        WavArcDemuxer::new().probe(&[1, b'f', 0, b'0', b'C', b'P', b'Y']),
        0
    );
    assert_eq!(
        WavArcDemuxer::new().probe(&[1, b'f', 0, b'0', b'C', b'P', b'Y', 0]),
        66
    );
    // Zero padding: an all-zero buffer probes 0, never panics.
    assert_eq!(WavArcDemuxer::new().probe(&[]), 0);
    assert_eq!(WavArcDemuxer::new().probe(&[0u8; 64]), 0);
}

#[test]
fn wavarc_empty_input_header_fails() {
    // filename_len read as 0 at EOF -> AVERROR_INVALIDDATA.
    let mut demux = WavArcDemuxer::new();
    let mut ctx = AVFormatContext::new("empty");
    let mut io = MemoryIo::from_slice(&[]);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert!(ctx.streams.is_empty());
}

#[test]
fn wavarc_data_end_past_eof_reads_until_real_eof() {
    // data_end is int64: P + 16 + 0x... The stored size can claim more data
    // than the file has; av_get_packet() then returns a short (corrupt) packet
    // and the next call hits real EOF.
    let mut demux = WavArcDemuxer::new();
    let data = load_hex("tests/wavarc/wa_data_end_past_eof.wa.hex");
    let mut ctx = AVFormatContext::new("past_eof");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.size(), 700);
    assert_eq!(p.flags & pkt_flag::CORRUPT, pkt_flag::CORRUPT);
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}
