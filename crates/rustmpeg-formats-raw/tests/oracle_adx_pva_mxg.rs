//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small libavformat formats newly ported from release/9.1 into this crate:
//! ADX/AHX (`adxdec.c`, demuxer + `rawenc.c` muxer), TechnoTrend PVA
//! (`pva.c`, demuxer) and MxPEG clip (`mxg.c`, demuxer).
//!
//! Fixture bytes are embedded as hex under `tests/adx/`, `tests/pva/` and
//! `tests/mxg/`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time with
//!
//! ```text
//! ffprobe -v warning -fflags +noparse -show_format -show_streams \
//!         -show_packets -show_data_hash md5 [-f <fmt>] <file>
//! ```
//!
//! `-fflags +noparse` disables the libavcodec parsers that demux.c would
//! otherwise run between the demuxer and the packet output, so the reference
//! packets are exactly the packets the demuxer returns. `-f <fmt>` is used
//! for fixture groups without a working probe (the delivered MXG format has
//! no probe upstream at all).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * `pts`/`dts`/`duration` values not printed by the demuxer are filled by
//!   `compute_pkt_fields()`; the tests compare the fields each demuxer sets
//!   (ADX: pts + duration; PVA: pts; MXG: pts + dts) and assert the rest stay
//!   at the AVPacket defaults.
//! * `AV_PKT_FLAG_KEY` is added by demux.c for intra-only codecs; the ports
//!   never set it. `AV_PKT_FLAG_CORRUPT` comes from `av_get_packet()` short
//!   reads (and the ADX demuxer only clears it for a trimmed packet), so it
//!   is compared.
//! * width/height/sample_rate/channel counts for PVA are extracted by
//!   `find_stream_info` from the elementary streams; only the stream
//!   parameters the demuxer creates are compared there.
//!
//! The ADX muxer (`ff_adx_muxer`) is checked byte-identically: remuxing an
//! ADX file's packets with the system `ffmpeg -c copy -f adx` output must be
//! reproduced exactly (including the sample-count patch at offset 12), and
//! prepending the demuxed extradata as a packet must rebuild the original
//! encoder output byte for byte.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_ADX, AV_CODEC_ID_AHX, AV_CODEC_ID_MP2, AV_CODEC_ID_MPEG2VIDEO,
    AV_CODEC_ID_MXPEG, AV_CODEC_ID_PCM_ALAW, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{AdxDemuxer, AdxMuxer, MxgDemuxer, PvaDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag};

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
// Shared helpers
// ---------------------------------------------------------------------------

fn compare_payload(label: &str, idx: usize, p: &rustmpeg_util::AVPacket, rp: &RefPacket) {
    if let Some(hash) = &rp.data_hash {
        assert_eq!(md5_hex(p.data()), *hash, "{label}: pkt {idx} md5");
    }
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

fn compare_format(label: &str, r: &Reference, ctx: &AVFormatContext, name: &str, long: &str) {
    assert_eq!(ctx.format_name, name, "{label}: format name");
    assert_eq!(ctx.format_long_name, long, "{label}: long name");
    assert_eq!(
        r.format_field("format_name"),
        Some(name),
        "{label}: ref format name"
    );
    assert_eq!(
        r.format_field("format_long_name"),
        Some(long),
        "{label}: ref long name"
    );
}

// ---------------------------------------------------------------------------
// ADX / AHX (demuxer + raw muxer)
// ---------------------------------------------------------------------------

struct AdxFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Reference was captured with `-f adx` (probe_score not meaningful).
    forced: bool,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
}

const ADX_FIXTURES: &[AdxFixture] = &[
    AdxFixture {
        name: "adx_basic",
        input: "tests/adx/adx_basic.adx.hex",
        reference: "tests/adx/adx_basic.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_multi_pkt",
        input: "tests/adx/adx_multi_pkt.adx.hex",
        reference: "tests/adx/adx_multi_pkt.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_stereo",
        input: "tests/adx/adx_stereo.adx.hex",
        reference: "tests/adx/adx_stereo.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_partial",
        input: "tests/adx/adx_partial.adx.hex",
        reference: "tests/adx/adx_partial.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_eof_block",
        input: "tests/adx/adx_eof_block.adx.hex",
        reference: "tests/adx/adx_eof_block.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_ahx",
        input: "tests/adx/adx_ahx.adx.hex",
        reference: "tests/adx/adx_ahx.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_ahx_small",
        input: "tests/adx/adx_ahx_small.adx.hex",
        reference: "tests/adx/adx_ahx_small.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_zero_ch",
        input: "tests/adx/adx_zero_ch.adx.hex",
        reference: "tests/adx/adx_zero_ch.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    AdxFixture {
        name: "adx_zero_rate",
        input: "tests/adx/adx_zero_rate.adx.hex",
        reference: "tests/adx/adx_zero_rate.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    AdxFixture {
        name: "adx_unsup",
        input: "tests/adx/adx_unsup.adx.hex",
        reference: "tests/adx/adx_unsup.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    AdxFixture {
        name: "adx_min_hdr",
        input: "tests/adx/adx_min_hdr.adx.hex",
        reference: "tests/adx/adx_min_hdr.adx.ffprobe.txt",
        forced: true,
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
    },
    AdxFixture {
        name: "adx_hdr_past",
        input: "tests/adx/adx_hdr_past.adx.hex",
        reference: "tests/adx/adx_hdr_past.adx.ffprobe.txt",
        forced: true,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    AdxFixture {
        name: "adx_hdr8",
        input: "tests/adx/adx_hdr8.adx.hex",
        reference: "tests/adx/adx_hdr8.adx.ffprobe.txt",
        forced: true,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    AdxFixture {
        name: "adx_bad_magic",
        input: "tests/adx/adx_bad_magic.adx.hex",
        reference: "tests/adx/adx_bad_magic.adx.ffprobe.txt",
        forced: true,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    AdxFixture {
        name: "adx_tiny_payload",
        input: "tests/adx/adx_tiny_payload.adx.hex",
        reference: "tests/adx/adx_tiny_payload.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    AdxFixture {
        name: "adx_enc",
        input: "tests/adx/adx_enc.adx.hex",
        reference: "tests/adx/adx_enc.adx.ffprobe.txt",
        forced: false,
        probe: 75,
        header_error: None,
        end: AVERROR_EOF,
    },
];

#[test]
fn adx_probe_edges() {
    // Valid minimal header (offset 8, copyright at 6..12).
    let ok = [
        0x80u8, 0x00, 0x00, 0x08, 0x03, 0x12, b'(', b'c', b')', b'C', b'R', b'I',
    ];
    assert_eq!(rustmpeg_formats_raw::adx::probe_bytes(&ok), 75);

    // Wrong magic.
    let mut bad = ok.clone();
    bad[0] = 0x7f;
    assert_eq!(rustmpeg_formats_raw::adx::probe_bytes(&bad), 0);
    // Header offset below 8.
    let mut bad = ok.clone();
    bad[2..4].copy_from_slice(&[0, 4]);
    assert_eq!(rustmpeg_formats_raw::adx::probe_bytes(&bad), 0);
    // Header offset pointing past the buffer.
    let mut bad = ok.clone();
    bad[2..4].copy_from_slice(&[0, 200]);
    assert_eq!(rustmpeg_formats_raw::adx::probe_bytes(&bad), 0);
    // Missing copyright string.
    let mut bad = ok.clone();
    bad[6..12].copy_from_slice(b"XXXXXX");
    assert_eq!(rustmpeg_formats_raw::adx::probe_bytes(&bad), 0);
    // Short buffer.
    assert_eq!(rustmpeg_formats_raw::adx::probe_bytes(&ok[..5]), 0);
}

#[test]
fn oracle_adx_demux() {
    for f in ADX_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = AdxDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        compare_format(f.name, &r, &ctx, "adx", "CRI ADX");
        compare_probe(f.name, &r, f.forced, f.probe);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_type"),
            Some("audio"),
            "{}: ref codec type",
            f.name
        );
        let codec_name = match st.codecpar.codec_id {
            AV_CODEC_ID_ADPCM_ADX => "adpcm_adx",
            AV_CODEC_ID_AHX => "ahx",
            other => panic!("{}: unexpected codec id {other}", f.name),
        };
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some(codec_name),
            "{}: ref codec name",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.time_base,
            r.stream_rational(0, "time_base"),
            "{}: time base",
            f.name
        );
        assert_eq!(
            i64::from(st.codecpar.sample_rate),
            r.stream_i64(0, "sample_rate").unwrap(),
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            i64::from(st.codecpar.ch_layout.nb_channels),
            r.stream_i64(0, "channels").unwrap(),
            "{}: channels",
            f.name
        );
        // adxdec.c assigns nb_channels directly; the mask stays 0.
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            r.stream_field(0, "channel_layout"),
            Some("unknown"),
            "{}: ref channel layout",
            f.name
        );
        assert_eq!(
            st.codecpar.extradata.len() as i64,
            r.stream_i64(0, "extradata_size").unwrap(),
            "{}: extradata size",
            f.name
        );
        assert_eq!(
            md5_hex(&st.codecpar.extradata),
            r.stream_field(0, "extradata_hash")
                .unwrap()
                .strip_prefix("MD5:")
                .unwrap(),
            "{}: extradata hash",
            f.name
        );
        if let Some(br) = r.stream_i64(0, "bit_rate") {
            assert_eq!(st.codecpar.bit_rate, br, "{}: bit rate", f.name);
        } else {
            assert_eq!(st.codecpar.bit_rate, 0, "{}: bit rate unset", f.name);
        }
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
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.pts,
                rp.pts.unwrap_or(AV_NOPTS_VALUE),
                "{}: pkt {idx} pts",
                f.name
            );
            // dts is interpolated by demux.c, never set by adxdec.c.
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            assert_eq!(
                p.duration,
                rp.duration.unwrap_or(0),
                "{}: pkt {idx} duration",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert_eq!(
                p.time_base, ctx.streams[0].time_base,
                "{}: pkt {idx} time base",
                f.name
            );
            // KEY is added by demux.c (intra-only codec), not the demuxer.
            assert!(
                !rp.key() || !p.is_key(),
                "{}: pkt {idx} key left to demux.c",
                f.name
            );
            assert!(rp.key(), "{}: pkt {idx} ref key", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }
}

#[test]
fn oracle_adx_mux() {
    let enc = load_hex("tests/adx/adx_enc.adx.hex");
    let remux = load_hex("tests/adx/adx_remux.adx.hex");

    // Demux the encoder output: header extradata + payload packets.
    let mut demux = AdxDemuxer::new();
    let mut ctx = AVFormatContext::new("adx_enc");
    let mut io = MemoryIo::from_slice(&enc);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let extradata = ctx.streams[0].codecpar.extradata.clone();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(packets.len(), 2, "adx_enc: packet count");

    // A: ffmpeg -i enc.adx -c copy -f adx  (packets only, trailer patches the
    // sample count at offset 12 of the header-less stream).
    let mut mux = AdxMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut ctx, &mut out, p).unwrap();
    }
    mux.write_trailer_seekable(&ctx, &mut out).unwrap();
    assert_eq!(out.as_bytes(), remux.as_slice(), "adx remux byte exact");

    // B: the encoder writes the header as its first packet, so prepending the
    // demuxed extradata and patching the trailer rebuilds enc.adx.
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let mut header_pkt = rustmpeg_util::AVPacket::new(&extradata);
    header_pkt.stream_index = 0;
    mux.write_packet(&mut ctx, &mut out, &header_pkt).unwrap();
    for p in &packets {
        mux.write_packet(&mut ctx, &mut out, p).unwrap();
    }
    mux.write_trailer_seekable(&ctx, &mut out).unwrap();
    assert_eq!(
        out.as_bytes(),
        enc.as_slice(),
        "adx header + packets byte exact"
    );
}

#[test]
fn adx_mux_trailer_edge_cases() {
    // Non-seekable trailer: only a flush, no patch.
    let mut mux = AdxMuxer::new();
    let mut ctx = AVFormatContext::new("edge");
    ctx.new_stream().codecpar.ch_layout.nb_channels = 1;
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let pkt = rustmpeg_util::AVPacket::new(&[0u8; 18]);
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    let before = out.as_bytes().to_vec();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    assert_eq!(out.as_bytes(), before.as_slice());

    // file_size < 36: the signed sample count becomes a huge uint64_t, so
    // adx_write_trailer leaves the file alone.
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    mux.write_trailer_seekable(&ctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), vec![0u8; 18]);

    // Zero channels would divide by zero upstream; the port reports EINVAL.
    ctx.streams[0].codecpar.ch_layout.nb_channels = 0;
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_trailer_seekable(&ctx, &mut out).unwrap_err(), -22);
}

// ---------------------------------------------------------------------------
// PVA
// ---------------------------------------------------------------------------

struct PvaFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    forced: bool,
    probe: i32,
    end: i32,
}

const PVA_FIXTURES: &[PvaFixture] = &[
    PvaFixture {
        name: "pva_video",
        input: "tests/pva/pva_video.pva.hex",
        reference: "tests/pva/pva_video.pva.ffprobe.txt",
        forced: false,
        probe: 50,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_cont",
        input: "tests/pva/pva_cont.pva.hex",
        reference: "tests/pva/pva_cont.pva.ffprobe.txt",
        forced: false,
        probe: 50,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_mixed",
        input: "tests/pva/pva_mixed.pva.hex",
        reference: "tests/pva/pva_mixed.pva.ffprobe.txt",
        forced: false,
        probe: 50,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_probe_one",
        input: "tests/pva/pva_probe_one.pva.hex",
        reference: "tests/pva/pva_probe_one.pva.ffprobe.txt",
        forced: false,
        probe: 25,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_trunc",
        input: "tests/pva/pva_trunc.pva.hex",
        reference: "tests/pva/pva_trunc.pva.ffprobe.txt",
        forced: false,
        probe: 25,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_audio_short_hdr",
        input: "tests/pva/pva_audio_short_hdr.pva.hex",
        reference: "tests/pva/pva_audio_short_hdr.pva.ffprobe.txt",
        forced: false,
        probe: 25,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_audio_nopts",
        input: "tests/pva/pva_audio_nopts.pva.hex",
        reference: "tests/pva/pva_audio_nopts.pva.ffprobe.txt",
        forced: false,
        probe: 25,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_audio_recover",
        input: "tests/pva/pva_audio_recover.pva.hex",
        reference: "tests/pva/pva_audio_recover.pva.ffprobe.txt",
        forced: false,
        probe: 50,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_bad_sync",
        input: "tests/pva/pva_bad_sync.pva.hex",
        reference: "tests/pva/pva_bad_sync.pva.ffprobe.txt",
        forced: true,
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_bad_stream",
        input: "tests/pva/pva_bad_stream.pva.hex",
        reference: "tests/pva/pva_bad_stream.pva.ffprobe.txt",
        forced: true,
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_long",
        input: "tests/pva/pva_long.pva.hex",
        reference: "tests/pva/pva_long.pva.ffprobe.txt",
        forced: true,
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
    PvaFixture {
        name: "pva_reserved",
        input: "tests/pva/pva_reserved.pva.hex",
        reference: "tests/pva/pva_reserved.pva.ffprobe.txt",
        forced: true,
        probe: 0,
        end: AVERROR_INVALIDDATA,
    },
];

#[test]
fn oracle_pva_demux() {
    for f in PVA_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = PvaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        compare_format(f.name, &r, &ctx, "pva", "TechnoTrend PVA");
        compare_probe(f.name, &r, f.forced, f.probe);

        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ref stream count", f.name);
        let video = &ctx.streams[0];
        assert_eq!(
            video.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: video type",
            f.name
        );
        assert_eq!(
            video.codecpar.codec_id, AV_CODEC_ID_MPEG2VIDEO,
            "{}: video codec",
            f.name
        );
        assert_eq!(video.codecpar.codec_tag, 0, "{}: video codec tag", f.name);
        assert_eq!(
            video.codecpar.width, 0,
            "{}: video width from bitstream",
            f.name
        );
        assert_eq!(
            video.codecpar.height, 0,
            "{}: video height from bitstream",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some("mpeg2video"),
            "{}: ref video codec",
            f.name
        );
        assert_eq!(
            video.time_base,
            r.stream_rational(0, "time_base"),
            "{}: video tb",
            f.name
        );
        assert_eq!(
            video.time_base,
            AVRational::new(1, 90000),
            "{}: video tb value",
            f.name
        );
        let audio = &ctx.streams[1];
        assert_eq!(
            audio.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: audio type",
            f.name
        );
        assert_eq!(
            audio.codecpar.codec_id, AV_CODEC_ID_MP2,
            "{}: audio codec",
            f.name
        );
        assert_eq!(audio.codecpar.codec_tag, 0, "{}: audio codec tag", f.name);
        assert_eq!(
            r.stream_field(1, "codec_name"),
            Some("mp2"),
            "{}: ref audio codec",
            f.name
        );
        assert_eq!(
            audio.time_base,
            r.stream_rational(1, "time_base"),
            "{}: audio tb",
            f.name
        );
        assert_eq!(
            audio.time_base,
            AVRational::new(1, 90000),
            "{}: audio tb value",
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
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.pts,
                rp.pts.unwrap_or(AV_NOPTS_VALUE),
                "{}: pkt {idx} pts",
                f.name
            );
            // dts is interpolated by demux.c, never set by pva.c.
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            assert_eq!(
                p.duration,
                rp.duration.unwrap_or(0),
                "{}: pkt {idx} duration",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert!(
                !rp.key() || !p.is_key(),
                "{}: pkt {idx} key left to demux.c",
                f.name
            );
            assert_eq!(
                p.time_base, ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt {idx} time base",
                f.name
            );
            compare_payload(f.name, idx, p, rp);
        }
    }
}

#[test]
fn oracle_pva_read_timestamp() {
    // pva_read_timestamp() scans for the next timestamp of a stream: the
    // first video packet at pos 0 carries pts 90000.
    let data = load_hex("tests/pva/pva_video.pva.hex");
    let mut demux = PvaDemuxer::new();
    let mut io = MemoryIo::from_slice(&data);
    let mut pos = 0i64;
    let ts = demux.read_timestamp(&mut io, 0, &mut pos, i64::MAX);
    assert_eq!(ts, 90000);

    // A stream index that never appears keeps scanning and returns NOPTS.
    let mut pos = 0i64;
    let ts = demux.read_timestamp(&mut io, 7, &mut pos, i64::MAX);
    assert_eq!(ts, AV_NOPTS_VALUE);
}

// ---------------------------------------------------------------------------
// MXG (MxPEG clip)
// ---------------------------------------------------------------------------

struct MxgFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    end: i32,
}

const MXG_FIXTURES: &[MxgFixture] = &[
    MxgFixture {
        name: "mxg_video",
        input: "tests/mxg/mxg_video.mxg.hex",
        reference: "tests/mxg/mxg_video.mxg.ffprobe.txt",
        end: AVERROR_EOF,
    },
    MxgFixture {
        name: "mxg_two",
        input: "tests/mxg/mxg_two.mxg.hex",
        reference: "tests/mxg/mxg_two.mxg.ffprobe.txt",
        end: AVERROR_EOF,
    },
    MxgFixture {
        name: "mxg_audio",
        input: "tests/mxg/mxg_audio.mxg.hex",
        reference: "tests/mxg/mxg_audio.mxg.ffprobe.txt",
        end: AVERROR_EOF,
    },
    MxgFixture {
        name: "mxg_eoi_first",
        input: "tests/mxg/mxg_eoi_first.mxg.hex",
        reference: "tests/mxg/mxg_eoi_first.mxg.ffprobe.txt",
        end: AVERROR_EOF,
    },
    MxgFixture {
        name: "mxg_trunc",
        input: "tests/mxg/mxg_trunc.mxg.hex",
        reference: "tests/mxg/mxg_trunc.mxg.ffprobe.txt",
        end: AVERROR_EOF,
    },
    MxgFixture {
        name: "mxg_com_nomxf",
        input: "tests/mxg/mxg_com_nomxf.mxg.hex",
        reference: "tests/mxg/mxg_com_nomxf.mxg.ffprobe.txt",
        end: AVERROR_EOF,
    },
    MxgFixture {
        name: "mxg_bad_len",
        input: "tests/mxg/mxg_bad_len.mxg.hex",
        reference: "tests/mxg/mxg_bad_len.mxg.ffprobe.txt",
        end: -22,
    },
    MxgFixture {
        name: "mxg_big_audio",
        input: "tests/mxg/mxg_big_audio.mxg.hex",
        reference: "tests/mxg/mxg_big_audio.mxg.ffprobe.txt",
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_mxg_demux() {
    for f in MXG_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = MxgDemuxer::new();
        // mxg.c has no read_probe.
        assert_eq!(demux.probe(&data), 0, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        compare_format(f.name, &r, &ctx, "mxg", "MxPEG clip");

        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ref stream count", f.name);
        let video = &ctx.streams[0];
        assert_eq!(
            video.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: video type",
            f.name
        );
        assert_eq!(
            video.codecpar.codec_id, AV_CODEC_ID_MXPEG,
            "{}: video codec",
            f.name
        );
        assert_eq!(video.codecpar.codec_tag, 0, "{}: video codec tag", f.name);
        assert_eq!(
            video.codecpar.width, 0,
            "{}: video width from bitstream",
            f.name
        );
        assert_eq!(
            video.codecpar.height, 0,
            "{}: video height from bitstream",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some("mxpeg"),
            "{}: ref video codec",
            f.name
        );
        assert_eq!(
            video.time_base,
            r.stream_rational(0, "time_base"),
            "{}: video tb",
            f.name
        );
        let audio = &ctx.streams[1];
        assert_eq!(
            audio.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: audio type",
            f.name
        );
        assert_eq!(
            audio.codecpar.codec_id, AV_CODEC_ID_PCM_ALAW,
            "{}: audio codec",
            f.name
        );
        assert_eq!(audio.codecpar.codec_tag, 0, "{}: audio codec tag", f.name);
        assert_eq!(
            r.stream_field(1, "codec_name"),
            Some("pcm_alaw"),
            "{}: ref audio codec",
            f.name
        );
        assert_eq!(
            audio.time_base,
            r.stream_rational(1, "time_base"),
            "{}: audio tb",
            f.name
        );
        assert_eq!(audio.codecpar.sample_rate, 8000, "{}: audio rate", f.name);
        assert_eq!(
            r.stream_i64(1, "sample_rate"),
            Some(8000),
            "{}: ref audio rate",
            f.name
        );
        assert_eq!(
            audio.codecpar.ch_layout.nb_channels, 1,
            "{}: audio channels",
            f.name
        );
        assert_eq!(
            r.stream_i64(1, "channels"),
            Some(1),
            "{}: ref audio channels",
            f.name
        );
        assert_eq!(
            audio.codecpar.ch_layout.mask, 0x4,
            "{}: audio layout mask",
            f.name
        );
        assert_eq!(
            r.stream_field(1, "channel_layout"),
            Some("mono"),
            "{}: ref layout",
            f.name
        );
        assert_eq!(
            audio.codecpar.bits_per_coded_sample, 8,
            "{}: audio bits",
            f.name
        );
        assert_eq!(
            r.stream_i64(1, "bits_per_sample"),
            Some(8),
            "{}: ref audio bits",
            f.name
        );
        assert_eq!(
            audio.codecpar.block_align, 1,
            "{}: audio block align",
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
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            // mxg.c never sets pkt->pos.
            assert_eq!(p.pos, -1, "{}: pkt {idx} pos untouched", f.name);
            assert_eq!(rp.pos, None, "{}: pkt {idx} ref pos N/A", f.name);
            assert_eq!(
                p.pts,
                rp.pts.unwrap_or(AV_NOPTS_VALUE),
                "{}: pkt {idx} pts",
                f.name
            );
            assert_eq!(
                p.dts,
                rp.dts.unwrap_or(AV_NOPTS_VALUE),
                "{}: pkt {idx} dts",
                f.name
            );
            // mxg.c never sets duration; demux.c derives it for audio.
            assert_eq!(
                p.duration, 0,
                "{}: pkt {idx} duration left to demux.c",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT,
                0,
                "{}: pkt {idx} corrupt untouched",
                f.name
            );
            // KEY is added by demux.c for the A-law audio stream.
            assert!(
                !rp.key() || !p.is_key(),
                "{}: pkt {idx} key left to demux.c",
                f.name
            );
            assert_eq!(
                p.time_base, ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt {idx} time base",
                f.name
            );
            compare_payload(f.name, idx, p, rp);
        }
    }
}
