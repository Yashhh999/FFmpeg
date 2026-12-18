//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers ported from release/9.1: WADY (Marble WADY), DC STR (Sega
//! Dreamcast) and SDS (MIDI Sample Dump Standard).
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -hide_banner -f <fmt> -show_format -show_streams -show_packets`).
//! Every fixture is demuxed by the Rust port and compared field by field
//! against that oracle reference: stream fields, packet list and payload md5.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ffprobe packet `pts`/`dts`/`duration` are interpolated by
//!   `compute_pkt_fields()`; none of these demuxers set them, so the tests
//!   assert they stay at the AVPacket defaults and compare only
//!   size/pos/stream_index/corrupt against ffprobe.
//! * `channel_layout` names: WADY calls `av_channel_layout_default()`, while
//!   DCSTR/SDS only set `nb_channels` (mask stays 0). The ffprobe layout
//!   string is mapped back to its mask so the demuxer field is compared.
//! * `bits_per_sample` is `av_get_bits_per_sample(codec_id)`; the crate's
//!   `pcm::bits_per_sample` table was extended with the codecs these
//!   demuxers create (WADY/DERF 8, ADPCM_AICA 4) and is compared here.
//! * Payload md5 comes from `ffmpeg -f <fmt> -i file -map 0 -c copy -f data -`.
//!
//! None of the three formats has a muxer or encoder in FFmpeg 9.1, so all
//! fixtures are crafted from the C header logic (no byte-exact mux replay is
//! possible for this batch). The expected probe scores were cross-checked
//! against ffprobe auto-detection of the same files: wady = 66,
//! dcstr = 100, sds = 50 (AVPROBE_SCORE_MAX / 3 * 2, MAX, EXTENSION).
//!
//! End-of-stream trap: SDS checks `avio_feof()` before reading a packet. In
//! libavformat the EOF flag is only latched after a read actually hits EOF,
//! so a file that ends exactly on a packet boundary still enters the read
//! path, hits EOF in the `0xF07E` magic read and returns AVERROR_INVALIDDATA
//! (ffmpeg later logs a plain EOF only because `avformat_find_stream_info`
//! leaves the AVIO EOF flag set). The demuxer keeps that flag explicitly to
//! reproduce the C behaviour instead of treating `tell == size` as EOF.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_AICA, AV_CODEC_ID_PCM_S16LE_PLANAR, AV_CODEC_ID_PCM_U32LE,
    AV_CODEC_ID_WADY_DPCM, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{DcstrDemuxer, SdsDemuxer, WadyDemuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
    hashes::AvMd5,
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

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "wady_dpcm" => AV_CODEC_ID_WADY_DPCM,
        "adpcm_aica" => AV_CODEC_ID_ADPCM_AICA,
        "pcm_s16le_planar" => AV_CODEC_ID_PCM_S16LE_PLANAR,
        "pcm_u32le" => AV_CODEC_ID_PCM_U32LE,
        other => panic!("unmapped codec name {other}"),
    }
}

/// `av_get_bits_per_sample()` for the codecs these demuxers create (the
/// subset of the upstream table that is reachable here).
fn expected_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_WADY_DPCM => 8,
        AV_CODEC_ID_ADPCM_AICA => 4,
        AV_CODEC_ID_PCM_S16LE_PLANAR => 16,
        AV_CODEC_ID_PCM_U32LE => 32,
        _ => 0,
    }
}

/// `channel_layout` name -> native mask (the only layouts these fixtures can
/// produce).
fn layout_mask_from_name(name: &str) -> u64 {
    match name {
        "mono" => 0x4,
        "stereo" => 0x3,
        "unknown" => 0,
        other => panic!("unmapped channel layout {other}"),
    }
}

// ---------------------------------------------------------------------------
// Demux harness
// ---------------------------------------------------------------------------

/// Result of draining a demuxer: header context, demuxer packets, end error.
struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
    end: i32,
}

/// Run probe + read_header + read_packet loop. A zero-size packet is treated
/// as end of stream, exactly like `ff_read_packet` in demux.c.
fn demux_all(
    label: &str,
    demux: &mut dyn InputFormat,
    data: &[u8],
    probe: i32,
    header_error: Option<i32>,
) -> Option<Demuxed> {
    assert_eq!(demux.probe(data), probe, "{label}: probe");
    let mut ctx = AVFormatContext::new(label);
    let mut io = MemoryIo::from_slice(data);
    if let Err(e) = demux.read_header(&mut ctx, &mut io) {
        assert_eq!(Some(e), header_error, "{label}: header error");
        return None;
    }
    assert_eq!(header_error, None, "{label}: unexpected header success");
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    Some(Demuxed { ctx, packets, end })
}

/// One demuxer fixture: embedded input, captured ffprobe reference and the
/// values the demuxer itself owns.
struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    /// md5 of the concatenated packet payloads (`-c copy -f data -`); None
    /// when the file produces no packets.
    raw_md5: Option<&'static str>,
    /// codecpar.block_align set by read_header.
    block_align: i32,
    /// codecpar.format set by read_header (-1 untouched).
    sample_fmt: i32,
}

fn run_fixtures(
    fixtures: &[Fixture],
    make: fn() -> Box<dyn InputFormat>,
    format_name: &str,
    format_long_name: &str,
    packet_time_base: fn(AVRational) -> AVRational,
) {
    for f in fixtures {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = make();
        let Some(d) = demux_all(f.name, demux.as_mut(), &data, f.probe, f.header_error) else {
            assert_ne!(r.rc, 0, "{}: ffprobe should fail too", f.name);
            continue;
        };

        assert_eq!(d.ctx.format_name, format_name, "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, format_long_name,
            "{}: long name",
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
        assert_eq!(d.ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &d.ctx.streams[0];

        // Every stream field ffprobe prints is compared back to the demuxer.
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
            layout_mask_from_name(r.stream_field(0, "channel_layout").unwrap()),
            "{}: channel layout mask",
            f.name
        );
        assert_eq!(
            st.time_base,
            {
                let tb = r.stream_field(0, "time_base").unwrap();
                let (n, d) = tb.split_once('/').unwrap();
                AVRational::new(n.parse().unwrap(), d.parse().unwrap())
            },
            "{}: time base",
            f.name
        );
        assert_eq!(
            st.duration,
            r.stream_field_i64(0, "duration_ts").unwrap(),
            "{}: stream duration",
            f.name
        );
        assert_eq!(
            st.start_time, AV_NOPTS_VALUE,
            "{}: start time untouched (ffprobe start_pts=N/A)",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "start_pts"),
            Some("N/A"),
            "{}: ffprobe start pts",
            f.name
        );
        assert_eq!(
            st.codecpar.block_align, f.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(st.codecpar.format, f.sample_fmt, "{}: sample fmt", f.name);
        if let Some(bits) = r.stream_field_i64(0, "bits_per_sample") {
            assert_eq!(
                i64::from(expected_bits_per_sample(st.codecpar.codec_id)),
                bits,
                "{}: bits per sample",
                f.name
            );
        }
        match r.stream_field_i64(0, "extradata_size") {
            Some(n) => assert_eq!(
                st.codecpar.extradata.len() as i64,
                n,
                "{}: extradata size",
                f.name
            ),
            None => assert!(
                st.codecpar.extradata.is_empty(),
                "{}: unexpected extradata",
                f.name
            ),
        }

        // Packets: the demuxer owns size/pos/stream_index/corrupt; pts, dts
        // and duration are filled in later by compute_pkt_fields().
        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        let mut payload = Vec::new();
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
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
            assert_eq!(
                p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt flag (ffprobe {:?})",
                f.name,
                rp.flags
            );
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{}: pkt {idx} pts left to demux.c",
                f.name
            );
            assert_eq!(
                p.dts, AV_NOPTS_VALUE,
                "{}: pkt {idx} dts left to demux.c",
                f.name
            );
            assert_eq!(
                p.duration, 0,
                "{}: pkt {idx} duration left to demux.c",
                f.name
            );
            assert_eq!(
                p.time_base,
                packet_time_base(st.time_base),
                "{}: pkt {idx} time base",
                f.name
            );
            payload.extend_from_slice(p.data());
        }
        if let Some(want) = f.raw_md5 {
            assert_eq!(md5_hex(&payload), want, "{}: payload md5", f.name);
        } else {
            assert!(d.packets.is_empty(), "{}: unexpected packets", f.name);
        }
        assert_eq!(d.end, f.end, "{}: end of stream", f.name);
    }
}

fn stream_time_base(tb: AVRational) -> AVRational {
    tb
}

fn zero_time_base(_tb: AVRational) -> AVRational {
    AVRational::new(0, 1)
}

// ---------------------------------------------------------------------------
// WADY
// ---------------------------------------------------------------------------

const WADY_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "wady_mono_8k",
        input: "tests/wady/wady_mono_8k.wady.hex",
        reference: "tests/wady/wady_mono_8k.wady.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("d5c710efab23b22f911b2b7562553a2d"),
        block_align: 1,
        sample_fmt: rustmpeg_util::AV_SAMPLE_FMT_S16,
    },
    Fixture {
        name: "wady_stereo_44k",
        input: "tests/wady/wady_stereo_44k.wady.hex",
        reference: "tests/wady/wady_stereo_44k.wady.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("50db799886d820df52d4a8789bbd1559"),
        block_align: 2,
        sample_fmt: rustmpeg_util::AV_SAMPLE_FMT_S16,
    },
    Fixture {
        // probe rejects the zero extradata byte, read_header does not.
        name: "wady_extra0",
        input: "tests/wady/wady_extra0.wady.hex",
        reference: "tests/wady/wady_extra0.wady.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("f2f0d2df208e00ade9321721dce5c149"),
        block_align: 1,
        sample_fmt: rustmpeg_util::AV_SAMPLE_FMT_S16,
    },
    Fixture {
        // read_header never checks the magic; only the probe does.
        name: "wady_bad_magic",
        input: "tests/wady/wady_bad_magic.wady.hex",
        reference: "tests/wady/wady_bad_magic.wady.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("bb0e4bccdc869bae76a9da8b7924ea1a"),
        block_align: 1,
        sample_fmt: rustmpeg_util::AV_SAMPLE_FMT_S16,
    },
    Fixture {
        name: "wady_channels0",
        input: "tests/wady/wady_channels0.wady.hex",
        reference: "tests/wady/wady_channels0.wady.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "wady_rate0",
        input: "tests/wady/wady_rate0.wady.hex",
        reference: "tests/wady/wady_rate0.wady.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        // ff_get_extradata() hits EOF: ffio_read_size -> AVERROR_INVALIDDATA.
        name: "wady_short",
        input: "tests/wady/wady_short.wady.hex",
        reference: "tests/wady/wady_short.wady.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "wady_hdr_only",
        input: "tests/wady/wady_hdr_only.wady.hex",
        reference: "tests/wady/wady_hdr_only.wady.ffprobe.txt",
        probe: 66,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: None,
        block_align: 1,
        sample_fmt: rustmpeg_util::AV_SAMPLE_FMT_S16,
    },
];

#[test]
fn oracle_wady_demux() {
    run_fixtures(
        WADY_FIXTURES,
        || Box::new(WadyDemuxer::new()),
        "wady",
        "Marble WADY",
        stream_time_base,
    );
    // extradata is the single byte at offset 5.
    for f in WADY_FIXTURES {
        if f.header_error.is_some() {
            continue;
        }
        let data = load_hex(f.input);
        let mut demux = WadyDemuxer::new();
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            ctx.streams[0].codecpar.extradata,
            vec![data[5]],
            "{}: extradata",
            f.name
        );
    }
}

// ---------------------------------------------------------------------------
// DC STR
// ---------------------------------------------------------------------------

const DCSTR_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "dcstr_s16le_mono",
        input: "tests/dcstr/dcstr_s16le_mono.dcstr.hex",
        reference: "tests/dcstr/dcstr_s16le_mono.dcstr.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("7e24aad6a2fd831a8d493b12889d7d46"),
        block_align: 2,
        sample_fmt: 0,
    },
    Fixture {
        // channels = 1 field value * mult 2, layout mask left 0 (unknown).
        name: "dcstr_aica_mult2",
        input: "tests/dcstr/dcstr_aica_mult2.dcstr.hex",
        reference: "tests/dcstr/dcstr_aica_mult2.dcstr.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("e3759fd63535d26e5ac3d1b3539427cd"),
        block_align: 2,
        sample_fmt: 0,
    },
    Fixture {
        // last av_get_packet() is short: CORRUPT flag stays set.
        name: "dcstr_partial",
        input: "tests/dcstr/dcstr_partial.dcstr.hex",
        reference: "tests/dcstr/dcstr_partial.dcstr.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: Some("0455730437c504a817b284966dfba322"),
        block_align: 2,
        sample_fmt: 0,
    },
    Fixture {
        name: "dcstr_codec5",
        input: "tests/dcstr/dcstr_codec5.dcstr.hex",
        reference: "tests/dcstr/dcstr_codec5.dcstr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "dcstr_mult0",
        input: "tests/dcstr/dcstr_mult0.dcstr.hex",
        reference: "tests/dcstr/dcstr_mult0.dcstr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "dcstr_align0",
        input: "tests/dcstr/dcstr_align0.dcstr.hex",
        reference: "tests/dcstr/dcstr_align0.dcstr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "dcstr_rate0",
        input: "tests/dcstr/dcstr_rate0.dcstr.hex",
        reference: "tests/dcstr/dcstr_rate0.dcstr.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "dcstr_hdr_only",
        input: "tests/dcstr/dcstr_hdr_only.dcstr.hex",
        reference: "tests/dcstr/dcstr_hdr_only.dcstr.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        raw_md5: None,
        block_align: 2,
        sample_fmt: 0,
    },
    Fixture {
        // < 224 bytes: probe rejects; forced read_header hits sample rate 0.
        name: "dcstr_short",
        input: "tests/dcstr/dcstr_short.dcstr.hex",
        reference: "tests/dcstr/dcstr_short.dcstr.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
];

#[test]
fn oracle_dcstr_demux() {
    run_fixtures(
        DCSTR_FIXTURES,
        || Box::new(DcstrDemuxer::new()),
        "dcstr",
        "Sega DC STR",
        zero_time_base,
    );
}

// ---------------------------------------------------------------------------
// SDS
// ---------------------------------------------------------------------------

const SDS_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "sds_8bit",
        input: "tests/sds/sds_8bit.sds.hex",
        reference: "tests/sds/sds_8bit.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: Some("f5e28765f61d30fbd18b4dac6db99adb"),
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "sds_16bit",
        input: "tests/sds/sds_16bit.sds.hex",
        reference: "tests/sds/sds_16bit.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: Some("e5aacae6580725ee6f0d7043602009aa"),
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "sds_24bit",
        input: "tests/sds/sds_24bit.sds.hex",
        reference: "tests/sds/sds_24bit.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: Some("ac7b92aaeb21c3917b761b70acf90701"),
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        // sample period 0 -> default 16000 Hz.
        name: "sds_period0",
        input: "tests/sds/sds_period0.sds.hex",
        reference: "tests/sds/sds_period0.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: Some("e88c93a5978309b3c9df055e37b4928b"),
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "sds_bad_depth",
        input: "tests/sds/sds_bad_depth.sds.hex",
        reference: "tests/sds/sds_bad_depth.sds.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "sds_hdr_only",
        input: "tests/sds/sds_hdr_only.sds.hex",
        reference: "tests/sds/sds_hdr_only.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "sds_short_hdr",
        input: "tests/sds/sds_short_hdr.sds.hex",
        reference: "tests/sds/sds_short_hdr.sds.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "sds_bad_magic",
        input: "tests/sds/sds_bad_magic.sds.hex",
        reference: "tests/sds/sds_bad_magic.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        name: "sds_bad_eox",
        input: "tests/sds/sds_bad_eox.sds.hex",
        reference: "tests/sds/sds_bad_eox.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: None,
        block_align: 0,
        sample_fmt: 0,
    },
    Fixture {
        // second packet is truncated: avio_read returns a short count, the
        // checksum/EOX read then fails -> INVALIDDATA, packet dropped.
        name: "sds_trunc",
        input: "tests/sds/sds_trunc.sds.hex",
        reference: "tests/sds/sds_trunc.sds.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        raw_md5: Some("61fc160b79cb9a381e92d56ba56c5324"),
        block_align: 0,
        sample_fmt: 0,
    },
];

#[test]
fn oracle_sds_demux() {
    run_fixtures(
        SDS_FIXTURES,
        || Box::new(SdsDemuxer::new()),
        "sds",
        "MIDI Sample Dump Standard",
        zero_time_base,
    );
}
