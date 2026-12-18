//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small formats ported from release/9.1:
//!
//! * CDG - CD Graphics (`libavformat/cdg.c`), demuxer only.
//! * aptX / aptX HD - raw audio (`libavformat/aptxdec.c` + the passthrough
//!   muxers from `libavformat/rawenc.c`).
//! * SDR2 (`libavformat/sdr2.c`), demuxer only.
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -hide_banner -show_format -show_streams -show_packets`, forced
//! with `-f <fmt>` only where the probe score would make ffprobe pick
//! something else, and with `-fflags noparse` for SDR2 because sdr2.c asks
//! demux.c to parse the H.264 stream).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * CDG sets pts/dts = pos / 24 and the key flag itself; packet `duration`
//!   (1) is interpolated by `compute_pkt_fields()`. Stream width/height
//!   (300x216) and `start_pts` come from the CD Graphics decoder and
//!   find_stream_info, not from cdg.c.
//! * aptX sets no packet timestamps at all: ffprobe's pts/dts/duration come
//!   from `compute_pkt_fields()` using the block size, and the KEY flag is
//!   added by demux.c for intra-only audio codecs. The CORRUPT flag is owned
//!   by the demuxer (cleared when the packet size is block-aligned).
//! * SDR2 sets no packet timestamps either; only size/pos/stream_index, the
//!   KEY bit from the record flags and CORRUPT from a short `av_get_packet`.
//!   The audio stream is intra-only, so ffprobe also marks its packets KEY.
//!   Video `time_base` is 1/fps when fps is valid; the local AVStream default
//!   is 0/1 while upstream starts at 1/90000, so invalid fps keeps 1/90000
//!   (find_stream_info may later replace it - those fixtures are marked).
//!
//! aptX/aptX HD have system muxers, so the demuxed packets are re-muxed and
//! required to be byte-identical to the ffmpeg 9.1 remux reference (which the
//! generator also checks equals the input, since the raw muxer is a
//! passthrough).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_APTX, AV_CODEC_ID_APTX_HD, AV_CODEC_ID_CDGRAPHICS, AV_CODEC_ID_H264,
    AV_CODEC_ID_PCM_S16LE, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{AptxDemuxer, AptxKind, AptxMuxer, CdgDemuxer, Sdr2Demuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag,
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
    fn key(&self) -> bool {
        self.flags.contains('K')
    }

    fn corrupt(&self) -> bool {
        self.flags.contains('C')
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
            "[stderr]" => mode = Mode::None,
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

    fn time_base(&self, idx: usize) -> Option<AVRational> {
        let tb = self.stream_field(idx, "time_base")?;
        let (n, d) = tb.split_once('/')?;
        Some(AVRational::new(n.parse().unwrap(), d.parse().unwrap()))
    }
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "cdgraphics" => AV_CODEC_ID_CDGRAPHICS,
        "aptx" => AV_CODEC_ID_APTX,
        "aptx_hd" => AV_CODEC_ID_APTX_HD,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "h264" => AV_CODEC_ID_H264,
        "unknown" => rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
        other => panic!("unmapped codec name {other}"),
    }
}

fn media_type_from_name(name: &str) -> i32 {
    match name {
        "video" => AVMEDIA_TYPE_VIDEO,
        "audio" => AVMEDIA_TYPE_AUDIO,
        other => panic!("unmapped codec type {other}"),
    }
}

// ---------------------------------------------------------------------------
// Demux harness
// ---------------------------------------------------------------------------

struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
    end: i32,
}

/// Run read_header + the read_packet loop. Every fixture here has a
/// successful header; the loop error is the end-of-stream result.
fn demux_all(label: &str, demux: &mut dyn InputFormat, data: &[u8]) -> Demuxed {
    let mut ctx = AVFormatContext::new(label);
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{label}: header error {e}"));
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    Demuxed { ctx, packets, end }
}

// ---------------------------------------------------------------------------
// CDG
// ---------------------------------------------------------------------------

struct CdgFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// `read_probe` score (ffprobe's probe_score adds max(score, 1) for a
    /// matching file extension, and only probes the first 2 KiB).
    probe: i32,
    end: i32,
}

const CDG_FIXTURES: &[CdgFixture] = &[
    CdgFixture {
        name: "cdg_basic",
        input: "tests/cdg/cdg_basic.cdg.hex",
        reference: "tests/cdg/cdg_basic.cdg.ffprobe.txt",
        probe: 4,
        end: AVERROR_EOF,
    },
    CdgFixture {
        name: "cdg_zero_cmd",
        input: "tests/cdg/cdg_zero_cmd.cdg.hex",
        reference: "tests/cdg/cdg_zero_cmd.cdg.ffprobe.txt",
        probe: 2,
        end: AVERROR_EOF,
    },
    CdgFixture {
        name: "cdg_partial",
        input: "tests/cdg/cdg_partial.cdg.hex",
        reference: "tests/cdg/cdg_partial.cdg.ffprobe.txt",
        probe: 1,
        end: AVERROR_EOF,
    },
    CdgFixture {
        // 3-byte file: probe has no complete packet, the packet read is
        // short (CORRUPT) but pos == 0 forces the key flag, clearing it.
        name: "cdg_short_first",
        input: "tests/cdg/cdg_short_first.cdg.hex",
        reference: "tests/cdg/cdg_short_first.cdg.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
    },
    CdgFixture {
        name: "cdg_bad_cmd",
        input: "tests/cdg/cdg_bad_cmd.cdg.hex",
        reference: "tests/cdg/cdg_bad_cmd.cdg.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
    },
    CdgFixture {
        name: "cdg_empty",
        input: "tests/cdg/cdg_empty.cdg.hex",
        reference: "tests/cdg/cdg_empty.cdg.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_cdg_demux() {
    for f in CDG_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        let mut demux = CdgDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        let d = demux_all(f.name, &mut demux, &data);

        assert_eq!(d.ctx.format_name, "cdg", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "CD Graphics",
            "{}: long name",
            f.name
        );
        assert_eq!(r.format_field("format_name"), Some("cdg"));
        assert_eq!(r.format_field("format_long_name"), Some("CD Graphics"));
        // Neither the container timing nor the bitrate is set by cdg.c.
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);

        assert_eq!(d.ctx.streams.len(), 1, "{}: streams", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ffprobe streams", f.name);
        let st = &d.ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(
            r.stream_field(0, "codec_type").map(media_type_from_name),
            Some(AVMEDIA_TYPE_VIDEO)
        );
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_CDGRAPHICS);
        assert_eq!(
            codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
            AV_CODEC_ID_CDGRAPHICS
        );
        assert_eq!(st.codecpar.codec_tag, 0);
        // cdg.c sets neither dimensions nor a pixel format; ffprobe's
        // 300x216 / pal8 come from the CD Graphics decoder probe.
        assert_eq!(st.codecpar.width, 0, "{}: width untouched", f.name);
        assert_eq!(st.codecpar.height, 0, "{}: height untouched", f.name);
        assert_eq!(
            st.time_base,
            r.time_base(0).unwrap(),
            "{}: time base",
            f.name
        );
        assert_eq!(st.time_base, AVRational::new(1, 300));
        // duration = file_size * tb.den / (24 * 300) is set in read_header.
        assert_eq!(
            st.duration,
            r.stream_field_i64(0, "duration_ts").unwrap(),
            "{}: stream duration",
            f.name
        );
        assert_eq!(st.duration, data.len() as i64 / 24, "{}: duration", f.name);
        // start_time is left at NOPTS by cdg.c (ffprobe shows the first
        // packet's timestamp instead).
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        let mut payload = Vec::new();
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            assert_eq!(Some(p.dts), rp.dts, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.pts, p.pos / 24, "{}: pkt {idx} pts formula", f.name);
            // cdg.c leaves duration at 0; ffprobe's 1 is interpolated.
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration untouched", f.name);
            assert_eq!(
                rp.duration,
                Some(1),
                "{}: pkt {idx} ffprobe duration",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.key(),
                "{}: pkt {idx} key (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(p.time_base, st.time_base, "{}: pkt {idx} tb", f.name);
            // pos + size pin the payload bytes exactly.
            assert_eq!(
                p.data(),
                &data[p.pos as usize..p.pos as usize + p.size()],
                "{}: pkt {idx} payload",
                f.name
            );
            payload.extend_from_slice(p.data());
        }
        assert_eq!(payload, data, "{}: all payload bytes", f.name);
        assert_eq!(d.end, f.end, "{}: end of stream", f.name);
    }
}

#[test]
fn cdg_probe_heuristics() {
    // One point per command packet, capped at AVPROBE_SCORE_MAX.
    assert_eq!(
        rustmpeg_formats_raw::cdg::probe_bytes(&[0x09u8; 24 * 150]),
        100
    );
    assert_eq!(rustmpeg_formats_raw::cdg::probe_bytes(&[0x09u8; 24 * 4]), 4);
    // All-zero packets are allowed but score nothing.
    assert_eq!(rustmpeg_formats_raw::cdg::probe_bytes(&[0u8; 24 * 10]), 0);
    // A packet starting with anything but 0x09/0 rejects the whole file.
    let mut bad = [0x09u8; 24 * 10];
    bad[24 * 3] = 0x08;
    assert_eq!(rustmpeg_formats_raw::cdg::probe_bytes(&bad), 0);
    assert_eq!(rustmpeg_formats_raw::cdg::probe_bytes(&[]), 0);
    // Masked with 0x3F: 0x49 == 0x09.
    let mut masked = [0u8; 24];
    masked[0] = 0x49;
    assert_eq!(rustmpeg_formats_raw::cdg::probe_bytes(&masked), 1);
}

// ---------------------------------------------------------------------------
// aptX / aptX HD
// ---------------------------------------------------------------------------

struct AptxFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Byte-identical system-muxer reference (`ffmpeg -c copy`).
    remux: &'static str,
    hd: bool,
}

const APTX_FIXTURES: &[AptxFixture] = &[
    AptxFixture {
        name: "aptx_basic",
        input: "tests/aptx/aptx_basic.aptx.hex",
        reference: "tests/aptx/aptx_basic.aptx.ffprobe.txt",
        remux: "tests/aptx/aptx_basic.remux.aptx.hex",
        hd: false,
    },
    AptxFixture {
        name: "aptx_exact",
        input: "tests/aptx/aptx_exact.aptx.hex",
        reference: "tests/aptx/aptx_exact.aptx.ffprobe.txt",
        remux: "tests/aptx/aptx_exact.remux.aptx.hex",
        hd: false,
    },
    AptxFixture {
        // 1003 % 4 != 0: the short tail keeps AV_PKT_FLAG_CORRUPT.
        name: "aptx_odd",
        input: "tests/aptx/aptx_odd.aptx.hex",
        reference: "tests/aptx/aptx_odd.aptx.ffprobe.txt",
        remux: "tests/aptx/aptx_odd.remux.aptx.hex",
        hd: false,
    },
    AptxFixture {
        name: "aptx_empty",
        input: "tests/aptx/aptx_empty.aptx.hex",
        reference: "tests/aptx/aptx_empty.aptx.ffprobe.txt",
        remux: "tests/aptx/aptx_empty.remux.aptx.hex",
        hd: false,
    },
    AptxFixture {
        // 2000 = 1536 + 464; 464 % 6 != 0 keeps the corrupt flag.
        name: "aptx_hd_basic",
        input: "tests/aptx/aptx_hd_basic.aptxhd.hex",
        reference: "tests/aptx/aptx_hd_basic.aptxhd.ffprobe.txt",
        remux: "tests/aptx/aptx_hd_basic.remux.aptxhd.hex",
        hd: true,
    },
    AptxFixture {
        name: "aptx_hd_exact",
        input: "tests/aptx/aptx_hd_exact.aptxhd.hex",
        reference: "tests/aptx/aptx_hd_exact.aptxhd.ffprobe.txt",
        remux: "tests/aptx/aptx_hd_exact.remux.aptxhd.hex",
        hd: true,
    },
    AptxFixture {
        // 1542 = 1536 + 6: both packets are block-aligned, no corrupt flag.
        name: "aptx_hd_aligned",
        input: "tests/aptx/aptx_hd_aligned.aptxhd.hex",
        reference: "tests/aptx/aptx_hd_aligned.aptxhd.ffprobe.txt",
        remux: "tests/aptx/aptx_hd_aligned.remux.aptxhd.hex",
        hd: true,
    },
    AptxFixture {
        name: "aptx_hd_empty",
        input: "tests/aptx/aptx_hd_empty.aptxhd.hex",
        reference: "tests/aptx/aptx_hd_empty.aptxhd.ffprobe.txt",
        remux: "tests/aptx/aptx_hd_empty.remux.aptxhd.hex",
        hd: true,
    },
];

#[test]
fn oracle_aptx_demux_and_mux() {
    for f in APTX_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        let mut demux = if f.hd {
            AptxDemuxer::hd()
        } else {
            AptxDemuxer::new()
        };
        assert_eq!(demux.probe(&data), 0, "{}: probe", f.name);
        let d = demux_all(f.name, &mut demux, &data);

        let want_name = if f.hd { "aptx_hd" } else { "aptx" };
        let want_long = if f.hd { "raw aptX HD" } else { "raw aptX" };
        assert_eq!(d.ctx.format_name, want_name, "{}: format name", f.name);
        assert_eq!(d.ctx.format_long_name, want_long, "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some(want_name));
        assert_eq!(r.format_field("format_long_name"), Some(want_long));
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);

        assert_eq!(d.ctx.streams.len(), 1, "{}: streams", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ffprobe streams", f.name);
        let st = &d.ctx.streams[0];
        let want_codec = if f.hd {
            AV_CODEC_ID_APTX_HD
        } else {
            AV_CODEC_ID_APTX
        };
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(
            r.stream_field(0, "codec_type").map(media_type_from_name),
            Some(AVMEDIA_TYPE_AUDIO)
        );
        assert_eq!(st.codecpar.codec_id, want_codec);
        assert_eq!(
            codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
            want_codec
        );
        assert_eq!(st.codecpar.codec_tag, 0);
        assert_eq!(st.codecpar.sample_rate, 48000);
        assert_eq!(r.stream_field_i64(0, "sample_rate"), Some(48000));
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(r.stream_field_i64(0, "channels"), Some(2));
        // Only nb_channels is set; the mask stays empty ("unknown").
        assert_eq!(st.codecpar.ch_layout.mask, 0);
        assert_eq!(r.stream_field(0, "channel_layout"), Some("unknown"));
        assert_eq!(st.codecpar.format, rustmpeg_util::AV_SAMPLE_FMT_S32P);
        assert_eq!(r.stream_field(0, "sample_fmt"), Some("s32p"));
        assert_eq!(st.codecpar.bits_per_coded_sample, if f.hd { 6 } else { 4 });
        // av_get_bits_per_sample() has no aptX entry.
        assert_eq!(r.stream_field_i64(0, "bits_per_sample"), Some(0));
        assert_eq!(st.codecpar.block_align, if f.hd { 6 } else { 4 });
        assert_eq!(st.start_time, 0);
        assert_eq!(r.stream_field_i64(0, "start_pts"), Some(0));
        // aptxdec.c never calls avpriv_set_pts_info; 1/90000 is
        // avformat_new_stream's default.
        assert_eq!(st.time_base, AVRational::new(1, 90000));
        assert_eq!(r.time_base(0), Some(AVRational::new(1, 90000)));
        assert_eq!(st.duration, AV_NOPTS_VALUE);

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        let mut payload = Vec::new();
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            // The demuxer never sets KEY; demux.c adds it for intra-only
            // audio codecs.
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key", f.name);
            assert!(rp.key(), "{}: pkt {idx} ffprobe key", f.name);
            // pts/dts/duration are interpolated by compute_pkt_fields().
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.time_base, st.time_base, "{}: pkt {idx} tb", f.name);
            assert_eq!(
                p.data(),
                &data[p.pos as usize..p.pos as usize + p.size()],
                "{}: pkt {idx} payload",
                f.name
            );
            payload.extend_from_slice(p.data());
        }
        assert_eq!(payload, data, "{}: all payload bytes", f.name);
        assert_eq!(d.end, AVERROR_EOF, "{}: end of stream", f.name);

        // Byte-identical mux replay against the system ffmpeg muxer output.
        let expected = load_hex(f.remux);
        assert_eq!(expected, data, "{}: system remux is a passthrough", f.name);
        let mut mux_ctx = AVFormatContext::new(f.name);
        mux_ctx.streams.push(d.ctx.streams[0].clone());
        let mut mux = if f.hd {
            AptxMuxer::hd()
        } else {
            AptxMuxer::new()
        };
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mux_ctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: mux header {e}", f.name));
        for (i, p) in d.packets.iter().enumerate() {
            mux.write_packet(&mut mux_ctx, &mut out, p)
                .unwrap_or_else(|e| panic!("{}: mux pkt {i} {e}", f.name));
        }
        mux.write_trailer(&mut mux_ctx, &mut out).unwrap();
        assert_eq!(
            out.into_bytes(),
            expected,
            "{}: byte-identical mux output",
            f.name
        );
    }
}

#[test]
fn aptx_options_kinds_and_muxer_names() {
    assert_eq!(AptxDemuxer::new().kind(), AptxKind::Aptx);
    assert_eq!(AptxDemuxer::hd().kind(), AptxKind::AptxHd);
    assert_eq!(AptxMuxer::new().kind(), AptxKind::Aptx);
    assert_eq!(AptxMuxer::hd().kind(), AptxKind::AptxHd);
    // The sample_rate AVOption is clamped to 0..INT_MAX.
    assert_eq!(AptxDemuxer::new().with_sample_rate(8000).sample_rate, 8000);
    assert_eq!(AptxDemuxer::new().with_sample_rate(-1).sample_rate, 0);

    let mut demux = AptxDemuxer::new().with_sample_rate(8000);
    let mut ctx = AVFormatContext::new("opt.aptx");
    let mut io = MemoryIo::from_slice(&[0u8; 8]);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);

    let mut header = MemoryIo::new_writable();
    AptxMuxer::hd()
        .write_header(&mut AVFormatContext::new("x"), &mut header)
        .unwrap();
    assert!(header.as_bytes().is_empty());
    assert_eq!(
        OutputFormat::long_name(&AptxMuxer::hd()),
        "raw aptX HD (Audio Processing Technology for Bluetooth)"
    );
    assert_eq!(
        OutputFormat::long_name(&AptxMuxer::new()),
        "raw aptX (Audio Processing Technology for Bluetooth)"
    );
    assert_eq!(InputFormat::long_name(&AptxDemuxer::hd()), "raw aptX HD");
}

// ---------------------------------------------------------------------------
// SDR2
// ---------------------------------------------------------------------------

struct Sdr2Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    width: i32,
    height: i32,
    /// Time base the demuxer leaves on the video stream (1/90000 for an
    /// invalid fps, the avformat_new_stream default).
    video_tb: AVRational,
    /// Whether find_stream_info keeps that time base in the ffprobe output.
    check_video_tb: bool,
}

const SDR2_FIXTURES: &[Sdr2Fixture] = &[
    Sdr2Fixture {
        name: "sdr2_basic",
        input: "tests/sdr2/sdr2_basic.sdr2.hex",
        reference: "tests/sdr2/sdr2_basic.sdr2.ffprobe.txt",
        probe: 50,
        width: 320,
        height: 240,
        video_tb: AVRational { num: 1, den: 25 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        name: "sdr2_audio_only",
        input: "tests/sdr2/sdr2_audio_only.sdr2.hex",
        reference: "tests/sdr2/sdr2_audio_only.sdr2.ffprobe.txt",
        probe: 50,
        width: 640,
        height: 480,
        video_tb: AVRational { num: 1, den: 30 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        name: "sdr2_no_key",
        input: "tests/sdr2/sdr2_no_key.sdr2.hex",
        reference: "tests/sdr2/sdr2_no_key.sdr2.ffprobe.txt",
        probe: 50,
        width: 320,
        height: 240,
        video_tb: AVRational { num: 1, den: 25 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        // next == 52: read_packet fails before reading any payload.
        name: "sdr2_bad_next",
        input: "tests/sdr2/sdr2_bad_next.sdr2.hex",
        reference: "tests/sdr2/sdr2_bad_next.sdr2.ffprobe.txt",
        probe: 50,
        width: 320,
        height: 240,
        video_tb: AVRational { num: 1, den: 25 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        // First packet: next = 100 but only 10 payload bytes are present;
        // avio_read returns 10 and the packet is shrunk to 24 + 10.
        name: "sdr2_trunc_first",
        input: "tests/sdr2/sdr2_trunc_first.sdr2.hex",
        reference: "tests/sdr2/sdr2_trunc_first.sdr2.ffprobe.txt",
        probe: 50,
        width: 320,
        height: 240,
        video_tb: AVRational { num: 1, den: 25 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        // Non-first packet: av_get_packet() returns the short read with
        // AV_PKT_FLAG_CORRUPT.
        name: "sdr2_trunc_nonfirst",
        input: "tests/sdr2/sdr2_trunc_nonfirst.sdr2.hex",
        reference: "tests/sdr2/sdr2_trunc_nonfirst.sdr2.ffprobe.txt",
        probe: 50,
        width: 320,
        height: 240,
        video_tb: AVRational { num: 1, den: 25 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        // 10-byte file: fps/width/height read as 0; fps 0 keeps 1/90000.
        name: "sdr2_hdr_short",
        input: "tests/sdr2/sdr2_hdr_short.sdr2.hex",
        reference: "tests/sdr2/sdr2_hdr_short.sdr2.ffprobe.txt",
        probe: 50,
        width: 0,
        height: 0,
        video_tb: AVRational { num: 1, den: 90000 },
        // find_stream_info replaces it with a guessed 1/21058131.
        check_video_tb: false,
    },
    Sdr2Fixture {
        name: "sdr2_empty",
        input: "tests/sdr2/sdr2_empty.sdr2.hex",
        reference: "tests/sdr2/sdr2_empty.sdr2.ffprobe.txt",
        probe: 0,
        width: 0,
        height: 0,
        video_tb: AVRational { num: 1, den: 90000 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        // fps 0: avpriv_set_pts_info rejects 1/0, time base stays 1/90000.
        name: "sdr2_fps0",
        input: "tests/sdr2/sdr2_fps0.sdr2.hex",
        reference: "tests/sdr2/sdr2_fps0.sdr2.ffprobe.txt",
        probe: 50,
        width: 320,
        height: 240,
        video_tb: AVRational { num: 1, den: 90000 },
        check_video_tb: true,
    },
    Sdr2Fixture {
        // fps 0x80000000 (unsigned): av_reduce() cannot represent 1/2^31
        // within INT_MAX and approximates to 1/INT_MAX.
        name: "sdr2_huge_fps",
        input: "tests/sdr2/sdr2_huge_fps.sdr2.hex",
        reference: "tests/sdr2/sdr2_huge_fps.sdr2.ffprobe.txt",
        probe: 50,
        width: 320,
        height: 240,
        video_tb: AVRational {
            num: 1,
            den: i32::MAX,
        },
        check_video_tb: true,
    },
];

#[test]
fn oracle_sdr2_demux() {
    for f in SDR2_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        let mut demux = Sdr2Demuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        let d = demux_all(f.name, &mut demux, &data);

        assert_eq!(d.ctx.format_name, "sdr2", "{}: format name", f.name);
        assert_eq!(d.ctx.format_long_name, "SDR2", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("sdr2"));
        assert_eq!(r.format_field("format_long_name"), Some("SDR2"));
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);

        assert_eq!(d.ctx.streams.len(), 2, "{}: streams", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ffprobe streams", f.name);

        // Stream 0: PCM s16le mono 8 kHz, created first.
        let ast = &d.ctx.streams[0];
        assert_eq!(ast.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(
            r.stream_field(0, "codec_type").map(media_type_from_name),
            Some(AVMEDIA_TYPE_AUDIO)
        );
        assert_eq!(ast.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(
            codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
            AV_CODEC_ID_PCM_S16LE
        );
        assert_eq!(ast.codecpar.sample_rate, 8000);
        assert_eq!(r.stream_field_i64(0, "sample_rate"), Some(8000));
        assert_eq!(ast.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(r.stream_field_i64(0, "channels"), Some(1));
        assert_eq!(ast.codecpar.ch_layout.mask, 0);
        assert_eq!(r.stream_field(0, "channel_layout"), Some("unknown"));
        assert_eq!(ast.time_base, AVRational::new(1, 8000));
        assert_eq!(r.time_base(0), Some(AVRational::new(1, 8000)));

        // Stream 1: H.264 with header dimensions and fps time base.
        let st = &d.ctx.streams[1];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(
            r.stream_field(1, "codec_type").map(media_type_from_name),
            Some(AVMEDIA_TYPE_VIDEO)
        );
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_H264);
        assert_eq!(
            codec_id_from_name(r.stream_field(1, "codec_name").unwrap()),
            AV_CODEC_ID_H264
        );
        assert_eq!(st.codecpar.width, f.width, "{}: width", f.name);
        assert_eq!(st.codecpar.height, f.height, "{}: height", f.name);
        assert_eq!(r.stream_field_i64(1, "width"), Some(i64::from(f.width)));
        assert_eq!(r.stream_field_i64(1, "height"), Some(i64::from(f.height)));
        assert_eq!(st.time_base, f.video_tb, "{}: video tb", f.name);
        if f.check_video_tb {
            assert_eq!(
                r.time_base(1),
                Some(f.video_tb),
                "{}: ffprobe video tb",
                f.name
            );
        }

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{}: pkt {idx} corrupt (ffprobe {})",
                f.name,
                rp.flags
            );
            // Audio (PCM) is intra-only, so demux.c adds KEY even when the
            // record flags did not; video keys are demuxer-owned.
            let our_key = p.flags & pkt_flag::KEY != 0;
            let expected_key = our_key || p.stream_index == 0;
            assert_eq!(
                rp.key(),
                expected_key,
                "{}: pkt {idx} key (ffprobe {}, ours {})",
                f.name,
                rp.flags,
                our_key
            );
            // No timestamps or durations are set by sdr2.c.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(
                p.time_base, d.ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt {idx} tb",
                f.name
            );
            // Payload bytes: first packet = SPS/PPS + raw payload; later
            // packets = raw payload starting after the 52-byte record.
            let start = p.pos as usize + 52;
            if p.pos as usize == rustmpeg_formats_raw::sdr2::FIRST {
                assert!(p.size() >= 24, "{}: pkt {idx} first size", f.name);
                assert_eq!(
                    &p.data()[..24],
                    &rustmpeg_formats_raw::sdr2::H264_HEADER,
                    "{}: pkt {idx} SPS/PPS",
                    f.name
                );
                assert_eq!(
                    &p.data()[24..],
                    &data[start..start + p.size() - 24],
                    "{}: pkt {idx} payload",
                    f.name
                );
            } else {
                assert_eq!(
                    p.data(),
                    &data[start..start + p.size()],
                    "{}: pkt {idx} payload",
                    f.name
                );
            }
        }
        // No EOF check in sdr2_read_packet: the zero record header at the
        // end of file yields AVERROR_INVALIDDATA.
        assert_eq!(d.end, AVERROR_INVALIDDATA, "{}: end of stream", f.name);
    }
}
