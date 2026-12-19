//! Differential oracle tests against FFmpeg 9.1 for three small formats
//! ported from release/9.1:
//!
//! * PDV - PlayDate Video (`libavformat/pdvdec.c` + `pdvenc.c`), demux and
//!   mux.
//! * MSP - Microsoft Paint (`libavformat/mspdec.c`), demux only.
//! * IV8 - IndigoVision 8000 video (`libavformat/iv8.c`), demux only.
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets`, `-fflags noparse` so
//! demux.c parsers (IV8 asks for MPEG-4 parsing) do not rewrite packets, and
//! `-f <fmt>` only where the probe score is 0 by design).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//!
//! * PDV: read_header owns stream start_time (0), duration and nb_frames
//!   (the u16 frame count), avg_frame_rate (av_d2q of the float bits) and
//!   time_base (1/fps). pdvdec.c does not set codecpar format; ffprobe's
//!   `pix_fmt=monob` comes from the PDV decoder. `r_frame_rate` is guessed by
//!   find_stream_info. read_packet sets pts = frame index and duration = 1;
//!   dts is interpolated by compute_pkt_fields (no reordering).
//! * MSP: read_header owns codec id (rawvideo for "DanM", msp2 for "LinS"),
//!   width/height, codecpar format (monob), stream sample_aspect_ratio and
//!   the packet size. No timestamps are set: ffprobe shows N/A for
//!   pts/dts/duration and marks every packet KEY because mspdec.c sets it.
//!   `r_frame_rate=90000/1` is find_stream_info's guess.
//! * IV8: read_header owns the MPEG-4 video stream and time_base 1/90000.
//!   Every record header carries a u32 pts that C stores in an `int`
//!   (`iv8_neg_pts` exercises the sign wrap); dts is interpolated. Size < 13
//!   aborts with the literal `-1`, so all fixtures end with `-1` after the
//!   last packet (there is no explicit EOF path).
//!
//! PDV has a system muxer, so the demuxed packets are re-muxed with
//! `PdvMuxer` and required to be byte-identical to
//! `ffmpeg -c copy -max_frames N -f pdv` output (embedded as
//! `tests/pdv/*.remux.pdv.hex`). MSP/IV8 have no container muxer.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MPEG4, AV_CODEC_ID_MSP2, AV_CODEC_ID_PDV, AV_CODEC_ID_RAWVIDEO,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{Iv8Demuxer, MspDemuxer, PdvDemuxer, PdvMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag};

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

    /// Numeric stream field with N/A (or absent) mapped to 0.
    fn stream_num(&self, idx: usize, key: &str) -> i64 {
        self.stream_field_i64(idx, key).unwrap_or(0)
    }

    /// Timestamp stream field with N/A (or absent) mapped to AV_NOPTS_VALUE.
    fn stream_pts(&self, idx: usize, key: &str) -> i64 {
        self.stream_field_i64(idx, key).unwrap_or(AV_NOPTS_VALUE)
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

    fn probe_score(&self) -> Option<i32> {
        self.format_field("probe_score")
            .and_then(|v| parse_num(v))
            .map(|v| v as i32)
    }
}

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s
        .split_once('/')
        .unwrap_or_else(|| panic!("bad rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

/// Display form ffprobe uses for sample_aspect_ratio: "num:den" or N/A.
fn rat_display(q: AVRational) -> String {
    if q.num == 0 || q.den == 0 {
        "N/A".to_string()
    } else {
        format!("{}:{}", q.num, q.den)
    }
}

fn parse_rat_display(s: &str) -> String {
    if s == "N/A" || s == "0:1" || s == "0/0" {
        "N/A".to_string()
    } else {
        s.to_string()
    }
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "pdv" => AV_CODEC_ID_PDV,
        "rawvideo" => AV_CODEC_ID_RAWVIDEO,
        "msp2" => AV_CODEC_ID_MSP2,
        "mpeg4" => AV_CODEC_ID_MPEG4,
        other => panic!("unmapped codec name {other}"),
    }
}

fn parse_codec_tag(s: &str) -> u32 {
    let hex = s.strip_prefix("0x").unwrap_or(s);
    u32::from_str_radix(hex, 16).unwrap_or_else(|e| panic!("{s}: {e}"))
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

/// Stream-level fields every demuxer in this file is responsible for.
/// `start_owned` is false when find_stream_info derives start_pts from the
/// first packet (IV8, whose demuxer never sets st->start_time).
fn check_stream_fields(
    label: &str,
    r: &Reference,
    st: &rustmpeg_format_core::context::AVStream,
    start_owned: bool,
) {
    assert_eq!(r.streams.len(), 1, "{label}: ffprobe streams");
    assert_eq!(
        r.stream_field(0, "codec_type"),
        Some(match st.codecpar.codec_type {
            AVMEDIA_TYPE_VIDEO => "video",
            other => panic!("{label}: unmapped media type {other}"),
        }),
        "{label}: codec type"
    );
    assert_eq!(
        codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
        st.codecpar.codec_id,
        "{label}: codec id"
    );
    assert_eq!(r.time_base(0), Some(st.time_base), "{label}: time base");
    if start_owned {
        assert_eq!(
            r.stream_pts(0, "start_pts"),
            st.start_time,
            "{label}: stream start_time"
        );
    } else {
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{label}: start untouched");
    }
    assert_eq!(
        r.stream_pts(0, "duration_ts"),
        st.duration,
        "{label}: stream duration"
    );
    assert_eq!(
        r.stream_num(0, "nb_frames"),
        st.nb_frames,
        "{label}: nb_frames"
    );
    assert_eq!(
        r.stream_num(0, "width"),
        i64::from(st.codecpar.width),
        "{label}: width"
    );
    assert_eq!(
        r.stream_num(0, "height"),
        i64::from(st.codecpar.height),
        "{label}: height"
    );
    assert_eq!(
        parse_rat_display(r.stream_field(0, "sample_aspect_ratio").unwrap()),
        rat_display(st.sample_aspect_ratio),
        "{label}: sample aspect ratio"
    );
    // Every fixture leaves disposition at its zero default.
    assert_eq!(st.disposition, 0, "{label}: disposition");
    for (k, v) in &r.streams[0] {
        if let Some(name) = k.strip_prefix("DISPOSITION:") {
            assert_eq!(v, "0", "{label}: DISPOSITION:{name}");
        }
    }
    // The demuxers never set r_frame_rate; find_stream_info guesses it.
    assert_eq!(st.r_frame_rate, AVRational::new(0, 1), "{label}: r_frame_rate");
    assert_eq!(st.id, 0, "{label}: stream id");
}

/// Packet metadata compared for every format: stream, size, pos and flags.
fn check_packet_meta(label: &str, idx: usize, p: &AVPacket, rp: &RefPacket) {
    assert_eq!(p.stream_index, rp.stream_index, "{label}: pkt {idx} stream");
    assert_eq!(p.size(), rp.size, "{label}: pkt {idx} size");
    assert_eq!(Some(p.pos), rp.pos, "{label}: pkt {idx} pos");
    assert_eq!(
        p.flags & pkt_flag::KEY != 0,
        rp.key(),
        "{label}: pkt {idx} key (ffprobe flags {})",
        rp.flags
    );
    assert_eq!(
        p.flags & pkt_flag::CORRUPT != 0,
        rp.corrupt(),
        "{label}: pkt {idx} corrupt (ffprobe flags {})",
        rp.flags
    );
}

/// The payload of an IV8 packet is the concatenation of the record
/// payloads of one frame (type 258 records are skipped, a record whose
/// end-of-frame bit is set terminates the frame, and a short record ends
/// the packet). This walks the fixture like iv8_read_packet does so the
/// exact bytes can be compared.
fn iv8_frame_payload(data: &[u8]) -> Vec<u8> {
    let rb16 = |o: usize| {
        u16::from_be_bytes([
            data.get(o).copied().unwrap_or(0),
            data.get(o + 1).copied().unwrap_or(0),
        ])
    };
    let mut off = 0usize;
    let mut out = Vec::new();
    loop {
        let type_ = rb16(off);
        let mut size = rb16(off + 2) as i32;
        let flags = rb16(off + 4);
        size -= 12;
        if size < 1 {
            break;
        }
        if type_ == 258 {
            off += 16 + size as usize;
            continue;
        }
        let start = off + 16;
        let avail = data.len().saturating_sub(start).min(size as usize);
        out.extend_from_slice(&data[start..start + avail]);
        if avail < size as usize {
            break;
        }
        off = start + size as usize;
        if flags & 0x80 != 0 {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// PDV
// ---------------------------------------------------------------------------

struct PdvFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    end: i32,
    /// Byte-identical system-muxer reference + `-max_frames` used to make it.
    remux: Option<(&'static str, i32)>,
}

const PDV_FIXTURES: &[PdvFixture] = &[
    PdvFixture {
        name: "pdv_basic",
        input: "tests/pdv/pdv_basic.pdv.hex",
        reference: "tests/pdv/pdv_basic.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_EOF,
        remux: Some(("tests/pdv/pdv_basic.remux.pdv.hex", 4)),
    },
    PdvFixture {
        name: "pdv_no_key",
        input: "tests/pdv/pdv_no_key.pdv.hex",
        reference: "tests/pdv/pdv_no_key.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_EOF,
        remux: Some(("tests/pdv/pdv_no_key.remux.pdv.hex", 2)),
    },
    PdvFixture {
        name: "pdv_zero_flag",
        input: "tests/pdv/pdv_zero_flag.pdv.hex",
        reference: "tests/pdv/pdv_zero_flag.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_INVALIDDATA,
        remux: Some(("tests/pdv/pdv_zero_flag.remux.pdv.hex", 3)),
    },
    PdvFixture {
        name: "pdv_empty",
        input: "tests/pdv/pdv_empty.pdv.hex",
        reference: "tests/pdv/pdv_empty.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_EOF,
        remux: None,
    },
    PdvFixture {
        name: "pdv_fps_nan",
        input: "tests/pdv/pdv_fps_nan.pdv.hex",
        reference: "tests/pdv/pdv_fps_nan.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_EOF,
        remux: None,
    },
    PdvFixture {
        name: "pdv_fps_frac",
        input: "tests/pdv/pdv_fps_frac.pdv.hex",
        reference: "tests/pdv/pdv_fps_frac.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_EOF,
        remux: None,
    },
    PdvFixture {
        name: "pdv_trunc_header",
        input: "tests/pdv/pdv_trunc_header.pdv.hex",
        reference: "tests/pdv/pdv_trunc_header.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_INVALIDDATA,
        remux: None,
    },
    PdvFixture {
        name: "pdv_beyond",
        input: "tests/pdv/pdv_beyond.pdv.hex",
        reference: "tests/pdv/pdv_beyond.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_INVALIDDATA,
        remux: None,
    },
    PdvFixture {
        name: "pdv_size_zero",
        input: "tests/pdv/pdv_size_zero.pdv.hex",
        reference: "tests/pdv/pdv_size_zero.pdv.ffprobe.txt",
        probe: 100,
        end: AVERROR_INVALIDDATA,
        remux: None,
    },
];

#[test]
fn oracle_pdv_demux() {
    for f in PDV_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        let mut demux = PdvDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(r.probe_score(), Some(f.probe), "{}: ffprobe probe", f.name);
        let d = demux_all(f.name, &mut demux, &data);

        assert_eq!(d.ctx.format_name, "pdv", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "PlayDate Video",
            "{}: long name",
            f.name
        );
        assert_eq!(r.format_field("format_name"), Some("pdv"));
        assert_eq!(r.format_field("format_long_name"), Some("PlayDate Video"));
        // pdvdec.c never touches the AVFormatContext timing; ffprobe's
        // format start_time/duration/bit_rate are derived from the stream.
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);

        assert_eq!(d.ctx.streams.len(), 1, "{}: streams", f.name);
        let st = &d.ctx.streams[0];
        check_stream_fields(f.name, &r, st, true);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PDV);
        assert_eq!(
            parse_codec_tag(r.stream_field(0, "codec_tag").unwrap()),
            st.codecpar.codec_tag,
            "{}: codec tag",
            f.name
        );
        // pdvdec.c never sets codecpar->format; ffprobe's monob comes from
        // the PDV decoder probe.
        assert_eq!(st.codecpar.format, 0, "{}: format untouched", f.name);
        assert_eq!(
            r.stream_field(0, "pix_fmt"),
            Some("monob"),
            "{}: decoder pix_fmt",
            f.name
        );
        assert_eq!(
            parse_rational(r.stream_field(0, "avg_frame_rate").unwrap()),
            st.avg_frame_rate,
            "{}: avg frame rate",
            f.name
        );
        assert_eq!(st.codecpar.sample_rate, 0);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 0);

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            check_packet_meta(f.name, idx, p, rp);
            assert_eq!(
                p.data(),
                &data[p.pos as usize..p.pos as usize + p.size()],
                "{}: pkt {idx} payload",
                f.name
            );
            // pdvdec.c sets pts = frame number and duration = 1; dts is
            // interpolated by compute_pkt_fields (no reordering).
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(rp.dts, rp.pts, "{}: pkt {idx} ffprobe dts", f.name);
            assert_eq!(p.duration, 1, "{}: pkt {idx} duration", f.name);
            assert_eq!(rp.duration, Some(1), "{}: pkt {idx} ffprobe duration", f.name);
            assert_eq!(p.time_base, st.time_base, "{}: pkt {idx} tb", f.name);
        }
        assert_eq!(d.end, f.end, "{}: end of stream", f.name);
    }
}

#[test]
fn pdv_mux_byte_identical() {
    for f in PDV_FIXTURES {
        let Some((remux_path, max_frames)) = f.remux else {
            continue;
        };
        let data = load_hex(f.input);
        let expected = load_hex(remux_path);
        let d = demux_all(
            f.name,
            &mut PdvDemuxer::new(),
            &data,
        );

        let mut mux_ctx = AVFormatContext::new(f.name);
        mux_ctx.streams.push(d.ctx.streams[0].clone());
        let mut mux = PdvMuxer::new().with_max_frames(max_frames);
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mux_ctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: mux header {e}", f.name));
        for (i, p) in d.packets.iter().enumerate() {
            mux.write_packet(&mut mux_ctx, &mut out, p)
                .unwrap_or_else(|e| panic!("{}: mux pkt {i} {e}", f.name));
        }
        mux.write_trailer_seekable(&mut out)
            .unwrap_or_else(|e| panic!("{}: mux trailer {e}", f.name));
        assert_eq!(
            out.into_bytes(),
            expected,
            "{}: byte-identical mux output",
            f.name
        );
    }
}

#[test]
fn pdv_muxer_limits() {
    // Upstream's -max_frames option is mandatory: [-1, 65535] by default,
    // and write_header rejects anything outside [1, 65535].
    let mut ctx = AVFormatContext::new("x");
    let st = ctx.new_stream();
    st.codecpar.width = 16;
    st.codecpar.height = 16;
    st.avg_frame_rate = AVRational::new(25, 1);
    let mut out = MemoryIo::new_writable();
    assert_eq!(
        PdvMuxer::new().write_header(&mut ctx, &mut out),
        Err(-22)
    );
    assert_eq!(
        PdvMuxer::new()
            .with_max_frames(0)
            .write_header(&mut ctx, &mut out),
        Err(-22)
    );
    assert_eq!(
        PdvMuxer::new()
            .with_max_frames(65536)
            .write_header(&mut ctx, &mut out),
        Err(-22)
    );
    assert!(PdvMuxer::new()
        .with_max_frames(1)
        .write_header(&mut ctx, &mut out)
        .is_ok());
}

// ---------------------------------------------------------------------------
// MSP
// ---------------------------------------------------------------------------

struct MspFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// read_header result (Ok for a usable header).
    header: Result<(), i32>,
    /// Read loop result when the header succeeds.
    end: i32,
}

const MSP_FIXTURES: &[MspFixture] = &[
    MspFixture {
        name: "msp_danm_basic",
        input: "tests/msp/msp_danm_basic.msp.hex",
        reference: "tests/msp/msp_danm_basic.msp.ffprobe.txt",
        probe: 100,
        header: Ok(()),
        end: AVERROR_EOF,
    },
    MspFixture {
        name: "msp_danm_odd",
        input: "tests/msp/msp_danm_odd.msp.hex",
        reference: "tests/msp/msp_danm_odd.msp.ffprobe.txt",
        probe: 100,
        header: Ok(()),
        end: AVERROR_EOF,
    },
    MspFixture {
        name: "msp_lins_basic",
        input: "tests/msp/msp_lins_basic.msp.hex",
        reference: "tests/msp/msp_lins_basic.msp.ffprobe.txt",
        probe: 100,
        header: Ok(()),
        end: AVERROR_EOF,
    },
    MspFixture {
        name: "msp_lins_row_mismatch",
        input: "tests/msp/msp_lins_row_mismatch.msp.hex",
        reference: "tests/msp/msp_lins_row_mismatch.msp.ffprobe.txt",
        probe: 100,
        header: Ok(()),
        end: AVERROR_INVALIDDATA,
    },
    MspFixture {
        name: "msp_lins_append_eof",
        input: "tests/msp/msp_lins_append_eof.msp.hex",
        reference: "tests/msp/msp_lins_append_eof.msp.ffprobe.txt",
        probe: 100,
        header: Ok(()),
        end: AVERROR_EOF,
    },
    MspFixture {
        name: "msp_lins_append_partial",
        input: "tests/msp/msp_lins_append_partial.msp.hex",
        reference: "tests/msp/msp_lins_append_partial.msp.ffprobe.txt",
        probe: 100,
        header: Ok(()),
        end: AVERROR_EOF,
    },
    MspFixture {
        name: "msp_probe_bad_sum",
        input: "tests/msp/msp_probe_bad_sum.msp.hex",
        reference: "tests/msp/msp_probe_bad_sum.msp.ffprobe.txt",
        probe: 0,
        header: Ok(()),
        end: AVERROR_EOF,
    },
    MspFixture {
        name: "msp_short",
        input: "tests/msp/msp_short.msp.hex",
        reference: "tests/msp/msp_short.msp.ffprobe.txt",
        probe: 0,
        header: Ok(()),
        end: AVERROR_EOF,
    },
    MspFixture {
        name: "msp_empty",
        input: "tests/msp/msp_empty.msp.hex",
        reference: "tests/msp/msp_empty.msp.ffprobe.txt",
        probe: 0,
        header: Err(AVERROR_INVALIDDATA),
        end: AVERROR_INVALIDDATA,
    },
    MspFixture {
        name: "msp_danm_zero",
        input: "tests/msp/msp_danm_zero.msp.hex",
        reference: "tests/msp/msp_danm_zero.msp.ffprobe.txt",
        probe: 100,
        header: Err(-22),
        end: -22,
    },
    MspFixture {
        name: "msp_lins_height0",
        input: "tests/msp/msp_lins_height0.msp.hex",
        reference: "tests/msp/msp_lins_height0.msp.ffprobe.txt",
        probe: 100,
        header: Err(AVERROR_INVALIDDATA),
        end: AVERROR_INVALIDDATA,
    },
];

#[test]
fn oracle_msp_demux() {
    for f in MSP_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);

        let mut demux = MspDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        if f.header.is_ok() {
            assert_eq!(r.probe_score(), Some(f.probe), "{}: ffprobe probe", f.name);
        }

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match (demux.read_header(&mut ctx, &mut io), f.header) {
            (Ok(()), Ok(())) => {}
            (Err(got), Err(want)) => {
                assert_eq!(got, want, "{}: header error", f.name);
                assert_ne!(r.rc, 0, "{}: ffprobe rc", f.name);
                assert!(r.streams.is_empty(), "{}: no ffprobe streams", f.name);
                continue;
            }
            (got, want) => panic!("{}: header {got:?} != {want:?}", f.name),
        }

        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);
        assert_eq!(ctx.format_name, "msp", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Microsoft Paint (MSP))",
            "{}: long name",
            f.name
        );
        assert_eq!(r.format_field("format_name"), Some("msp"));
        assert_eq!(
            r.format_field("format_long_name"),
            Some("Microsoft Paint (MSP))")
        );
        // mspdec.c never touches AVFormatContext timing.
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(ctx.bit_rate, 0);
        assert_eq!(r.format_field("start_time"), Some("N/A"));
        assert_eq!(r.format_field("duration"), Some("N/A"));
        assert_eq!(r.format_field("bit_rate"), Some("N/A"));

        assert_eq!(ctx.streams.len(), 1, "{}: streams", f.name);
        let st = ctx.streams[0].clone();
        check_stream_fields(f.name, &r, &st, true);
        // mspdec.c leaves codec_tag 0; ffprobe shows the rawvideo tag
        // "B0W1" (0x31573042) assigned downstream for monob.
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        let want_codec = if data.starts_with(b"DanM") {
            AV_CODEC_ID_RAWVIDEO
        } else {
            AV_CODEC_ID_MSP2
        };
        assert_eq!(st.codecpar.codec_id, want_codec, "{}: codec", f.name);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(
            st.codecpar.format,
            rustmpeg_util::pixfmt::AV_PIX_FMT_MONOBLACK,
            "{}: monob",
            f.name
        );
        assert_eq!(r.stream_field(0, "pix_fmt"), Some("monob"));
        // MSP leaves avg_frame_rate at the local 0/1 default; ffprobe's
        // find_stream_info prints 0/0 for it.
        assert_eq!(st.avg_frame_rate, AVRational::new(0, 1));
        assert_eq!(r.stream_field(0, "avg_frame_rate"), Some("0/0"));

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            check_packet_meta(f.name, idx, p, rp);
            assert_eq!(
                p.data(),
                &data[p.pos as usize..p.pos as usize + p.size()],
                "{}: pkt {idx} payload",
                f.name
            );
            // mspdec.c sets no timestamps at all.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(rp.pts, None, "{}: pkt {idx} ffprobe pts", f.name);
            assert_eq!(rp.dts, None, "{}: pkt {idx} ffprobe dts", f.name);
            assert_eq!(rp.duration, None, "{}: pkt {idx} ffprobe duration", f.name);
            assert_eq!(p.time_base, st.time_base, "{}: pkt {idx} tb", f.name);
        }
        assert_eq!(end, f.end, "{}: end of stream", f.name);
    }
}

// ---------------------------------------------------------------------------
// IV8
// ---------------------------------------------------------------------------

struct Iv8Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// Read loop result. No EOF path exists in iv8_read_packet: a zero
    /// record header yields the literal -1, while a partial record header
    /// (iv8_probe_short) asks for a huge payload and gets AVERROR_EOF from
    /// av_get_packet.
    end: i32,
}

const IV8_FIXTURES: &[Iv8Fixture] = &[
    Iv8Fixture {
        name: "iv8_probe",
        input: "tests/iv8/iv8_probe.iv8.hex",
        reference: "tests/iv8/iv8_probe.iv8.ffprobe.txt",
        probe: 98,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_basic",
        input: "tests/iv8/iv8_basic.iv8.hex",
        reference: "tests/iv8/iv8_basic.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_multi",
        input: "tests/iv8/iv8_multi.iv8.hex",
        reference: "tests/iv8/iv8_multi.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_skip258",
        input: "tests/iv8/iv8_skip258.iv8.hex",
        reference: "tests/iv8/iv8_skip258.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_other_type",
        input: "tests/iv8/iv8_other_type.iv8.hex",
        reference: "tests/iv8/iv8_other_type.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_trunc",
        input: "tests/iv8/iv8_trunc.iv8.hex",
        reference: "tests/iv8/iv8_trunc.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_bad_size",
        input: "tests/iv8/iv8_bad_size.iv8.hex",
        reference: "tests/iv8/iv8_bad_size.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_no_end",
        input: "tests/iv8/iv8_no_end.iv8.hex",
        reference: "tests/iv8/iv8_no_end.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_empty",
        input: "tests/iv8/iv8_empty.iv8.hex",
        reference: "tests/iv8/iv8_empty.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_258_only",
        input: "tests/iv8/iv8_258_only.iv8.hex",
        reference: "tests/iv8/iv8_258_only.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
    Iv8Fixture {
        name: "iv8_probe_short",
        input: "tests/iv8/iv8_probe_short.iv8.hex",
        reference: "tests/iv8/iv8_probe_short.iv8.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
    },
    Iv8Fixture {
        name: "iv8_neg_pts",
        input: "tests/iv8/iv8_neg_pts.iv8.hex",
        reference: "tests/iv8/iv8_neg_pts.iv8.ffprobe.txt",
        probe: 0,
        end: -1,
    },
];

#[test]
fn oracle_iv8_demux() {
    for f in IV8_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        let mut demux = Iv8Demuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(r.probe_score(), Some(f.probe), "{}: ffprobe probe", f.name);
        let d = demux_all(f.name, &mut demux, &data);

        assert_eq!(d.ctx.format_name, "iv8", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "IndigoVision 8000 video",
            "{}: long name",
            f.name
        );
        assert_eq!(r.format_field("format_name"), Some("iv8"));
        assert_eq!(
            r.format_field("format_long_name"),
            Some("IndigoVision 8000 video")
        );
        // iv8.c never touches AVFormatContext timing.
        assert_eq!(d.ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.duration, AV_NOPTS_VALUE);
        assert_eq!(d.ctx.bit_rate, 0);

        assert_eq!(d.ctx.streams.len(), 1, "{}: streams", f.name);
        let st = &d.ctx.streams[0];
        check_stream_fields(f.name, &r, st, false);
        assert_eq!(
            parse_codec_tag(r.stream_field(0, "codec_tag").unwrap()),
            st.codecpar.codec_tag,
            "{}: codec tag",
            f.name
        );
        // find_stream_info fills start_pts from the first packet's pts.
        let first_pts = r.packets.first().and_then(|p| p.pts).unwrap_or(AV_NOPTS_VALUE);
        assert_eq!(
            r.stream_pts(0, "start_pts"),
            first_pts,
            "{}: derived start_pts",
            f.name
        );
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MPEG4);
        assert_eq!(st.time_base, AVRational::new(1, 90000));
        assert_eq!(st.codecpar.format, 0);
        // codecpar->format is AV_PIX_FMT_NONE, which ffprobe prints as
        // "unknown".
        assert_eq!(r.stream_field(0, "pix_fmt"), Some("unknown"));
        // iv8.c never sets avg_frame_rate; ffprobe prints 0/0 while the
        // local stream default is 0/1.
        assert_eq!(st.avg_frame_rate, AVRational::new(0, 1));
        assert_eq!(r.stream_field(0, "avg_frame_rate"), Some("0/0"));

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            check_packet_meta(f.name, idx, p, rp);
            assert_eq!(
                p.data(),
                iv8_frame_payload(&data).as_slice(),
                "{}: pkt {idx} payload",
                f.name
            );
            // iv8.c sets only pts; dts is interpolated and no duration is
            // ever set.
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(rp.dts, rp.pts, "{}: pkt {idx} ffprobe dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(rp.duration, None, "{}: pkt {idx} ffprobe duration", f.name);
            assert_eq!(p.time_base, st.time_base, "{}: pkt {idx} tb", f.name);
        }
        assert_eq!(d.end, f.end, "{}: end of stream", f.name);
    }
}
