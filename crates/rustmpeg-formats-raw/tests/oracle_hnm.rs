//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the HNM4
//! demuxer ported from release/9.1 (`libavformat/hnm.c`, `ff_hnm_demuxer`).
//!
//! Fixture bytes are embedded as hex under `tests/hnm/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`)
//! captured by `gen_fixtures.py`. HNM has no muxer in FFmpeg 9.1.
//!
//! The demuxer owns: the format name, the video stream fields (codec id,
//! dimensions, 1-byte extradata, start_time, time base) and the packet list
//! (stream index, size, position, CORRUPT flag, payload). `pts`/`dts`/
//! `duration` are interpolated downstream by `compute_pkt_fields()` and are
//! asserted to stay at the AVPacket defaults.

mod common;

use common::{load_hex, Reference};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HNM4_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::HnmDemuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, pkt_flag};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "hnm_basic", input: "tests/hnm/hnm_basic.hnm.hex", reference: "tests/hnm/hnm_basic.hnm.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF },
    Fixture { name: "hnm_bad_res", input: "tests/hnm/hnm_bad_res.hnm.hex", reference: "tests/hnm/hnm_bad_res.hnm.ffprobe.txt", probe: 100, header_error: Some(AVERROR_INVALIDDATA), end: 0 },
    Fixture { name: "hnm_short_sc", input: "tests/hnm/hnm_short_sc.hnm.hex", reference: "tests/hnm/hnm_short_sc.hnm.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_INVALIDDATA },
    Fixture { name: "hnm_unknown", input: "tests/hnm/hnm_unknown.hnm.hex", reference: "tests/hnm/hnm_unknown.hnm.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF },
    Fixture { name: "hnm_oversize_chunk", input: "tests/hnm/hnm_oversize_chunk.hnm.hex", reference: "tests/hnm/hnm_oversize_chunk.hnm.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF },
    Fixture { name: "hnm_eof_frames", input: "tests/hnm/hnm_eof_frames.hnm.hex", reference: "tests/hnm/hnm_eof_frames.hnm.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_INVALIDDATA },
    Fixture { name: "hnm_trunc_payload", input: "tests/hnm/hnm_trunc_payload.hnm.hex", reference: "tests/hnm/hnm_trunc_payload.hnm.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF },
    Fixture { name: "hnm_bad_chunk", input: "tests/hnm/hnm_bad_chunk.hnm.hex", reference: "tests/hnm/hnm_bad_chunk.hnm.ffprobe.txt", probe: 100, header_error: None, end: AVERROR_EOF },
];

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[test]
fn oracle_hnm_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = HnmDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "hnm", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Cryo HNM v4", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("hnm"), "{}: ref name", f.name);
        assert_eq!(
            r.format_field("format_long_name"),
            Some("Cryo HNM v4"),
            "{}: ref long name",
            f.name
        );
        let want_probe = f.probe.to_string();
        assert_eq!(r.format_field("probe_score"), Some(want_probe.as_str()), "{}: ref probe", f.name);

        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: codec type", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("video"), "{}: ref type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_HNM4_VIDEO, "{}: codec id", f.name);
        assert_eq!(r.stream_field(0, "codec_name"), Some("hnm4video"), "{}: ref codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.width, r.stream_field(0, "width").unwrap().parse().unwrap(), "{}: width", f.name);
        assert_eq!(st.codecpar.height, r.stream_field(0, "height").unwrap().parse().unwrap(), "{}: height", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 24), "{}: time base", f.name);
        assert_eq!(r.stream_field(0, "time_base"), Some("1/24"), "{}: ref time base", f.name);
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(r.stream_field(0, "start_pts"), Some("0"), "{}: ref start", f.name);
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: duration untouched", f.name);
        assert_eq!(r.stream_field(0, "duration_ts"), Some("N/A"), "{}: ref duration", f.name);
        assert_eq!(st.codecpar.extradata.len(), 1, "{}: extradata size", f.name);
        assert_eq!(r.stream_field(0, "extradata_size"), Some("1"), "{}: ref extradata size", f.name);
        assert_eq!(
            md5_hex(&st.codecpar.extradata),
            r.stream_field(0, "extradata_hash").unwrap().strip_prefix("MD5:").unwrap(),
            "{}: extradata hash",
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
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            let pos = if p.pos == -1 { None } else { Some(p.pos) };
            assert_eq!(pos, rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(p.flags & pkt_flag::CORRUPT != 0, rp.flags.contains('C'), "{}: pkt {idx} corrupt", f.name);
            assert_eq!(p.flags & pkt_flag::KEY != 0, rp.flags.contains('K'), "{}: pkt {idx} key", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}
