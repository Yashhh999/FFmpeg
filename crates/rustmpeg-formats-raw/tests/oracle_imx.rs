//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! Simbiosis IMX demuxer ported from release/9.1 (`libavformat/imx.c`,
//! `ff_simbiosis_imx_demuxer`).
//!
//! Fixture bytes are embedded as hex under `tests/imx/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`)
//! captured by `gen_fixtures.py` (with `-f simbiosis_imx` for the two files
//! whose probe is intentionally invalid). IMX has no muxer in FFmpeg 9.1.
//!
//! The demuxer owns: format name, codec ids/types, the video pixel format
//! (PAL8), `start_time`, `duration`/`nb_frames` (frame count from the
//! header), both time bases, and every packet field (stream index, size,
//! position, duration, KEY flag, CORRUPT flag, payload, palette side data).
//! `pts`/`dts` are interpolated by `compute_pkt_fields()`; `width`/`height`
//! and `pix_fmt` are filled by `avformat_find_stream_info` probing the
//! decoder, so they are not compared here.

mod common;

use common::{load_hex, Reference};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_SIMBIOSIS_IMX,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::ImxDemuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, pkt_flag};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// Reference was captured with `-f simbiosis_imx`.
    forced: bool,
    end: i32,
    /// The demuxer's time base survives find_stream_info (rate != 0).
    time_base_owned: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "imx_basic", input: "tests/imx/imx_basic.imx.hex", reference: "tests/imx/imx_basic.imx.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF, time_base_owned: true },
    Fixture { name: "imx_audio_first", input: "tests/imx/imx_audio_first.imx.hex", reference: "tests/imx/imx_audio_first.imx.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF, time_base_owned: true },
    Fixture { name: "imx_palette_after", input: "tests/imx/imx_palette_after.imx.hex", reference: "tests/imx/imx_palette_after.imx.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF, time_base_owned: true },
    Fixture { name: "imx_pal_remainder", input: "tests/imx/imx_pal_remainder.imx.hex", reference: "tests/imx/imx_pal_remainder.imx.ffprobe.txt", probe: 60, forced: false, end: AVERROR_INVALIDDATA, time_base_owned: true },
    Fixture { name: "imx_bad_palette", input: "tests/imx/imx_bad_palette.imx.hex", reference: "tests/imx/imx_bad_palette.imx.ffprobe.txt", probe: 60, forced: false, end: AVERROR_INVALIDDATA, time_base_owned: true },
    Fixture { name: "imx_bad_type", input: "tests/imx/imx_bad_type.imx.hex", reference: "tests/imx/imx_bad_type.imx.ffprobe.txt", probe: 60, forced: false, end: AVERROR_INVALIDDATA, time_base_owned: true },
    Fixture { name: "imx_bad_header", input: "tests/imx/imx_bad_header.imx.hex", reference: "tests/imx/imx_bad_header.imx.ffprobe.txt", probe: 0, forced: true, end: AVERROR_INVALIDDATA, time_base_owned: true },
    Fixture { name: "imx_trunc_chunk", input: "tests/imx/imx_trunc_chunk.imx.hex", reference: "tests/imx/imx_trunc_chunk.imx.ffprobe.txt", probe: 60, forced: false, end: AVERROR_EOF, time_base_owned: true },
    Fixture { name: "imx_no_header_rate", input: "tests/imx/imx_no_header_rate.imx.hex", reference: "tests/imx/imx_no_header_rate.imx.ffprobe.txt", probe: 0, forced: true, end: AVERROR_INVALIDDATA, time_base_owned: false },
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

/// ffprobe prints N/A for a zero nb_frames / NOPTS duration_ts.
fn ref_optional_i64(v: Option<i64>) -> i64 {
    v.unwrap_or(AV_NOPTS_VALUE)
}

#[test]
fn oracle_imx_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = ImxDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

        assert_eq!(ctx.format_name, "simbiosis_imx", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Simbiosis Interactive IMX", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("simbiosis_imx"), "{}: ref name", f.name);
        if !f.forced {
            let want = f.probe.to_string();
            assert_eq!(r.format_field("probe_score"), Some(want.as_str()), "{}: ref probe", f.name);
        }
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        assert_eq!(ctx.streams.len(), 2, "{}: two streams", f.name);

        // ---- video stream (fields set by imx.c) ----
        let vst = &ctx.streams[0];
        assert_eq!(vst.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: video type", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("video"), "{}: ref video type", f.name);
        assert_eq!(vst.codecpar.codec_id, AV_CODEC_ID_SIMBIOSIS_IMX, "{}: video codec", f.name);
        assert_eq!(r.stream_field(0, "codec_name"), Some("simbiosis_imx"), "{}: ref video codec", f.name);
        assert_eq!(vst.codecpar.codec_tag, 0, "{}: video tag", f.name);
        assert_eq!(vst.codecpar.format, 11, "{}: pix fmt PAL8", f.name);
        assert_eq!(r.stream_field(0, "pix_fmt"), Some("pal8"), "{}: ref pix fmt", f.name);
        assert_eq!(vst.start_time, 0, "{}: video start", f.name);
        assert_eq!(r.stream_field(0, "start_pts"), Some("0"), "{}: ref video start", f.name);
        assert_eq!(vst.duration, ref_optional_i64(r.stream_i64(0, "duration_ts")), "{}: video duration", f.name);
        assert_eq!(
            if vst.nb_frames == 0 { None } else { Some(vst.nb_frames) },
            r.stream_i64(0, "nb_frames"),
            "{}: video nb_frames",
            f.name
        );
        if f.time_base_owned {
            assert_eq!(vst.time_base, r.time_base(0), "{}: video time base", f.name);
        } else {
            // rate 0: avpriv_set_pts_info leaves the default; find_stream_info
            // later assigns 1/90000 in the reference.
            assert_eq!(vst.time_base, AVRational::new(0, 1), "{}: video tb default", f.name);
        }

        // ---- audio stream ----
        let ast = &ctx.streams[1];
        assert_eq!(ast.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: audio type", f.name);
        assert_eq!(r.stream_field(1, "codec_type"), Some("audio"), "{}: ref audio type", f.name);
        assert_eq!(ast.codecpar.codec_id, AV_CODEC_ID_PCM_U8, "{}: audio codec", f.name);
        assert_eq!(r.stream_field(1, "codec_name"), Some("pcm_u8"), "{}: ref audio codec", f.name);
        assert_eq!(ast.codecpar.codec_tag, 0, "{}: audio tag", f.name);
        assert_eq!(ast.codecpar.sample_rate, 22_050, "{}: audio rate", f.name);
        assert_eq!(r.stream_i64(1, "sample_rate"), Some(22_050), "{}: ref audio rate", f.name);
        assert_eq!(ast.codecpar.ch_layout.mask, 0x4, "{}: audio mask", f.name);
        assert_eq!(ast.codecpar.ch_layout.nb_channels, 1, "{}: audio channels", f.name);
        assert_eq!(r.stream_field(1, "channel_layout"), Some("mono"), "{}: ref layout", f.name);
        assert_eq!(ast.start_time, 0, "{}: audio start", f.name);
        assert_eq!(ast.duration, ref_optional_i64(r.stream_i64(1, "duration_ts")), "{}: audio duration", f.name);
        assert_eq!(ast.time_base, AVRational::new(1, 22_050), "{}: audio tb", f.name);
        assert_eq!(r.time_base(1), ast.time_base, "{}: ref audio tb", f.name);

        // ---- packets ----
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
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(Some(p.duration), rp.duration, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.flags & pkt_flag::CORRUPT != 0, rp.flags.contains('C'), "{}: pkt {idx} corrupt", f.name);
            assert_eq!(p.flags & pkt_flag::KEY != 0, rp.flags.contains('K'), "{}: pkt {idx} key", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            // Palette side data: presence must match the reference, and the
            // payload is always the full 1024-byte AVPALETTE_SIZE table.
            let has_pal = p.side_data.iter().any(|(t, d)| *t == 0 && d.len() == 1024);
            assert_eq!(has_pal, rp.side_data.iter().any(|s| s == "Palette"), "{}: pkt {idx} palette", f.name);
        }
    }

    // Last palette chunk wins: imx_palette_after writes (1,2,3) then (9,8,7).
    // AV_WL32 stores the packed 0xFFRRGGBB as B,G,R,A bytes.
    let data = load_hex("tests/imx/imx_palette_after.imx.hex");
    let mut demux = ImxDemuxer::new();
    let mut ctx = AVFormatContext::new("pal");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    let (ty, pal) = &pkt.side_data[0];
    assert_eq!(*ty, 0);
    assert_eq!(&pal[..4], &[7 << 2, 8 << 2, 9 << 2, 0xFF]);
    assert_eq!(&pal[4..], &[0u8; 1020]);
}
