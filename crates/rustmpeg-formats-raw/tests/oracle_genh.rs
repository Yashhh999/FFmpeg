//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the GENH
//! demuxer ported from release/9.1 (`libavformat/genh.c`, `ff_genh_demuxer`).
//!
//! Fixture bytes are embedded as hex under `tests/genh/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`)
//! captured by `gen_fixtures.py` (with `-f genh` for the two files whose probe
//! is intentionally invalid). GENH has no muxer in FFmpeg 9.1.
//!
//! The demuxer owns: format name, codec id/type, channel count/layout, sample
//! rate, block align, extradata, `duration` and `time_base`. `block_align` is
//! not printed by ffprobe, so the expected values are the C-derived ones in
//! the fixture table. Packet `pts`/`dts`/`duration` and the KEY flag come from
//! demux.c / the parser, not the demuxer.

mod common;

use common::{load_hex, Reference};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::GenhDemuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE, pkt_flag};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
    block_align: i32,
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "genh_psx", input: "tests/genh/genh_psx.genh.hex", reference: "tests/genh/genh_psx.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 32 },
    Fixture { name: "genh_ima_wav", input: "tests/genh/genh_ima_wav.genh.hex", reference: "tests/genh/genh_ima_wav.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 36 },
    Fixture { name: "genh_ima_wav11", input: "tests/genh/genh_ima_wav11.genh.hex", reference: "tests/genh/genh_ima_wav11.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 72 },
    Fixture { name: "genh_dtk", input: "tests/genh/genh_dtk.genh.hex", reference: "tests/genh/genh_dtk.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 64 },
    Fixture { name: "genh_s16be_planar", input: "tests/genh/genh_s16be_planar.genh.hex", reference: "tests/genh/genh_s16be_planar.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 2 },
    Fixture { name: "genh_s16le_planar", input: "tests/genh/genh_s16le_planar.genh.hex", reference: "tests/genh/genh_s16le_planar.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 8 },
    Fixture { name: "genh_s8_planar", input: "tests/genh/genh_s8_planar.genh.hex", reference: "tests/genh/genh_s8_planar.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 1 },
    Fixture { name: "genh_sdx2", input: "tests/genh/genh_sdx2.genh.hex", reference: "tests/genh/genh_sdx2.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 16 },
    Fixture { name: "genh_ima_ws", input: "tests/genh/genh_ima_ws.genh.hex", reference: "tests/genh/genh_ima_ws.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 8 },
    Fixture { name: "genh_aica", input: "tests/genh/genh_aica.genh.hex", reference: "tests/genh/genh_aica.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 32 },
    Fixture { name: "genh_u8", input: "tests/genh/genh_u8.genh.hex", reference: "tests/genh/genh_u8.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 1 },
    Fixture { name: "genh_ima_qt", input: "tests/genh/genh_ima_qt.genh.hex", reference: "tests/genh/genh_ima_qt.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 34 },
    Fixture { name: "genh_thp", input: "tests/genh/genh_thp.genh.hex", reference: "tests/genh/genh_thp.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 16 },
    Fixture { name: "genh_thp_dsp1", input: "tests/genh/genh_thp_dsp1.genh.hex", reference: "tests/genh/genh_thp_dsp1.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 16 },
    Fixture { name: "genh_start800", input: "tests/genh/genh_start800.genh.hex", reference: "tests/genh/genh_start800.genh.ffprobe.txt", probe: 66, forced: false, header_error: None, end: AVERROR_EOF, block_align: 1 },
    Fixture { name: "genh_thp_dsp1_badint", input: "tests/genh/genh_thp_dsp1_badint.genh.hex", reference: "tests/genh/genh_thp_dsp1_badint.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(-5), end: 0, block_align: 0 },
    Fixture { name: "genh_thp_int3", input: "tests/genh/genh_thp_int3.genh.hex", reference: "tests/genh/genh_thp_int3.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    Fixture { name: "genh_ch0", input: "tests/genh/genh_ch0.genh.hex", reference: "tests/genh/genh_ch0.genh.ffprobe.txt", probe: 0, forced: false, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    Fixture { name: "genh_align_neg", input: "tests/genh/genh_align_neg.genh.hex", reference: "tests/genh/genh_align_neg.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    Fixture { name: "genh_rate_neg", input: "tests/genh/genh_rate_neg.genh.hex", reference: "tests/genh/genh_rate_neg.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    Fixture { name: "genh_align0", input: "tests/genh/genh_align0.genh.hex", reference: "tests/genh/genh_align0.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    Fixture { name: "genh_bad_codec", input: "tests/genh/genh_bad_codec.genh.hex", reference: "tests/genh/genh_bad_codec.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_PATCHWELCOME), end: 0, block_align: 0 },
    Fixture { name: "genh_hdr_gt_start", input: "tests/genh/genh_hdr_gt_start.genh.hex", reference: "tests/genh/genh_hdr_gt_start.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    Fixture { name: "genh_thp_ch3", input: "tests/genh/genh_thp_ch3.genh.hex", reference: "tests/genh/genh_thp_ch3.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_PATCHWELCOME), end: 0, block_align: 0 },
    Fixture { name: "genh_thp_coef1", input: "tests/genh/genh_thp_coef1.genh.hex", reference: "tests/genh/genh_thp_coef1.genh.ffprobe.txt", probe: 66, forced: false, header_error: Some(AVERROR_PATCHWELCOME), end: 0, block_align: 0 },
    Fixture { name: "genh_probe_bad", input: "tests/genh/genh_probe_bad.genh.hex", reference: "tests/genh/genh_probe_bad.genh.ffprobe.txt", probe: 0, forced: true, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
    Fixture { name: "genh_short", input: "tests/genh/genh_short.genh.hex", reference: "tests/genh/genh_short.genh.ffprobe.txt", probe: 66, forced: true, header_error: Some(AVERROR_INVALIDDATA), end: 0, block_align: 0 },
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

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_ADPCM_PSX => "adpcm_psx",
        AV_CODEC_ID_ADPCM_IMA_WAV => "adpcm_ima_wav",
        AV_CODEC_ID_ADPCM_DTK => "adpcm_dtk",
        AV_CODEC_ID_PCM_S16BE_PLANAR => "pcm_s16be_planar",
        AV_CODEC_ID_PCM_S16LE_PLANAR => "pcm_s16le_planar",
        AV_CODEC_ID_PCM_S8_PLANAR => "pcm_s8_planar",
        AV_CODEC_ID_SDX2_DPCM => "sdx2_dpcm",
        AV_CODEC_ID_ADPCM_IMA_WS => "adpcm_ima_ws",
        AV_CODEC_ID_ADPCM_AICA => "adpcm_aica",
        AV_CODEC_ID_ADPCM_THP => "adpcm_thp",
        AV_CODEC_ID_PCM_U8 => "pcm_u8",
        AV_CODEC_ID_ADPCM_IMA_QT => "adpcm_ima_qt",
        other => panic!("unmapped codec id {other}"),
    }
}

#[test]
fn oracle_genh_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = GenhDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            assert!(r.streams.is_empty(), "{}: ffprobe printed no stream", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "genh", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "GENeric Header", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("genh"), "{}: ref name", f.name);
        if !f.forced {
            let want = f.probe.to_string();
            assert_eq!(r.format_field("probe_score"), Some(want.as_str()), "{}: ref probe", f.name);
        }
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: codec type", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("audio"), "{}: ref type", f.name);
        assert_eq!(r.stream_field(0, "codec_name"), Some(codec_name(st.codecpar.codec_id)), "{}: codec name", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(i64::from(st.codecpar.sample_rate), r.stream_i64(0, "sample_rate").unwrap(), "{}: sample rate", f.name);
        assert_eq!(i64::from(st.codecpar.ch_layout.nb_channels), r.stream_i64(0, "channels").unwrap(), "{}: channels", f.name);
        let want_mask = match r.stream_field(0, "channel_layout") {
            Some("mono") => 0x4,
            Some("stereo") => 0x3,
            _ => 0,
        };
        assert_eq!(st.codecpar.ch_layout.mask, want_mask, "{}: channel mask", f.name);
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time untouched", f.name);
        assert_eq!(st.duration, r.stream_i64(0, "duration_ts").unwrap(), "{}: duration", f.name);

        match r.stream_i64(0, "extradata_size") {
            Some(size) => {
                assert_eq!(st.codecpar.extradata.len() as i64, size, "{}: extradata size", f.name);
                assert_eq!(
                    md5_hex(&st.codecpar.extradata),
                    r.stream_field(0, "extradata_hash").unwrap().strip_prefix("MD5:").unwrap(),
                    "{}: extradata hash",
                    f.name
                );
            }
            None => assert!(st.codecpar.extradata.is_empty(), "{}: no extradata", f.name),
        }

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
            // KEY and duration are filled by demux.c / the parser.
            assert!(rp.flags.contains('K'), "{}: pkt {idx} ref key", f.name);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}
