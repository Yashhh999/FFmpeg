//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small libavformat modules ported from release/9.1:
//!
//! * Funcom ISS audio demuxer (`libavformat/iss.c`, `ff_iss_demuxer`)
//! * Digital Pictures SGA demuxer (`libavformat/sga.c`, `ff_sga_demuxer`)
//! * HDMV PGS SUP demuxer + muxer (`libavformat/supdec.c` / `supenc.c`)
//!
//! Fixture bytes are embedded as hex under `tests/iss/`, `tests/sga/` and
//! `tests/sup/`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output (`ffprobe -f <fmt> -show_format -show_streams -show_packets`)
//! captured by each `gen_fixtures.py`. SUP additionally embeds byte-identical
//! muxer output references (`*.remux.sup.hex`) produced by
//! `ffmpeg -f sup -i in.sup -map 0:0 -c copy -copyts -f sup out.sup`.
//!
//! Fields filled in by libavformat after the demuxer returns are compared
//! where they belong to the demuxer and documented otherwise: packet
//! `dts = pts` fallback, the `KEY` flag for intra-only audio codecs, packet
//! durations from codec frame sizes and stream `start_time`/`duration`/
//! `bit_rate` estimates are all produced by `ff_read_packet` /
//! `avformat_find_stream_info`, not by these demuxers.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_ISS, AV_CODEC_ID_HDMV_PGS_SUBTITLE, AV_CODEC_ID_PCM_SGA,
    AV_CODEC_ID_SGA_VIDEO, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{IssDemuxer, SgaDemuxer, SupDemuxer, SupMuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag,
};

/// Read packets until the demuxer returns an error (the C caller loop).
fn read_all<D: InputFormat + ?Sized>(
    demux: &mut D,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) -> (Vec<AVPacket>, i32) {
    let mut out = Vec::new();
    loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => {
                out.push(p);
                assert!(out.len() < 10_000, "demuxer does not terminate");
            }
            Err(e) => return (out, e),
        }
    }
}

// ---------------------------------------------------------------- ISS

struct IssFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Packets the demuxer yields after the reference packet list (ffprobe
    /// sometimes stops earlier: corrupt tail packets are dropped by
    /// avformat_find_stream_info, and rate 0 aborts before printing).
    /// `(size, has AV_PKT_FLAG_CORRUPT)`.
    extra: &'static [(usize, bool)],
}

const ISS_FIXTURES: &[IssFixture] = &[
    IssFixture {
        name: "iss_mono",
        input: "tests/iss/iss_mono.iss.hex",
        reference: "tests/iss/iss_mono.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
    IssFixture {
        name: "iss_stereo",
        input: "tests/iss/iss_stereo.iss.hex",
        reference: "tests/iss/iss_stereo.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
    IssFixture {
        name: "iss_rate1000",
        input: "tests/iss/iss_rate1000.iss.hex",
        reference: "tests/iss/iss_rate1000.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
    IssFixture {
        name: "iss_rate0",
        input: "tests/iss/iss_rate0.iss.hex",
        reference: "tests/iss/iss_rate0.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
    IssFixture {
        name: "iss_rate_big",
        input: "tests/iss/iss_rate_big.iss.hex",
        reference: "tests/iss/iss_rate_big.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[(64, false)],
    },
    IssFixture {
        name: "iss_short",
        input: "tests/iss/iss_short.iss.hex",
        reference: "tests/iss/iss_short.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
    IssFixture {
        name: "iss_tail",
        input: "tests/iss/iss_tail.iss.hex",
        reference: "tests/iss/iss_tail.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
    IssFixture {
        name: "iss_bad_size",
        input: "tests/iss/iss_bad_size.iss.hex",
        reference: "tests/iss/iss_bad_size.iss.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        extra: &[],
    },
    IssFixture {
        name: "iss_bad_token",
        input: "tests/iss/iss_bad_token.iss.hex",
        reference: "tests/iss/iss_bad_token.iss.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        extra: &[],
    },
    IssFixture {
        name: "iss_bad_stereo",
        input: "tests/iss/iss_bad_stereo.iss.hex",
        reference: "tests/iss/iss_bad_stereo.iss.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        extra: &[],
    },
    IssFixture {
        name: "iss_bad_rate",
        input: "tests/iss/iss_bad_rate.iss.hex",
        reference: "tests/iss/iss_bad_rate.iss.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        extra: &[],
    },
    IssFixture {
        name: "iss_hdr_only",
        input: "tests/iss/iss_hdr_only.iss.hex",
        reference: "tests/iss/iss_hdr_only.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
    IssFixture {
        name: "iss_no_space",
        input: "tests/iss/iss_no_space.iss.hex",
        reference: "tests/iss/iss_no_space.iss.ffprobe.txt",
        probe: 100,
        header_error: None,
        extra: &[],
    },
];

#[test]
fn oracle_iss_demux() {
    for f in ISS_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = IssDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        // av_probe_input_format reports 1 for the extension fallback when no
        // demuxer scored; iss_probe returns 0 there.
        if let Some(v) = r.format_field("probe_score") {
            let v: i32 = v.parse().unwrap();
            assert_eq!(
                demux.probe(&data),
                if v == 1 { 0 } else { v },
                "{}: ref probe score",
                f.name
            );
        }

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        assert_eq!(ctx.format_name, "iss", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Funcom ISS", "{}: long name", f.name);
        if let Some(v) = r.format_field("format_name") {
            assert_eq!(ctx.format_name, v, "{}: ref format name", f.name);
        }
        if let Some(v) = r.format_field("format_long_name") {
            assert_eq!(ctx.format_long_name, v, "{}: ref long name", f.name);
        }

        // Stream fields owned by iss_read_header.
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_IMA_ISS,
            "{}: codec",
            f.name
        );
        assert_eq!(st.codecpar.bits_per_coded_sample, 4, "{}: bits", f.name);
        assert_eq!(
            st.codecpar.block_align,
            demux.packet_size(),
            "{}: block align",
            f.name
        );
        assert_eq!(
            st.codecpar.bit_rate,
            i64::from(st.codecpar.ch_layout.nb_channels) * i64::from(st.codecpar.sample_rate) * 4,
            "{}: bit rate",
            f.name
        );
        if let Some(v) = r.stream_field(0, "sample_rate") {
            assert_eq!(
                st.codecpar.sample_rate.to_string(),
                v,
                "{}: sample rate",
                f.name
            );
        } else {
            // ffprobe aborted in find_stream_info (sample rate 0).
            assert_eq!(st.codecpar.sample_rate, 0, "{}: sample rate", f.name);
            assert_eq!(st.time_base, AVRational::new(0, 1), "{}: tb", f.name);
        }
        if let Some(v) = r.stream_field(0, "channels") {
            assert_eq!(
                st.codecpar.ch_layout.nb_channels.to_string(),
                v,
                "{}: channels",
                f.name
            );
        }
        if r.stream_field(0, "time_base").is_some() {
            assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        }

        // Packets: iss_read_packet sets size/pos/pts; dts/duration/flags are
        // left at the av_get_packet defaults.
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.pts,
                rp.pts.unwrap_or(AV_NOPTS_VALUE),
                "{}: pkt {idx} pts",
                f.name
            );
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
        }

        for (idx, &(size, corrupt)) in f.extra.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: extra {idx} error {e}", f.name));
            assert_eq!(p.size(), size, "{}: extra {idx} size", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                corrupt,
                "{}: extra {idx} corrupt",
                f.name
            );
        }

        // iss_read_packet reports a non-full packet (a clean EOF included) as
        // AVERROR_INVALIDDATA; demux.c rewrites it to EOF when pb is at EOF,
        // which is why ffprobe exits 0.
        let err = demux
            .read_packet(&mut ctx, &mut io)
            .err()
            .unwrap_or_else(|| panic!("{}: expected end error", f.name));
        assert_eq!(err, AVERROR_INVALIDDATA, "{}: end error", f.name);
    }
}

// ---------------------------------------------------------------- SGA

struct SgaFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// Packets returned before the end error.
    nb_packets: usize,
    /// `AV_PKT_FLAG_KEY` as set by sga_read_packet per returned packet.
    key: &'static [bool],
    end: i32,
}

const SGA_FIXTURES: &[SgaFixture] = &[
    SgaFixture {
        name: "sga_av",
        input: "tests/sga/sga_av.sga.hex",
        reference: "tests/sga/sga_av.sga.ffprobe.txt",
        probe: 100,
        nb_packets: 2,
        key: &[true, false],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_video_audio",
        input: "tests/sga/sga_video_audio.sga.hex",
        reference: "tests/sga/sga_video_audio.sga.ffprobe.txt",
        probe: 100,
        nb_packets: 1,
        key: &[true],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_multi",
        input: "tests/sga/sga_multi.sga.hex",
        reference: "tests/sga/sga_multi.sga.ffprobe.txt",
        probe: 100,
        nb_packets: 4,
        key: &[true, false, false, false],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_bad_video",
        input: "tests/sga/sga_bad_video.sga.hex",
        reference: "tests/sga/sga_bad_video.sga.ffprobe.txt",
        probe: 0,
        nb_packets: 0,
        key: &[],
        end: AVERROR_INVALIDDATA,
    },
    SgaFixture {
        name: "sga_bad_audio",
        input: "tests/sga/sga_bad_audio.sga.hex",
        reference: "tests/sga/sga_bad_audio.sga.ffprobe.txt",
        probe: 0,
        nb_packets: 0,
        key: &[],
        end: AVERROR_INVALIDDATA,
    },
    SgaFixture {
        name: "sga_zero_pad",
        input: "tests/sga/sga_zero_pad.sga.hex",
        reference: "tests/sga/sga_zero_pad.sga.ffprobe.txt",
        probe: 100,
        nb_packets: 1,
        key: &[true],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_short",
        input: "tests/sga/sga_short.sga.hex",
        reference: "tests/sga/sga_short.sga.ffprobe.txt",
        probe: 0,
        nb_packets: 1,
        key: &[true],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_rate",
        input: "tests/sga/sga_rate.sga.hex",
        reference: "tests/sga/sga_rate.sga.ffprobe.txt",
        probe: 100,
        nb_packets: 1,
        key: &[true],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_clock0",
        input: "tests/sga/sga_clock0.sga.hex",
        reference: "tests/sga/sga_clock0.sga.ffprobe.txt",
        probe: 0,
        nb_packets: 1,
        key: &[true],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_sector_hdr",
        input: "tests/sga/sga_sector_hdr.sga.hex",
        reference: "tests/sga/sga_sector_hdr.sga.ffprobe.txt",
        probe: 0,
        nb_packets: 1,
        key: &[false],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_video_only",
        input: "tests/sga/sga_video_only.sga.hex",
        reference: "tests/sga/sga_video_only.sga.ffprobe.txt",
        probe: 10,
        nb_packets: 1,
        key: &[true],
        end: AVERROR_EOF,
    },
    SgaFixture {
        name: "sga_empty",
        input: "tests/sga/sga_empty.sga.hex",
        reference: "tests/sga/sga_empty.sga.ffprobe.txt",
        probe: 0,
        nb_packets: 0,
        key: &[],
        end: AVERROR_EOF,
    },
];

#[test]
fn oracle_sga_demux() {
    for f in SGA_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = SgaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        // av_probe_input_format reports 1 for the extension fallback when no
        // demuxer scored; sga_probe returns 0 there.
        if let Some(v) = r.format_field("probe_score") {
            let v: i32 = v.parse().unwrap();
            assert_eq!(
                demux.probe(&data),
                if v == 1 { 0 } else { v },
                "{}: ref probe score",
                f.name
            );
        }

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

        assert_eq!(ctx.format_name, "sga", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Digital Pictures SGA",
            "{}: long name",
            f.name
        );
        if let Some(v) = r.format_field("format_name") {
            assert_eq!(ctx.format_name, v, "{}: ref format name", f.name);
        }

        let (pkts, end) = read_all(&mut demux, &mut ctx, &mut io);
        assert_eq!(pkts.len(), f.nb_packets, "{}: packet count", f.name);
        assert_eq!(end, f.end, "{}: end error", f.name);

        for (idx, p) in pkts.iter().enumerate() {
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                f.key[idx],
                "{}: pkt {idx} key",
                f.name
            );
            assert_eq!(p.flags & !pkt_flag::KEY, 0, "{}: pkt {idx} flags", f.name);
            // sga_*_packet never sets timestamps; ff_read_packet generates the
            // pts/dts/duration shown by ffprobe from cur_dts and durations.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            if let Some(rp) = r.packets.get(idx) {
                assert_eq!(
                    p.stream_index, rp.stream_index,
                    "{}: pkt {idx} stream",
                    f.name
                );
                assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
                assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
                assert_eq!(
                    p.duration,
                    rp.duration.unwrap_or(0),
                    "{}: pkt {idx} duration",
                    f.name
                );
                // The reference KEY flag adds ff_is_intra_only() for audio.
                let is_video = ctx
                    .streams
                    .get(p.stream_index as usize)
                    .is_some_and(|s| s.codecpar.codec_type == AVMEDIA_TYPE_VIDEO);
                if is_video {
                    assert_eq!(
                        p.flags & pkt_flag::KEY != 0,
                        rp.flags.contains('K'),
                        "{}: pkt {idx} ref key",
                        f.name
                    );
                } else {
                    // Intra-only audio always gets the key flag from
                    // ff_read_packet; the demuxer-side flag is in `key`.
                    assert!(rp.flags.contains('K'), "{}: pkt {idx} audio key", f.name);
                }
            }
        }

        // Streams created lazily by the packet readers.
        if !r.streams.is_empty() {
            assert_eq!(
                ctx.streams.len(),
                r.streams.len(),
                "{}: stream count",
                f.name
            );
        }
        for (i, st) in ctx.streams.iter().enumerate() {
            match st.codecpar.codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    assert_eq!(
                        st.codecpar.codec_id, AV_CODEC_ID_PCM_SGA,
                        "{}: audio codec",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.ch_layout,
                        rustmpeg_codec_core::codec_par::ChannelLayout {
                            mask: 0x4,
                            nb_channels: 1
                        },
                        "{}: audio layout",
                        f.name
                    );
                    if let Some(v) = r.stream_field(i, "sample_rate") {
                        assert_eq!(
                            st.codecpar.sample_rate.to_string(),
                            v,
                            "{}: audio rate",
                            f.name
                        );
                    }
                    if r.stream_field(i, "time_base").is_some() {
                        assert_eq!(st.time_base, r.time_base(i), "{}: audio tb", f.name);
                    }
                    if f.name == "sga_clock0" {
                        assert_eq!(st.codecpar.sample_rate, 0, "{}: clock 0 rate", f.name);
                        assert_eq!(
                            st.time_base,
                            AVRational::new(0, 1),
                            "{}: clock 0 tb",
                            f.name
                        );
                    }
                }
                AVMEDIA_TYPE_VIDEO => {
                    assert_eq!(
                        st.codecpar.codec_id, AV_CODEC_ID_SGA_VIDEO,
                        "{}: video codec",
                        f.name
                    );
                    if r.stream_field(i, "time_base").is_some() {
                        assert_eq!(st.time_base, r.time_base(i), "{}: video tb", f.name);
                    }
                }
                other => panic!("{}: unexpected stream type {other}", f.name),
            }
        }

        // sga_video_only has no audio, so the frame rate default (15/1) is
        // used: time base 1/15.
        if f.name == "sga_video_only" {
            assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 15));
        }

        // read_seek always fails after resetting the sector state.
        assert_eq!(
            demux.read_seek(&mut ctx, &mut io, 0, false),
            Err(-1),
            "{}: seek",
            f.name
        );
    }
}

// ---------------------------------------------------------------- SUP

struct SupFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    end: i32,
    /// Byte-identical muxer reference, when ffmpeg can remux the input.
    remux: Option<&'static str>,
}

const SUP_FIXTURES: &[SupFixture] = &[
    SupFixture {
        name: "sup_basic",
        input: "tests/sup/sup_basic.sup.hex",
        reference: "tests/sup/sup_basic.sup.ffprobe.txt",
        probe: 50,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_basic.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_pts0",
        input: "tests/sup/sup_pts0.sup.hex",
        reference: "tests/sup/sup_pts0.sup.ffprobe.txt",
        probe: 25,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_pts0.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_odd_ts",
        input: "tests/sup/sup_odd_ts.sup.hex",
        reference: "tests/sup/sup_odd_ts.sup.ffprobe.txt",
        probe: 25,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_odd_ts.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_one",
        input: "tests/sup/sup_one.sup.hex",
        reference: "tests/sup/sup_one.sup.ffprobe.txt",
        probe: 12,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_one.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_two",
        input: "tests/sup/sup_two.sup.hex",
        reference: "tests/sup/sup_two.sup.ffprobe.txt",
        probe: 25,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_two.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_four",
        input: "tests/sup/sup_four.sup.hex",
        reference: "tests/sup/sup_four.sup.ffprobe.txt",
        probe: 50,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_four.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_ten",
        input: "tests/sup/sup_ten.sup.hex",
        reference: "tests/sup/sup_ten.sup.ffprobe.txt",
        probe: 100,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_ten.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_bad_magic",
        input: "tests/sup/sup_bad_magic.sup.hex",
        reference: "tests/sup/sup_bad_magic.sup.ffprobe.txt",
        probe: 0,
        end: AVERROR_INVALIDDATA,
        remux: Some("tests/sup/sup_bad_magic.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_len_overrun",
        input: "tests/sup/sup_len_overrun.sup.hex",
        reference: "tests/sup/sup_len_overrun.sup.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
        remux: None,
    },
    SupFixture {
        name: "sup_truncated",
        input: "tests/sup/sup_truncated.sup.hex",
        reference: "tests/sup/sup_truncated.sup.ffprobe.txt",
        probe: 12,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_truncated.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_half_hdr",
        input: "tests/sup/sup_half_hdr.sup.hex",
        reference: "tests/sup/sup_half_hdr.sup.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_half_hdr.remux.sup.hex"),
    },
    SupFixture {
        name: "sup_empty",
        input: "tests/sup/sup_empty.sup.hex",
        reference: "tests/sup/sup_empty.sup.ffprobe.txt",
        probe: 0,
        end: AVERROR_EOF,
        remux: Some("tests/sup/sup_empty.remux.sup.hex"),
    },
];

fn rb16(data: &[u8], off: usize) -> u16 {
    (u16::from(data.get(off).copied().unwrap_or(0)) << 8)
        | u16::from(data.get(off + 1).copied().unwrap_or(0))
}

fn rb32(data: &[u8], off: usize) -> u32 {
    (u32::from(rb16(data, off)) << 16) | u32::from(rb16(data, off + 2))
}

#[test]
fn oracle_sup_demux_mux() {
    for f in SUP_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = SupDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        // av_probe_input_format reports 1 for the extension fallback when no
        // demuxer scored; sup_probe returns 0 there.
        if let Some(v) = r.format_field("probe_score") {
            let v: i32 = v.parse().unwrap();
            assert_eq!(
                demux.probe(&data),
                if v == 1 { 0 } else { v },
                "{}: ref probe score",
                f.name
            );
        }

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

        assert_eq!(ctx.format_name, "sup", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "raw HDMV Presentation Graphic Stream subtitles",
            "{}: long name",
            f.name
        );
        if let Some(v) = r.format_field("format_name") {
            assert_eq!(ctx.format_name, v, "{}: ref format name", f.name);
        }
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE,
            "{}: type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_HDMV_PGS_SUBTITLE,
            "{}: codec",
            f.name
        );
        assert_eq!(st.time_base, AVRational::new(1, 90000), "{}: tb", f.name);
        if r.stream_field(0, "time_base").is_some() {
            assert_eq!(st.time_base, r.time_base(0), "{}: ref tb", f.name);
        }

        let (pkts, end) = read_all(&mut demux, &mut ctx, &mut io);
        assert_eq!(end, f.end, "{}: end error", f.name);
        assert_eq!(pkts.len(), r.packets.len(), "{}: packet count", f.name);

        for (idx, (p, rp)) in pkts.iter().zip(r.packets.iter()).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.pts,
                rp.pts.unwrap_or(AV_NOPTS_VALUE),
                "{}: pkt {idx} pts",
                f.name
            );
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(
                p.flags & !(pkt_flag::KEY | pkt_flag::CORRUPT),
                0,
                "{}: pkt {idx} only key/corrupt flags",
                f.name
            );
            assert!(p.flags & pkt_flag::KEY != 0, "{}: pkt {idx} key", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            // The demuxer maps stored dts 0 to AV_NOPTS_VALUE; ff_read_packet
            // then prints dts = pts. Recover the stored value from the input.
            let stored_dts = rb32(&data, p.pos as usize + 6);
            let expect_dts = if stored_dts != 0 {
                i64::from(stored_dts)
            } else {
                AV_NOPTS_VALUE
            };
            assert_eq!(p.dts, expect_dts, "{}: pkt {idx} dts", f.name);
            if stored_dts != 0 {
                assert_eq!(
                    p.dts,
                    rp.dts.unwrap_or(AV_NOPTS_VALUE),
                    "{}: pkt {idx} ref dts",
                    f.name
                );
            }
        }

        // Byte-identical mux of the demuxed packets.
        if let Some(reference) = f.remux {
            let expected = load_hex(reference);
            let mut mux_ctx = AVFormatContext::new(f.name);
            let st = mux_ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
            st.codecpar.codec_id = AV_CODEC_ID_HDMV_PGS_SUBTITLE;
            let mut mux = SupMuxer::new();
            let mut out = MemoryIo::new_writable();
            mux.write_header(&mut mux_ctx, &mut out).unwrap();
            for p in &pkts {
                // ff_read_packet fills dts from pts before the muxer sees the
                // packet, so the system CLI muxes that value; reproduce it.
                let mut q = p.clone();
                if q.dts == AV_NOPTS_VALUE {
                    q.dts = q.pts;
                }
                mux.write_packet(&mut mux_ctx, &mut out, &q)
                    .unwrap_or_else(|e| panic!("{}: mux packet error {e}", f.name));
            }
            mux.write_trailer(&mut mux_ctx, &mut out).unwrap();
            assert_eq!(out.as_bytes(), &expected[..], "{}: mux bytes", f.name);
        }
    }
}

#[test]
fn sup_muxer_segment_split() {
    // One packet with two concatenated segments plus a trailing byte.
    let seg1 = [0x16u8, 0x00, 0x02, 0xAA, 0xBB];
    let seg2 = [0x80u8, 0x00, 0x01, 0xCC];
    let mut payload = Vec::new();
    payload.extend_from_slice(&seg1);
    payload.extend_from_slice(&seg2);

    let mut pkt = AVPacket::new(&payload);
    pkt.pts = 77;
    pkt.dts = 88;

    let mut ctx = AVFormatContext::new("split");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
    st.codecpar.codec_id = AV_CODEC_ID_HDMV_PGS_SUBTITLE;
    let mut mux = SupMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();

    let mut expected = Vec::new();
    for seg in [&seg1[..], &seg2[..]] {
        expected.extend_from_slice(b"PG");
        expected.extend_from_slice(&77u32.to_be_bytes());
        expected.extend_from_slice(&88u32.to_be_bytes());
        expected.extend_from_slice(seg);
    }
    assert_eq!(out.as_bytes(), &expected[..]);

    // dts AV_NOPTS_VALUE is written as 0.
    let mut pkt = AVPacket::new(&seg2);
    pkt.pts = 5;
    pkt.dts = AV_NOPTS_VALUE;
    let mut out = MemoryIo::new_writable();
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    assert_eq!(
        out.as_bytes(),
        &[b'P', b'G', 0, 0, 0, 5, 0, 0, 0, 0, 0x80, 0x00, 0x01, 0xCC][..]
    );

    // Declared segment length beyond the packet -> INVALIDDATA.
    let pkt = AVPacket::new(&[0x16, 0x00, 0x08, 0x00]);
    let mut out = MemoryIo::new_writable();
    assert_eq!(
        mux.write_packet(&mut ctx, &mut out, &pkt),
        Err(AVERROR_INVALIDDATA)
    );

    // 1 or 2 trailing bytes after the last segment -> INVALIDDATA.
    for tail in [&[0x16u8][..], &[0x16, 0x00][..]] {
        let pkt = AVPacket::new(tail);
        let mut out = MemoryIo::new_writable();
        assert_eq!(
            mux.write_packet(&mut ctx, &mut out, &pkt),
            Err(AVERROR_INVALIDDATA)
        );
    }
}
