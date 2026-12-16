//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! YUV4MPEG2 demuxer/muxer port.
//!
//! Fixture bytes are embedded as hex under `tests/y4m` and were produced at
//! dev time with (`testsrc2` is the deterministic lavfi source):
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -pix_fmt yuv420p -f yuv4mpegpipe gen_420p.y4m
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -pix_fmt yuv422p -f yuv4mpegpipe gen_422p.y4m
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -pix_fmt yuv444p -f yuv4mpegpipe gen_444p.y4m
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -pix_fmt gray    -f yuv4mpegpipe gen_mono.y4m
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -vf scale=37:23,setsar=1,format=yuv420p -f yuv4mpegpipe gen_odd_37x23.y4m
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -t 0.2 -pix_fmt yuv420p -vf setsar=2/1 -f yuv4mpegpipe gen_sar_2_1.y4m
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=30000/1001 -t 0.2 -pix_fmt yuv420p -f yuv4mpegpipe gen_ntsc.y4m
//! ```
//!
//! The `hdr_*` fixtures are byte-patched variants of `gen_420p`/`gen_444p`
//! (header tags, truncation, per-frame parameters); `err_*` / `old_magic`
//! exercise the demuxer error paths.
//!
//! Expected values are the ffprobe 9.1 output for those files
//! (`-show_streams -show_packets -show_data`), `st->duration` in frames
//! (`duration_ts`), and `raw_md5` is the md5 of `ffmpeg -i fixture -f rawvideo -`
//! (i.e. of the decoded frame payloads). The `*.ref.y4m.hex` references are
//! `ffmpeg -i fixture -c copy -fflags +bitexact -f yuv4mpegpipe ref.y4m`
//! (plus `-strict -1` for the non-standard 10-bit/alpha formats): the muxer
//! output must be byte-identical to them.

use rustmpeg_codec_core::codec_par::{color, field_order};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::yuv4mpeg::AVERROR_ENOTSUP;
use rustmpeg_formats_raw::{Yuv4mpegDemuxer, Yuv4mpegMuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_pix_fmt_from_name, pkt_flag,
};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: Option<&'static str>,
    strict: bool,
    width: i32,
    height: i32,
    pix_fmt: &'static str,
    time_base: (i32, i32),
    avg_frame_rate: (i32, i32),
    sar: (i32, i32),
    chroma_location: i32,
    color_range: i32,
    field_order: i32,
    /// `st->duration` in stream time_base units (frames).
    duration: i64,
    data_offset: i64,
    /// (pts, duration, size, pos) per packet, from ffprobe.
    packets: &'static [(i64, i64, usize, i64)],
    raw_md5: &'static str,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "gen_420p",
        input: "tests/y4m/gen_420p.y4m.hex",
        reference: Some("tests/y4m/gen_420p.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 4608, 62),
            (1, 1, 4608, 4676),
            (2, 1, 4608, 9290),
            (3, 1, 4608, 13904),
            (4, 1, 4608, 18518),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "gen_422p",
        input: "tests/y4m/gen_422p.y4m.hex",
        reference: Some("tests/y4m/gen_422p.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv422p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 48,
        packets: &[
            (0, 1, 6144, 54),
            (1, 1, 6144, 6204),
            (2, 1, 6144, 12354),
            (3, 1, 6144, 18504),
            (4, 1, 6144, 24654),
        ],
        raw_md5: "08d63f0ac907d53fe9fbee54896caa69",
    },
    Fixture {
        name: "gen_444p",
        input: "tests/y4m/gen_444p.y4m.hex",
        reference: Some("tests/y4m/gen_444p.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv444p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 48,
        packets: &[
            (0, 1, 9216, 54),
            (1, 1, 9216, 9276),
            (2, 1, 9216, 18498),
            (3, 1, 9216, 27720),
            (4, 1, 9216, 36942),
        ],
        raw_md5: "2b84448fdbcd27e0f480c715b5129bc0",
    },
    Fixture {
        name: "gen_mono",
        input: "tests/y4m/gen_mono.y4m.hex",
        reference: Some("tests/y4m/gen_mono.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "gray",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 2,
        field_order: 1,
        duration: 5,
        data_offset: 55,
        packets: &[
            (0, 1, 3072, 61),
            (1, 1, 3072, 3139),
            (2, 1, 3072, 6217),
            (3, 1, 3072, 9295),
            (4, 1, 3072, 12373),
        ],
        raw_md5: "b6ab0e2b21d735d617a6311b2e0ea610",
    },
    Fixture {
        name: "gen_odd_37x23",
        input: "tests/y4m/gen_odd_37x23.y4m.hex",
        reference: Some("tests/y4m/gen_odd_37x23.ref.y4m.hex"),
        strict: false,
        width: 37,
        height: 23,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 1307, 62),
            (1, 1, 1307, 1375),
            (2, 1, 1307, 2688),
            (3, 1, 1307, 4001),
            (4, 1, 1307, 5314),
        ],
        raw_md5: "1cce1b60b9c5e6d24534251fe8ece47e",
    },
    Fixture {
        name: "gen_sar_2_1",
        input: "tests/y4m/gen_sar_2_1.y4m.hex",
        reference: Some("tests/y4m/gen_sar_2_1.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (2, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 4608, 62),
            (1, 1, 4608, 4676),
            (2, 1, 4608, 9290),
            (3, 1, 4608, 13904),
            (4, 1, 4608, 18518),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "gen_ntsc",
        input: "tests/y4m/gen_ntsc.y4m.hex",
        reference: Some("tests/y4m/gen_ntsc.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1001, 30000),
        avg_frame_rate: (30000, 1001),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 6,
        data_offset: 62,
        packets: &[
            (0, 1, 4608, 68),
            (1, 1, 4608, 4682),
            (2, 1, 4608, 9296),
            (3, 1, 4608, 13910),
            (4, 1, 4608, 18524),
            (5, 1, 4608, 23138),
        ],
        raw_md5: "66003f1cc8a1831d3bb78b7d2057ff32",
    },
    Fixture {
        name: "hdr_interlace_t",
        input: "tests/y4m/hdr_interlace_t.y4m.hex",
        reference: Some("tests/y4m/hdr_interlace_t.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 2,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 4608, 62),
            (1, 1, 4608, 4676),
            (2, 1, 4608, 9290),
            (3, 1, 4608, 13904),
            (4, 1, 4608, 18518),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_interlace_b",
        input: "tests/y4m/hdr_interlace_b.y4m.hex",
        reference: Some("tests/y4m/hdr_interlace_b.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 3,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 4608, 62),
            (1, 1, 4608, 4676),
            (2, 1, 4608, 9290),
            (3, 1, 4608, 13904),
            (4, 1, 4608, 18518),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_interlace_q",
        input: "tests/y4m/hdr_interlace_q.y4m.hex",
        reference: Some("tests/y4m/hdr_interlace_q.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 0,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 4608, 62),
            (1, 1, 4608, 4676),
            (2, 1, 4608, 9290),
            (3, 1, 4608, 13904),
            (4, 1, 4608, 18518),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_420mpeg2",
        input: "tests/y4m/hdr_420mpeg2.y4m.hex",
        reference: Some("tests/y4m/hdr_420mpeg2.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 1,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 58,
        packets: &[
            (0, 1, 4608, 64),
            (1, 1, 4608, 4678),
            (2, 1, 4608, 9292),
            (3, 1, 4608, 13906),
            (4, 1, 4608, 18520),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_420paldv",
        input: "tests/y4m/hdr_420paldv.y4m.hex",
        reference: Some("tests/y4m/hdr_420paldv.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 3,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 58,
        packets: &[
            (0, 1, 4608, 64),
            (1, 1, 4608, 4678),
            (2, 1, 4608, 9292),
            (3, 1, 4608, 13906),
            (4, 1, 4608, 18520),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_411",
        input: "tests/y4m/hdr_411.y4m.hex",
        reference: Some("tests/y4m/hdr_411.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv411p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 48,
        packets: &[
            (0, 1, 4608, 54),
            (1, 1, 4608, 4668),
            (2, 1, 4608, 9282),
            (3, 1, 4608, 13896),
            (4, 1, 4608, 18510),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_no_c",
        input: "tests/y4m/hdr_no_c.y4m.hex",
        reference: Some("tests/y4m/hdr_no_c.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 32,
        packets: &[
            (0, 1, 4608, 38),
            (1, 1, 4608, 4652),
            (2, 1, 4608, 9266),
            (3, 1, 4608, 13880),
            (4, 1, 4608, 18494),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_no_f_a",
        input: "tests/y4m/hdr_no_f_a.y4m.hex",
        reference: Some("tests/y4m/hdr_no_f_a.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (0, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 45,
        packets: &[
            (0, 1, 4608, 51),
            (1, 1, 4608, 4665),
            (2, 1, 4608, 9279),
            (3, 1, 4608, 13893),
            (4, 1, 4608, 18507),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_f_nocolon",
        input: "tests/y4m/hdr_f_nocolon.y4m.hex",
        reference: Some("tests/y4m/hdr_f_nocolon.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 54,
        packets: &[
            (0, 1, 4608, 60),
            (1, 1, 4608, 4674),
            (2, 1, 4608, 9288),
            (3, 1, 4608, 13902),
            (4, 1, 4608, 18516),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_f_zero",
        input: "tests/y4m/hdr_f_zero.y4m.hex",
        reference: Some("tests/y4m/hdr_f_zero.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 55,
        packets: &[
            (0, 1, 4608, 61),
            (1, 1, 4608, 4675),
            (2, 1, 4608, 9289),
            (3, 1, 4608, 13903),
            (4, 1, 4608, 18517),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_colorrange_limited",
        input: "tests/y4m/hdr_colorrange_limited.y4m.hex",
        reference: Some("tests/y4m/hdr_colorrange_limited.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 1,
        field_order: 1,
        duration: 5,
        data_offset: 76,
        packets: &[
            (0, 1, 4608, 82),
            (1, 1, 4608, 4696),
            (2, 1, 4608, 9310),
            (3, 1, 4608, 13924),
            (4, 1, 4608, 18538),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_colorrange_full",
        input: "tests/y4m/hdr_colorrange_full.y4m.hex",
        reference: Some("tests/y4m/hdr_colorrange_full.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 2,
        field_order: 1,
        duration: 5,
        data_offset: 73,
        packets: &[
            (0, 1, 4608, 79),
            (1, 1, 4608, 4693),
            (2, 1, 4608, 9307),
            (3, 1, 4608, 13921),
            (4, 1, 4608, 18535),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_unknown_tags",
        input: "tests/y4m/hdr_unknown_tags.y4m.hex",
        reference: Some("tests/y4m/hdr_unknown_tags.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 83,
        packets: &[
            (0, 1, 4608, 89),
            (1, 1, 4608, 4703),
            (2, 1, 4608, 9317),
            (3, 1, 4608, 13931),
            (4, 1, 4608, 18545),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_a_0_0",
        input: "tests/y4m/hdr_a_0_0.y4m.hex",
        reference: Some("tests/y4m/hdr_a_0_0.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (0, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 4608, 62),
            (1, 1, 4608, 4676),
            (2, 1, 4608, 9290),
            (3, 1, 4608, 13904),
            (4, 1, 4608, 18518),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_frame_params",
        input: "tests/y4m/hdr_frame_params.y4m.hex",
        reference: Some("tests/y4m/hdr_frame_params.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 56,
        packets: &[
            (0, 1, 4608, 67),
            (1, 1, 4608, 4681),
            (2, 1, 4608, 9295),
            (3, 1, 4608, 13909),
            (4, 1, 4608, 18523),
        ],
        raw_md5: "72d6636869066148e50f35c134e6eb98",
    },
    Fixture {
        name: "hdr_xyscss_444",
        input: "tests/y4m/hdr_xyscss_444.y4m.hex",
        reference: Some("tests/y4m/hdr_xyscss_444.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv444p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 43,
        packets: &[
            (0, 1, 9216, 49),
            (1, 1, 9216, 9271),
            (2, 1, 9216, 18493),
            (3, 1, 9216, 27715),
            (4, 1, 9216, 36937),
        ],
        raw_md5: "2b84448fdbcd27e0f480c715b5129bc0",
    },
    Fixture {
        name: "hdr_truncated_frame",
        input: "tests/y4m/hdr_truncated_frame.y4m.hex",
        reference: Some("tests/y4m/hdr_truncated_frame.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 2,
        data_offset: 56,
        packets: &[(0, 1, 4608, 62), (1, 1, 4608, 4676)],
        raw_md5: "ad792068a43f05ae925f857a2e29f5b7",
    },
    Fixture {
        name: "hdr_truncated_frameheader",
        input: "tests/y4m/hdr_truncated_frameheader.y4m.hex",
        reference: Some("tests/y4m/hdr_truncated_frameheader.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 2,
        data_offset: 56,
        packets: &[(0, 1, 4608, 62), (1, 1, 4608, 4676)],
        raw_md5: "ad792068a43f05ae925f857a2e29f5b7",
    },
    Fixture {
        name: "hdr_header_only",
        input: "tests/y4m/hdr_header_only.y4m.hex",
        reference: Some("tests/y4m/hdr_header_only.ref.y4m.hex"),
        strict: false,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 2,
        color_range: 0,
        field_order: 1,
        duration: 0,
        data_offset: 56,
        packets: &[],
        raw_md5: "d41d8cd98f00b204e9800998ecf8427e",
    },
    Fixture {
        name: "hdr_420p10",
        input: "tests/y4m/hdr_420p10.y4m.hex",
        reference: Some("tests/y4m/hdr_420p10.ref.y4m.hex"),
        strict: true,
        width: 64,
        height: 48,
        pix_fmt: "yuv420p10le",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 0,
        field_order: 1,
        duration: 5,
        data_offset: 54,
        packets: &[
            (0, 1, 9216, 60),
            (1, 1, 9216, 9282),
            (2, 1, 9216, 18504),
            (3, 1, 9216, 27726),
            (4, 1, 9216, 36948),
        ],
        raw_md5: "ae01868f62c151a6e8917fc1a4655e93",
    },
    Fixture {
        name: "hdr_444alpha",
        input: "tests/y4m/hdr_444alpha.y4m.hex",
        reference: Some("tests/y4m/hdr_444alpha.ref.y4m.hex"),
        strict: true,
        width: 64,
        height: 48,
        pix_fmt: "yuva444p",
        time_base: (1, 25),
        avg_frame_rate: (25, 1),
        sar: (1, 1),
        chroma_location: 0,
        color_range: 0,
        field_order: 1,
        duration: 2,
        data_offset: 53,
        packets: &[(0, 1, 12288, 59), (1, 1, 12288, 12353)],
        raw_md5: "91ff0dac5df86e798bfef5e573536b08",
    },
];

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

fn demux_all(f: &Fixture) -> (AVFormatContext, Vec<AVPacket>, i32) {
    let data = load_hex(f.input);
    let mut demux = Yuv4mpegDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));
    let mut pkts = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => break e,
        }
    };
    (ctx, pkts, end)
}

#[test]
fn oracle_yuv4mpeg_demux_fields_and_packets() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let mut demux = Yuv4mpegDemuxer::new();
        assert_eq!(demux.probe(&data), 100, "{}: probe", f.name);
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

        let st = &ctx.streams[0];
        assert_eq!(
            (st.codecpar.width, st.codecpar.height),
            (f.width, f.height),
            "{}: dims",
            f.name
        );
        assert_eq!(
            st.codecpar.format,
            av_pix_fmt_from_name(f.pix_fmt)
                .unwrap_or_else(|| panic!("{}: unknown pix fmt {}", f.name, f.pix_fmt)),
            "{}: pix fmt",
            f.name
        );
        assert_eq!(
            st.time_base,
            AVRational::new(f.time_base.0, f.time_base.1),
            "{}: time_base",
            f.name
        );
        assert_eq!(
            st.avg_frame_rate,
            AVRational::new(f.avg_frame_rate.0, f.avg_frame_rate.1),
            "{}: avg_frame_rate",
            f.name
        );
        assert_eq!(
            st.sample_aspect_ratio,
            AVRational::new(f.sar.0, f.sar.1),
            "{}: sar",
            f.name
        );
        assert_eq!(
            st.codecpar.chroma_location, f.chroma_location,
            "{}: chroma_location",
            f.name
        );
        assert_eq!(
            st.codecpar.color_range, f.color_range,
            "{}: color_range",
            f.name
        );
        assert_eq!(
            st.codecpar.field_order, f.field_order,
            "{}: field_order",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_RAWVIDEO,
            "{}: codec",
            f.name
        );
        assert_eq!(st.duration, f.duration, "{}: st duration", f.name);
        assert_eq!(
            demux.data_offset(),
            f.data_offset,
            "{}: data offset",
            f.name
        );

        let mut payload = Vec::new();
        for (idx, &(pts, dur, size, pos)) in f.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: packet {idx} stream", f.name);
            assert_eq!((p.pts, p.dts), (pts, pts), "{}: packet {idx} pts", f.name);
            assert_eq!(p.duration, dur, "{}: packet {idx} duration", f.name);
            assert_eq!(p.size(), size, "{}: packet {idx} size", f.name);
            assert_eq!(p.pos, pos, "{}: packet {idx} pos", f.name);
            assert_eq!(p.flags, pkt_flag::KEY, "{}: packet {idx} flags", f.name);
            payload.extend_from_slice(p.data());
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: end of stream",
            f.name
        );
        assert_eq!(
            md5_hex(&payload),
            f.raw_md5,
            "{}: decoded payload md5",
            f.name
        );
    }
}

#[test]
fn oracle_yuv4mpeg_mux_byte_identical() {
    for f in FIXTURES {
        let Some(ref_file) = f.reference else {
            continue;
        };
        let expected = load_hex(ref_file);
        let (mut ctx, pkts, end) = demux_all(f);
        assert_eq!(end, AVERROR_EOF, "{}: demux end", f.name);

        let mut mux = Yuv4mpegMuxer::with_strict(f.strict);
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: mux header error {e}", f.name));
        for (i, p) in pkts.iter().enumerate() {
            mux.write_packet(&mut ctx, &mut out, p)
                .unwrap_or_else(|e| panic!("{}: mux packet {i} error {e}", f.name));
        }
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        let bytes = out.into_bytes();
        if bytes != expected {
            let off = bytes.iter().zip(&expected).position(|(a, b)| a != b);
            panic!(
                "{}: mux output differs at {:?} (len {} vs oracle {})",
                f.name,
                off,
                bytes.len(),
                expected.len()
            );
        }
    }
}

#[test]
fn oracle_yuv4mpeg_header_errors() {
    // (fixture, probe score, read_header error)
    let cases: &[(&str, i32, i32)] = &[
        ("err_bad_magic", 0, -22),
        ("err_bad_c", 100, AVERROR_INVALIDDATA),
        ("err_interlace_m", 100, AVERROR_ENOTSUP),
        ("err_oversized_header", 100, -22),
        ("err_empty", 0, -22),
        ("old_magic", 0, -22),
    ];
    for &(name, probe, err) in cases {
        let data = load_hex(&format!("tests/y4m/{name}.y4m.hex"));
        let mut demux = Yuv4mpegDemuxer::new();
        assert_eq!(demux.probe(&data), probe, "{name}: probe");
        let mut ctx = AVFormatContext::new(name);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            err,
            "{name}: header error"
        );
    }
}

#[test]
fn oracle_yuv4mpeg_bad_frame_magic() {
    // Header is valid, the first frame header is "FRAMX": the demuxer
    // reports AVERROR_INVALIDDATA and the oracle remux contains only the
    // (regenerated) stream header.
    let data = load_hex("tests/y4m/err_bad_frame_magic.y4m.hex");
    let expected = load_hex("tests/y4m/err_bad_frame_magic.ref.y4m.hex");
    let mut demux = Yuv4mpegDemuxer::new();
    let mut ctx = AVFormatContext::new("err_bad_frame_magic");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    let mut mux = Yuv4mpegMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), expected);
}

#[test]
fn oracle_yuv4mpeg_seek() {
    // gen_420p: data_offset 56, packet_size 4608 + 6.
    let f = FIXTURES.iter().find(|f| f.name == "gen_420p").unwrap();
    let data = load_hex(f.input);
    let mut demux = Yuv4mpegDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();

    demux.read_seek(&mut ctx, &mut io, 2, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p.pts, p.pos), (2, 9290));

    // AVSEEK_FLAG_BYTE is ignored upstream: same result with by_bytes set.
    demux.read_seek(&mut ctx, &mut io, 3, true).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p.pts, p.pos), (3, 13904));

    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, -1, false).unwrap_err(),
        -1
    );
}

#[test]
fn fixtures_cover_all_field_order_and_range_values() {
    // Guard against the table drifting from the enum constants.
    let _ = (
        color::RANGE_MPEG,
        color::RANGE_JPEG,
        field_order::TT,
        field_order::BB,
    );
    assert!(FIXTURES.iter().any(|f| f.field_order == field_order::TT));
    assert!(FIXTURES.iter().any(|f| f.field_order == field_order::BB));
    assert!(
        FIXTURES
            .iter()
            .any(|f| f.field_order == field_order::UNKNOWN)
    );
    assert!(FIXTURES.iter().any(|f| f.color_range == color::RANGE_MPEG));
    assert!(FIXTURES.iter().any(|f| f.color_range == color::RANGE_JPEG));
}
