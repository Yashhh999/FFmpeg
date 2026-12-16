//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build).
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time with (scratch dir, then converted to hex):
//!
//! ```text
//! # raw encoder output
//! ffmpeg -f lavfi -i "color=c=black:size=720x480:rate=30000/1001:duration=0.04" -c:v mpeg2video -f gxf raw.gxf
//! # (PAL: size=720x576 rate=25, MJPEG: -c:v mjpeg, MPEG-1: -c:v mpeg1video,
//! #  audio-only: sine 48000 Hz -> -ac 1 -c:a pcm_s16le,
//! #  A/V: both inputs, video first,
//! #  timecode: -metadata timecode=01:02:03:04)
//! # one remux so the muxer's bit_rate-derived "Br" field is 0 ...
//! ffmpeg -i raw.gxf -c copy -f gxf fixture.gxf
//! # ... and the fixture is a remux fixed point:
//! ffmpeg -i fixture.gxf -c copy -f gxf check.gxf   # check.gxf == fixture.gxf
//! ```
//!
//! Expected stream values below are ffprobe 9.1 output for those files (the
//! `StreamExpect` fields are exactly the ones `gxf_read_header`/`get_sindex`
//! can produce). Since each fixture is a remux fixed point, the mux
//! assertions compare our output against the embedded fixture bytes directly
//! (`ffmpeg -i fixture -c copy -f gxf out.gxf` with `out.gxf` named like the
//! fixture reproduces it byte for byte).
//!
//! Deliberate demuxer expectations that differ from ffprobe's display:
//! - `pts` is always `AV_NOPTS_VALUE` and `duration` is 0 (except DV): the
//!   values ffprobe shows (`pts`, `duration`, keyframe flags) are produced by
//!   the MPEG/JPEG parser and `compute_pkt_fields`, which are outside this
//!   crate. `gxf_packet` itself only sets `dts`, `stream_index` and the
//!   payload (see the crate docs).
//! - `width`/`height` are parser-derived too; the muxer needs `height`, so the
//!   oracle value is supplied to it explicitly in [`remux`].

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_gxf::{GxfDemuxer, GxfMuxer};
use rustmpeg_util::{AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF};

/// One expected `AVStream` as far as the GXF demuxer fills it.
#[derive(Clone, Copy)]
struct StreamExpect {
    codec_type: i32,
    codec_id: i32,
    time_base: AVRational,
    start_time: i64,
    duration: i64,
    sample_rate: i32,
    channels: i32,
    bits_per_coded_sample: i32,
    bit_rate: i64,
    block_align: i32,
}

impl StreamExpect {
    const fn new(codec_type: i32, codec_id: i32, time_base: AVRational) -> Self {
        Self {
            codec_type,
            codec_id,
            time_base,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            sample_rate: 0,
            channels: 0,
            bits_per_coded_sample: 0,
            bit_rate: 0,
            block_align: 0,
        }
    }

    const fn timing(mut self, start_time: i64, duration: i64) -> Self {
        self.start_time = start_time;
        self.duration = duration;
        self
    }

    const fn audio(
        mut self,
        sample_rate: i32,
        channels: i32,
        bits: i32,
        bit_rate: i64,
        block_align: i32,
    ) -> Self {
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.bits_per_coded_sample = bits;
        self.bit_rate = bit_rate;
        self.block_align = block_align;
        self
    }
}

/// `(stream_index, size, dts, pos)` - the fields `gxf_packet` sets.
type Pkt = (i32, usize, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    /// Decoder/parser-derived geometry (see the module docs); used when
    /// re-muxing.
    height: i32,
    /// Parser/`avformat_find_stream_info`-derived video bit rate, which the
    /// GXF demuxer itself never sets but `gxfenc` writes into its MPEG
    /// auxiliary data (`Br`); 0 when the oracle muxer saw none.
    video_bit_rate: i64,
    streams: &'static [StreamExpect],
    packets: &'static [Pkt],
    timecode: Option<&'static str>,
    timecode_at_mark_in: Option<&'static str>,
    timecode_at_mark_out: Option<&'static str>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "gxf_ntsc_1f.gxf",
        hex: "tests/fixtures/gxf_ntsc_1f.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5300, 0, 4796), (0, 288, 2, 10128)],
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_pal_2f.gxf",
        hex: "tests/fixtures/gxf_pal_2f.gxf.hex",
        height: 576,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1, 50)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1, 50)).timing(0, 4),
        ],
        packets: &[(0, 6348, 0, 4796), (0, 344, 2, 11176)],
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_mjpeg.gxf",
        hex: "tests/fixtures/gxf_mjpeg.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 2248, 0, 4692), (0, 2248, 2, 6972)],
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_mpeg1.gxf",
        hex: "tests/fixtures/gxf_mpeg1.gxf.hex",
        height: 480,
        video_bit_rate: 104_857_200,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG1VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5196, 0, 4804), (0, 184, 2, 10032)],
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_audio.gxf",
        hex: "tests/fixtures/gxf_audio.gxf.hex",
        height: 0,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, AVRational::new(1, 100))
                .timing(0, 0)
                .audio(48000, 1, 16, 768000, 2),
            StreamExpect::new(AVMEDIA_TYPE_UNKNOWN, AV_CODEC_ID_NONE, AVRational::new(1, 100)).timing(0, 0),
        ],
        packets: &[(0, 65536, 0, 4724)],
        timecode: None,
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:00"),
    },
    Fixture {
        name: "gxf_av.gxf",
        hex: "tests/fixtures/gxf_av.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 6),
            StreamExpect::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, AVRational::new(1001, 60000))
                .timing(0, 6)
                .audio(48000, 1, 16, 768000, 2),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 6),
        ],
        packets: &[
            (1, 65536, 0, 5020),
            (0, 5300, 0, 70588),
            (0, 288, 2, 75920),
            (0, 288, 4, 76240),
        ],
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:03"),
    },
    Fixture {
        name: "gxf_timecode.gxf",
        hex: "tests/fixtures/gxf_timecode.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5300, 0, 4800), (0, 288, 2, 10132)],
        timecode: Some("01:02:03:04"),
        timecode_at_mark_in: Some("01:02:03:04"),
        timecode_at_mark_out: Some("01:02:03:06"),
    },
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn diff_report(name: &str, ours: &[u8], oracle: &[u8]) -> String {
    let at = ours
        .iter()
        .zip(oracle)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(oracle.len()));
    format!(
        "{name} mux mismatch: len {} vs {}, first diff at {}: ours {:02x?} oracle {:02x?}",
        ours.len(),
        oracle.len(),
        at,
        &ours[at.saturating_sub(8)..(at + 8).min(ours.len())],
        &oracle[at.saturating_sub(8)..(at + 8).min(oracle.len())]
    )
}

fn demux(f: &Fixture, data: &[u8]) -> (AVFormatContext, GxfDemuxer, Vec<AVPacket>) {
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(data);
    let mut demux = GxfDemuxer::new();
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{} packet {}: {e}", f.name, packets.len()),
        }
    }
    (ctx, demux, packets)
}

/// Re-mux the demuxed packets and return the finished (patched) bytes.
fn remux(f: &Fixture, ctx: &AVFormatContext, demux: &GxfDemuxer, packets: &[AVPacket]) -> Vec<u8> {
    let mut mctx = AVFormatContext::new(f.name);
    for st in &ctx.streams {
        // ffmpeg's default stream selection drops codec-less tracks (the
        // timecode/data "none" streams); the GXF muxer re-creates its own
        // timecode track. Kept stream indices are unchanged because those
        // tracks always come last in the fixtures.
        if st.codecpar.codec_id == AV_CODEC_ID_NONE {
            continue;
        }
        let nst = mctx.new_stream();
        nst.codecpar = st.codecpar.clone();
        if nst.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            // width/height/bit_rate are filled by the parser/decoder
            // upstream, not by the GXF demuxer; the muxer requires the height
            // and writes bit_rate into its MPEG auxiliary data.
            nst.codecpar.height = f.height;
            nst.codecpar.bit_rate = f.video_bit_rate;
        }
    }
    let mut mux = GxfMuxer::new();
    // AVFormatContext has no container metadata: hand over the demuxer's
    // timecode field (upstream reads s->metadata["timecode"]).
    mux.timecode = demux.timecode.clone();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux header: {e}", f.name));
    for p in packets {
        mux.write_packet(&mut mctx, &mut out, p)
            .unwrap_or_else(|e| panic!("{} mux pkt: {e}", f.name));
    }
    mux.write_trailer(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux trailer: {e}", f.name));
    let mut bytes = out.into_bytes();
    mux.patch(&mut bytes);
    bytes
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);

    // --- probe
    assert_eq!(GxfDemuxer::probe_bytes(&data), 100, "{} probe", f.name);

    // --- demux header + streams
    let (ctx, demux, packets) = demux(f, &data);
    assert_eq!(ctx.streams.len(), f.streams.len(), "{} stream count", f.name);
    for (i, (st, exp)) in ctx.streams.iter().zip(f.streams).enumerate() {
        assert_eq!(st.index, i as i32, "{} st {i} index", f.name);
        assert_eq!(st.codecpar.codec_type, exp.codec_type, "{} st {i} type", f.name);
        assert_eq!(st.codecpar.codec_id, exp.codec_id, "{} st {i} codec", f.name);
        assert_eq!(st.time_base, exp.time_base, "{} st {i} tb", f.name);
        assert_eq!(st.start_time, exp.start_time, "{} st {i} start", f.name);
        assert_eq!(st.duration, exp.duration, "{} st {i} duration", f.name);
        assert_eq!(st.codecpar.sample_rate, exp.sample_rate, "{} st {i} rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, exp.channels, "{} st {i} ch", f.name);
        assert_eq!(
            st.codecpar.bits_per_coded_sample, exp.bits_per_coded_sample,
            "{} st {i} bits", f.name
        );
        assert_eq!(st.codecpar.bit_rate, exp.bit_rate, "{} st {i} bit_rate", f.name);
        assert_eq!(st.codecpar.block_align, exp.block_align, "{} st {i} block_align", f.name);
    }

    // --- timecode metadata stand-ins
    assert_eq!(demux.timecode.as_deref(), f.timecode, "{} timecode", f.name);
    assert_eq!(
        demux.timecode_at_mark_in.as_deref(),
        f.timecode_at_mark_in,
        "{} timecode_at_mark_in",
        f.name
    );
    assert_eq!(
        demux.timecode_at_mark_out.as_deref(),
        f.timecode_at_mark_out,
        "{} timecode_at_mark_out",
        f.name
    );

    // --- packets (size/dts/pos; pts and duration are parser territory)
    assert_eq!(packets.len(), f.packets.len(), "{} packet count", f.name);
    for (i, (p, &(stream, size, dts, pos))) in packets.iter().zip(f.packets).enumerate() {
        assert_eq!(p.stream_index, stream, "{} pkt {i} stream", f.name);
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, AV_NOPTS_VALUE, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, dts, "{} pkt {i} dts", f.name);
        // gxf_packet never sets a duration (DV streams get fields_per_frame).
        assert_eq!(p.duration, 0, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        // Only a short read sets AV_PKT_FLAG_CORRUPT; no keyframe flag.
        assert_eq!(p.flags, 0, "{} pkt {i} flags", f.name);
        let tb = ctx.streams[stream as usize].time_base;
        assert_eq!(p.time_base, tb, "{} pkt {i} tb", f.name);
    }

    // --- mux; each fixture is a remux fixed point of the oracle
    let bytes = remux(f, &ctx, &demux, &packets);
    assert!(bytes == data, "{}", diff_report(f.name, &bytes, &data));
}

#[test]
fn oracle_gxf_ntsc() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_gxf_pal() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_gxf_mjpeg() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_gxf_mpeg1() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_gxf_audio_only() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_gxf_audio_video() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_gxf_timecode() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_gxf_seek() {
    // Seeking uses the FLT-built index of stream 0 and gxf_resync_media; it
    // must land on the media packet carrying the requested field number.
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = GxfDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_seek(&mut ctx, &mut io, 2, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.dts, 2);
    assert_eq!(p.pos, 10128);
}
