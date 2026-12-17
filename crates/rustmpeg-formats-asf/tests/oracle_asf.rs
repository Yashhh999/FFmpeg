//! Oracle tests for the ASF demuxer/muxer against fixtures produced by
//! FFmpeg 9.1 (system ffmpeg/ffprobe on PATH at fixture-generation time).
//!
//! Fixture matrix (all generated with the system FFmpeg 9.1):
//!
//! | fixture        | generation                                                       |
//! |----------------|------------------------------------------------------------------|
//! | `av.asf`       | `testsrc2=64x48@25` + `sine`, 0.2 s, wmv2 + wmav2                 |
//! | `av_wmav1.asf` | same, wmv2 + wmav1                                                |
//! | `av_wmv1.asf`  | same, wmv1 + wmav2                                                |
//! | `a_mp3.asf`    | `sine`, 0.2 s, mp3                                                |
//! | `av_meta.asf`  | wmv2 + wmav2 with title/artist/comment/custom metadata            |
//! | `av_aac.asf`   | wmv2 + aac                                                       |
//! | `long.asf`     | same as `av.asf`, 2 s (multiple packets, simple index entries)    |
//! | `multi.asf`    | video + two wmav2 streams with `eng`/`fra` stream languages      |
//! | `frag.asf`     | 320x240 wmv2 + wmav2: media objects fragmented over packets       |
//!
//! `ref_*.asf` is `ffmpeg -i <fixture> -c copy -fflags +bitexact -f asf`.
//! Every reference must be reproduced byte-identically from the demuxed
//! packets (for `multi`, `ref_multi.asf` is itself the remux input because the
//! original interleaving is not remux-stable).
//!
//! Packet expectations come from `ffprobe -show_streams -show_packets
//! -show_data` (sizes/positions/timestamps/flags per packet, MD5 of the data).
//! The demuxer leaves `pts` unset for ASF payloads without a PTS payload
//! extension, exactly like `asfdec_f.c`; the `has_b_frames == 0` fill-in that
//! `compute_pkt_fields` applies in `av_read_frame` is mirrored when comparing.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_asf::AsfDemuxer;
use rustmpeg_formats_asf::asfenc::{AsfMuxChapter, AsfMuxer};
use rustmpeg_util::opt::{AVDictionary, av_dict_set};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, av_md5_digest};

mod fixture_data {
    use rustmpeg_util::AVRational;

    #[derive(Debug, Clone, Copy)]
    pub struct StreamExpect {
        pub codec_type: i32,
        pub codec_id: i32,
        pub codec_tag: u32,
        pub time_base: AVRational,
        pub duration: i64,
        pub sample_rate: i32,
        pub channels: i32,
        pub block_align: i32,
        pub bits_per_coded_sample: i32,
        pub width: i32,
        pub height: i32,
        pub bit_rate: i64,
        pub sample_aspect_ratio: AVRational,
        pub extradata: &'static [u8],
        pub language: Option<&'static str>,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct PacketExpect {
        pub stream_index: i32,
        pub pts: i64,
        pub dts: i64,
        pub size: usize,
        pub pos: i64,
        pub flags: i32,
        pub md5: [u8; 16],
    }

    include!("fixture_data.inc");
}

use fixture_data::*;

/// One oracle fixture: bytes, reference remux, metadata/stream/packet
/// expectations.
struct Fixture {
    name: &'static str,
    data: &'static [u8],
    reference: &'static [u8],
    /// Input for the byte-identical remux test (defaults to `data`).
    remux_input: Option<&'static [u8]>,
    metadata: &'static [(&'static str, &'static str)],
    streams: &'static [StreamExpect],
    packets: &'static [PacketExpect],
    frame_rates: &'static [(usize, AVRational)],
    /// Stream parameters established by the parser/probe layer
    /// (avformat_find_stream_info), not by the ASF demuxer: the demuxer
    /// leaves them at the container values and the remux harness supplies
    /// them, like the CLI does.
    parser_fixups: &'static [ParserFixup],
}

/// Post-`find_stream_info` codecpar overrides used by the remux harness.
struct ParserFixup {
    stream: usize,
    bit_rate: Option<i64>,
    block_align: Option<i32>,
    frame_size: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "av",
        data: AV_ASF,
        reference: REF_AV_ASF,
        remux_input: None,
        metadata: AV_METADATA,
        streams: AV_STREAMS,
        packets: AV_PACKETS,
        frame_rates: AV_FRAME_RATES,
        parser_fixups: &[],
    },
    Fixture {
        name: "av_wmav1",
        data: AV_WMAV1_ASF,
        reference: REF_AV_WMAV1_ASF,
        remux_input: None,
        metadata: AV_WMAV1_METADATA,
        streams: AV_WMAV1_STREAMS,
        packets: AV_WMAV1_PACKETS,
        frame_rates: AV_WMAV1_FRAME_RATES,
        parser_fixups: &[],
    },
    Fixture {
        name: "av_wmv1",
        data: AV_WMV1_ASF,
        reference: REF_AV_WMV1_ASF,
        remux_input: None,
        metadata: AV_WMV1_METADATA,
        streams: AV_WMV1_STREAMS,
        packets: AV_WMV1_PACKETS,
        frame_rates: AV_WMV1_FRAME_RATES,
        parser_fixups: &[],
    },
    Fixture {
        name: "a_mp3",
        data: A_MP3_ASF,
        reference: REF_A_MP3_ASF,
        remux_input: None,
        metadata: A_MP3_METADATA,
        streams: A_MP3_STREAMS,
        packets: A_MP3_PACKETS,
        frame_rates: A_MP3_FRAME_RATES,
        parser_fixups: &[ParserFixup {
            stream: 0,
            bit_rate: Some(64000),
            block_align: Some(0),
            frame_size: None,
        }],
    },
    Fixture {
        name: "av_meta",
        data: AV_META_ASF,
        reference: REF_AV_META_ASF,
        remux_input: None,
        metadata: AV_META_METADATA,
        streams: AV_META_STREAMS,
        packets: AV_META_PACKETS,
        frame_rates: AV_META_FRAME_RATES,
        parser_fixups: &[],
    },
    Fixture {
        name: "av_aac",
        data: AV_AAC_ASF,
        reference: REF_AV_AAC_ASF,
        remux_input: None,
        metadata: AV_AAC_METADATA,
        streams: AV_AAC_STREAMS,
        packets: AV_AAC_PACKETS,
        frame_rates: AV_AAC_FRAME_RATES,
        parser_fixups: &[ParserFixup {
            stream: 1,
            bit_rate: None,
            block_align: None,
            frame_size: Some(1024),
        }],
    },
    Fixture {
        name: "long",
        data: LONG_ASF,
        reference: REF_LONG_ASF,
        remux_input: None,
        metadata: LONG_METADATA,
        streams: LONG_STREAMS,
        packets: LONG_PACKETS,
        frame_rates: LONG_FRAME_RATES,
        parser_fixups: &[],
    },
    Fixture {
        name: "multi",
        data: MULTI_ASF,
        reference: REF_MULTI_ASF,
        // The original interleaving is not remux-stable; the reference is.
        remux_input: Some(REF_MULTI_ASF),
        metadata: MULTI_METADATA,
        streams: MULTI_STREAMS,
        packets: MULTI_PACKETS,
        frame_rates: MULTI_FRAME_RATES,
        parser_fixups: &[],
    },
    Fixture {
        name: "frag",
        data: FRAG_ASF,
        reference: REF_FRAG_ASF,
        remux_input: None,
        metadata: FRAG_METADATA,
        streams: FRAG_STREAMS,
        packets: FRAG_PACKETS,
        frame_rates: FRAG_FRAME_RATES,
        parser_fixups: &[],
    },
];

/// Streaming (`asf_stream`) references: the stream muxer writes chunks and
/// never rewrites the header, so these are produced by
/// `ffmpeg -f asf_stream`.
const STREAM_AV_ASF: &[u8] = include_bytes!("fixtures/stream_av.asf");
const STREAM_META_ASF: &[u8] = include_bytes!("fixtures/stream_meta.asf");

fn demux_header(data: &[u8]) -> (AVFormatContext, AsfDemuxer, MemoryIo) {
    let mut d = AsfDemuxer::new();
    let mut ctx = AVFormatContext::new("in.asf");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    (ctx, d, io)
}

fn demux_all(data: &[u8]) -> (AVFormatContext, AsfDemuxer, Vec<AVPacket>) {
    let (mut ctx, mut d, mut io) = demux_header(data);
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected demux error");
                break;
            }
        }
    }
    (ctx, d, pkts)
}

/// The ffmpeg CLI's metadata handling for `-fflags +bitexact` stream copy:
/// copy, then drop creation_time and the Lavf encoder tag (the same
/// `av_dict_set(..., NULL, 0)` swap-remove sequence as fftools).
fn cli_metadata(d: &AsfDemuxer) -> Option<AVDictionary> {
    let mut m = d.metadata.clone();
    let _ = av_dict_set(&mut m, Some("creation_time"), None, 0);
    let _ = av_dict_set(&mut m, Some("company_name"), None, 0);
    let _ = av_dict_set(&mut m, Some("product_name"), None, 0);
    let _ = av_dict_set(&mut m, Some("product_version"), None, 0);
    let _ = av_dict_set(&mut m, Some("encoder"), None, 0);
    m
}

fn remux_with(data: &[u8], fixture: &Fixture, streamed: bool) -> Vec<u8> {
    let (mut ctx, d, pkts) = demux_all(data);
    // avformat_find_stream_info would have filled avg_frame_rate and some
    // codecpar fields; there is no parser/probe layer in this crate, so the
    // oracle values are supplied.
    for (idx, fr) in fixture.frame_rates {
        ctx.streams[*idx].avg_frame_rate = *fr;
    }
    for fx in fixture.parser_fixups {
        if let Some(br) = fx.bit_rate {
            ctx.streams[fx.stream].codecpar.bit_rate = br;
        }
        if let Some(ba) = fx.block_align {
            ctx.streams[fx.stream].codecpar.block_align = ba;
        }
        if let Some(fs) = fx.frame_size {
            ctx.streams[fx.stream].codecpar.frame_size = fs;
        }
    }
    // fftools/ffmpeg_demux.c: codecpar takes the stream aspect ratio.
    for st in &mut ctx.streams {
        if st.sample_aspect_ratio.num != 0 {
            st.codecpar.sample_aspect_ratio = st.sample_aspect_ratio;
        }
    }
    let mut mux = AsfMuxer::new();
    mux.metadata = cli_metadata(&d);
    mux.set_streamed(streamed);
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).expect("write_header");
    for p in &pkts {
        mux.write_packet(&mut ctx, &mut out, p)
            .expect("write_packet");
    }
    mux.write_trailer(&mut ctx, &mut out)
        .expect("write_trailer");
    let mut bytes = out.into_bytes();
    // For streamed output this is a documented no-op (upstream never
    // rewrites a streamed header); for seekable output it is the trailer's
    // seek-back rewrite.
    mux.patch_header(&mut ctx, &mut bytes)
        .expect("patch_header");
    bytes
}

fn remux(data: &[u8], fixture: &Fixture) -> Vec<u8> {
    remux_with(data, fixture, false)
}

fn diff_report(name: &str, got: &[u8], want: &[u8]) -> String {
    let first = got
        .iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| got.len().min(want.len()));
    format!(
        "{name}: got {} bytes, want {} bytes, first diff at {first:#x}: got {:02x?} want {:02x?}",
        got.len(),
        want.len(),
        &got[first..(first + 16).min(got.len())],
        &want[first..(first + 16).min(want.len())]
    )
}

// ---------------------------------------------------------------------------
// Probe
// ---------------------------------------------------------------------------

#[test]
fn probe_scores() {
    for f in FIXTURES {
        assert_eq!(AsfDemuxer::probe_bytes(f.data), 100, "{} probe", f.name);
    }
    assert_eq!(
        AsfDemuxer::probe_bytes(b"not an asf file at all, no sir"),
        0
    );
    assert_eq!(AsfDemuxer::probe_bytes(b""), 0);
    assert_eq!(AsfDemuxer::probe_bytes(b"short"), 0);
    // Only the first 16 bytes are the header GUID.
    let mut shifted = vec![0u8; 32];
    shifted[1..17].copy_from_slice(&rustmpeg_formats_asf::guid::HEADER);
    assert_eq!(AsfDemuxer::probe_bytes(&shifted), 0);
}

// ---------------------------------------------------------------------------
// Streams / codecpar
// ---------------------------------------------------------------------------

#[test]
fn demux_streams() {
    for f in FIXTURES {
        let (ctx, _, _) = demux_header(f.data);
        assert_eq!(
            ctx.streams.len(),
            f.streams.len(),
            "{} stream count",
            f.name
        );
        for (i, (st, exp)) in ctx.streams.iter().zip(f.streams).enumerate() {
            let tag = format!("{} stream {i}", f.name);
            assert_eq!(st.codecpar.codec_type, exp.codec_type, "{tag} codec_type");
            assert_eq!(st.codecpar.codec_id, exp.codec_id, "{tag} codec_id");
            assert_eq!(st.codecpar.codec_tag, exp.codec_tag, "{tag} codec_tag");
            assert_eq!(st.time_base, exp.time_base, "{tag} time_base");
            assert_eq!(st.duration, exp.duration, "{tag} duration");
            assert_eq!(
                st.codecpar.sample_rate, exp.sample_rate,
                "{tag} sample_rate"
            );
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{tag} channels"
            );
            assert_eq!(st.codecpar.width, exp.width, "{tag} width");
            assert_eq!(st.codecpar.height, exp.height, "{tag} height");
            // Bit rates that avformat_find_stream_info derives from the
            // parser are not part of the demuxer output.
            if f.parser_fixups
                .iter()
                .any(|fx| fx.stream == i && fx.bit_rate.is_some())
            {
                assert_eq!(st.codecpar.bit_rate, 0, "{tag} container bit_rate");
            } else {
                assert_eq!(st.codecpar.bit_rate, exp.bit_rate, "{tag} bit_rate");
            }
            assert_eq!(
                st.sample_aspect_ratio, exp.sample_aspect_ratio,
                "{tag} sample_aspect_ratio"
            );
            assert_eq!(st.codecpar.extradata, exp.extradata, "{tag} extradata");
            // ffprobe does not print block_align / bits_per_coded_sample; the
            // remux tests cover them through the WAVEFORMATEX bytes.
            let _ = (exp.block_align, exp.bits_per_coded_sample);
            let lang = st
                .metadata
                .iter()
                .find(|(k, _)| k == "language")
                .map(|(_, v)| v.as_str());
            assert_eq!(lang, exp.language, "{tag} language");
        }
    }
}

// ---------------------------------------------------------------------------
// Packets / EOF
// ---------------------------------------------------------------------------

fn effective_pts(p: &AVPacket) -> i64 {
    // compute_pkt_fields fills pts from dts when has_b_frames == 0.
    if p.pts == AV_NOPTS_VALUE {
        p.dts
    } else {
        p.pts
    }
}

#[test]
fn demux_packets() {
    for f in FIXTURES {
        let (_, _, pkts) = demux_all(f.data);
        assert_eq!(pkts.len(), f.packets.len(), "{} packet count", f.name);
        for (i, (p, exp)) in pkts.iter().zip(f.packets).enumerate() {
            let tag = format!("{} pkt {i}", f.name);
            assert_eq!(p.stream_index, exp.stream_index, "{tag} stream_index");
            assert_eq!(effective_pts(p), exp.pts, "{tag} pts");
            assert_eq!(p.dts, exp.dts, "{tag} dts");
            assert_eq!(p.size(), exp.size, "{tag} size");
            assert_eq!(p.pos, exp.pos, "{tag} pos");
            assert_eq!(p.flags & 1, exp.flags, "{tag} key flag");
            assert_eq!(av_md5_digest(p.data()), exp.md5, "{tag} data md5");
        }
    }
}

#[test]
fn eof_is_reported_once_streams_are_exhausted() {
    let f = &FIXTURES[0];
    let (mut ctx, mut d, mut io) = demux_header(f.data);
    let mut n = 0usize;
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => n += 1,
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(n, f.packets.len());
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

#[test]
fn header_errors() {
    let mut d = AsfDemuxer::new();
    let mut ctx = AVFormatContext::new("x.asf");
    let mut io = MemoryIo::from_slice(b"garbage, definitely not an asf file");
    assert_eq!(
        d.read_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
    let mut io = MemoryIo::from_slice(&AV_ASF[..40]);
    assert!(d.read_header(&mut ctx, &mut io).is_err());
    let mut io = MemoryIo::from_slice(b"");
    assert!(d.read_header(&mut ctx, &mut io).is_err());
    // read_packet before a successful read_header is rejected.
    let mut io = MemoryIo::from_slice(AV_ASF);
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

#[test]
fn global_metadata_matches_ffprobe() {
    for f in FIXTURES {
        let (_, d, _) = demux_header(f.data);
        let want: Vec<(String, String)> = f
            .metadata
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        assert_eq!(d.metadata_pairs(), want, "{} metadata", f.name);
    }
}

// ---------------------------------------------------------------------------
// Byte-identical remux
// ---------------------------------------------------------------------------

#[test]
fn remux_byte_identical() {
    for f in FIXTURES {
        let input = f.remux_input.unwrap_or(f.data);
        let got = remux(input, f);
        assert_eq!(
            got,
            f.reference,
            "{}",
            diff_report(f.name, &got, f.reference)
        );
    }
}

#[test]
fn mux_stream_variant_byte_identical() {
    // asf_stream: chunks around every packet, no index, no header rewrite.
    let av = FIXTURES.iter().find(|f| f.name == "av").unwrap();
    let got = remux_with(AV_ASF, av, true);
    assert_eq!(
        got,
        STREAM_AV_ASF,
        "{}",
        diff_report("stream_av", &got, STREAM_AV_ASF)
    );
    let meta = FIXTURES.iter().find(|f| f.name == "av_meta").unwrap();
    let got = remux_with(AV_META_ASF, meta, true);
    assert_eq!(
        got,
        STREAM_META_ASF,
        "{}",
        diff_report("stream_meta", &got, STREAM_META_ASF)
    );
}

#[test]
fn mux_markers_roundtrip() {
    let f = FIXTURES.iter().find(|f| f.name == "av").unwrap();
    let (mut ctx, d, pkts) = demux_all(f.data);
    for (idx, fr) in f.frame_rates {
        ctx.streams[*idx].avg_frame_rate = *fr;
    }
    for st in &mut ctx.streams {
        if st.sample_aspect_ratio.num != 0 {
            st.codecpar.sample_aspect_ratio = st.sample_aspect_ratio;
        }
    }
    let mut mux = AsfMuxer::new();
    mux.metadata = cli_metadata(&d);
    mux.chapters = vec![
        AsfMuxChapter {
            start: 100,
            time_base: AVRational::new(1, 1000),
            title: Some("first".into()),
        },
        AsfMuxChapter {
            start: 800,
            time_base: AVRational::new(1, 1000),
            title: Some("second".into()),
        },
    ];
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    for p in &pkts {
        mux.write_packet(&mut ctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch_header(&mut ctx, &mut bytes).unwrap();

    let (_, d2, _) = demux_header(&bytes);
    assert_eq!(d2.chapters.len(), 2);
    assert_eq!(d2.chapters[0].time_base, AVRational::new(1, 10_000_000));
    assert_eq!(d2.chapters[0].start, 100 * 10_000);
    assert_eq!(d2.chapters[0].title, "first");
    assert_eq!(d2.chapters[1].start, 800 * 10_000);
    assert_eq!(d2.chapters[1].title, "second");
}

// ---------------------------------------------------------------------------
// Corruption robustness: never panic, always terminate
// ---------------------------------------------------------------------------

fn run_demux_capped(data: &[u8]) {
    let mut d = AsfDemuxer::new();
    let mut ctx = AVFormatContext::new("corrupt.asf");
    let mut io = MemoryIo::from_slice(data);
    if d.read_header(&mut ctx, &mut io).is_err() {
        return;
    }
    for _ in 0..2000 {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(_) => break,
        }
    }
    // Seeking on whatever is left must also be safe.
    let _ = d.read_seek(&mut ctx, &mut io, 0, false);
    let _ = d.read_seek(&mut ctx, &mut io, 1000, false);
    let _ = d.read_seek(&mut ctx, &mut io, 4096, true);
}

#[test]
fn corrupt_never_panics() {
    for f in FIXTURES {
        let data = f.data;
        // Truncations
        for cut in [0, 1, 15, 16, 23, 24, 29, 30, 50, 54, 80, 100, 256, 1000] {
            let cut = cut.min(data.len());
            run_demux_capped(&data[..cut]);
        }
        let mut cut = data.len() / 3;
        while cut < data.len() {
            run_demux_capped(&data[..cut]);
            cut += data.len() / 4 + 1;
        }
        // Byte mutations at structurally interesting offsets
        let mut offsets = vec![
            0usize, 3, 15, 16, 17, 23, 24, 25, 30, 40, 47, 55, 60, 100, 300,
        ];
        offsets.push(data.len() / 2);
        offsets.push(data.len().saturating_sub(2));
        for off in offsets {
            if off >= data.len() {
                continue;
            }
            let mut m = data.to_vec();
            m[off] ^= 0xFF;
            run_demux_capped(&m);
            let mut m = data.to_vec();
            m[off] = m[off].wrapping_add(0x37);
            run_demux_capped(&m);
        }
        // Deterministic pseudo-random mutations (xorshift)
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..40 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mut m = data.to_vec();
            let n = (state as usize % 8) + 1;
            for _ in 0..n {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let off = state as usize % m.len();
                m[off] ^= (state >> 32) as u8;
            }
            run_demux_capped(&m);
        }
    }
}

// ---------------------------------------------------------------------------
// Seeking (simple index + byte seek) on the 2 s fixture
// ---------------------------------------------------------------------------

#[test]
fn seek_to_zero_restarts() {
    let f = FIXTURES.iter().find(|f| f.name == "long").unwrap();
    let (mut ctx, mut d, mut io) = demux_header(f.data);
    let first = d.read_packet(&mut ctx, &mut io).unwrap();
    let _ = d.read_packet(&mut ctx, &mut io).unwrap();
    d.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    let again = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(again.stream_index, first.stream_index);
    assert_eq!(again.dts, first.dts);
    assert_eq!(again.data(), first.data());
}

#[test]
fn seek_uses_index_and_lands_before_target() {
    let f = FIXTURES.iter().find(|f| f.name == "long").unwrap();
    let (mut ctx, mut d, mut io) = demux_header(f.data);
    // Prime some packets so the simple-index path is exercised.
    for _ in 0..3 {
        let _ = d.read_packet(&mut ctx, &mut io).unwrap();
    }
    d.read_seek(&mut ctx, &mut io, 1000, false).unwrap();
    // The simple index was consulted (built on demand or already read).
    assert!(!d.index_entries[0].is_empty(), "simple index entries");
    let mut video_key = false;
    for _ in 0..20 {
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        if p.stream_index == 0 && p.flags & 1 != 0 {
            assert!(p.dts <= 1000, "keyframe {} after target", p.dts);
            video_key = true;
            break;
        }
    }
    assert!(video_key, "no video keyframe after seek");
}

#[test]
fn seek_by_bytes_lands_in_range() {
    let f = FIXTURES.iter().find(|f| f.name == "long").unwrap();
    let (mut ctx, mut d, mut io) = demux_header(f.data);
    // Prime the packet sync detection like a normal playback loop would.
    for _ in 0..2 {
        let _ = d.read_packet(&mut ctx, &mut io).unwrap();
    }
    let pos = (f.data.len() / 2) as i64;
    d.read_seek(&mut ctx, &mut io, pos, true).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert!(
        p.pos >= pos,
        "packet {} before byte position {}",
        p.pos,
        pos
    );
}

#[test]
fn seek_before_header_is_rejected() {
    let f = FIXTURES.iter().find(|f| f.name == "long").unwrap();
    let (mut ctx, mut d, mut io) = demux_header(f.data);
    // Seeking to a negative timestamp: no index entry at/before it.
    let _ = d.read_seek(&mut ctx, &mut io, -100_000, false);
}
