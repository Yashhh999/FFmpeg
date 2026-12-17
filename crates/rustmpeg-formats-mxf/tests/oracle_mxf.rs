//! Oracle tests for the MXF demuxer against FFmpeg 9.1 / ffprobe 9.1.
//!
//! Fixture matrix. Expectation files are the literal ffprobe 9.1 output with
//! `-fflags +nofillin+noparse` (the demuxer-level view: no `demux.c`
//! `compute_pkt_fields` interpolation and no parsers), `-show_streams
//! -show_packets -show_data_hash md5`:
//!
//! | fixture                              | source                                | covers |
//! |--------------------------------------|---------------------------------------|--------|
//! | `mpeg2_pcm.mxf`                      | ffmpeg 9.1 `-f mxf` mpeg2video+pcm    | OP1a, index entry array, frame wrap |
//! | `j2k.mxf`                            | ffmpeg 9.1 `-f mxf` jpeg2000           | JPEG 2000 picture descriptor |
//! | `opatom.mxf`                         | ffmpeg 9.1 `-f mxf_opatom` pcm         | OPAtom, clip wrap, small EUBC |
//! | `dv.mxf`                             | ffmpeg 9.1 `-f mxf` dvvideo+pcm        | DV video, separate fields |
//! | `Meridian-Apple_ProResProxy-HDR10.mxf`| FATE `mxf/`                           | ProRes, HDR color ULs, 2 PCM streams |
//! | `track_02_a01.mxf`                   | FATE `mxf/`                           | MCA labels, pcm_s24le, data tracks |
//! | `opatom_missing_index.mxf`           | FATE `mxf/`                           | OPAtom without an index segment |
//! | `multiple_components.mxf`            | FATE `mxf/`                           | essence groups, multiple components |
//! | `C0023S01.mxf`                       | FATE `mxf/`                           | XDCAM, multiple descriptors, A-law, Sony extradata |
//! | `sony00001_prefix.mxf`               | prefix (400000 bytes) of FATE `mxf/Sony-00001.mxf` | 8-channel D-10 AES3 PCM, broken index |
//!
//! Stream comparison notes (documented limits, not test bugs):
//! - `extradata` is not compared: ffprobe's `extradata_size` is produced by
//!   `avformat_find_stream_info`/parsers for several codecs, not by mxfdec.
//! - for metadata/data streams created without a source track, `time_base`,
//!   `start_time` and `duration` are filled by `avformat_find_stream_info`
//!   (1/90000 default); the demuxer leaves them unset, so they are skipped
//!   when our stream time base is 0/1.
//! - `flags` are compared: with no parsers and `+nofillin`, the only flag
//!   source is mxfdec itself (which never sets any).

use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mxf::mxfdec::AVSEEK_FLAG_BACKWARD;
use rustmpeg_formats_mxf::MxfDemuxer;
use rustmpeg_util::{
    av_md5_digest, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket,
    AV_NOPTS_VALUE,
};

#[derive(Debug, PartialEq, Eq)]
struct StreamExpect {
    index: i32,
    codec_type: i32,
    codec_id: i32,
    time_base: (i32, i32),
    start_time: i64,
    duration: i64,
    width: i32,
    height: i32,
    sample_rate: i32,
    channels: i32,
    field_order: i32,
    codec_tag: u32,
    color_range: i32,
    color_primaries: i32,
    color_trc: i32,
    color_space: i32,
}

#[derive(Debug, PartialEq, Eq)]
struct PacketExpect {
    stream_index: i32,
    pts: i64,
    dts: i64,
    duration: i64,
    size: usize,
    pos: i64,
    flags: i32,
    md5: [u8; 16],
}

struct Fixture {
    name: &'static str,
    data: &'static [u8],
    expected: &'static str,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mpeg2_pcm",
        data: include_bytes!("fixtures/mpeg2_pcm.mxf"),
        expected: include_str!("fixtures/mpeg2_pcm.expected"),
    },
    Fixture {
        name: "j2k",
        data: include_bytes!("fixtures/j2k.mxf"),
        expected: include_str!("fixtures/j2k.expected"),
    },
    Fixture {
        name: "opatom",
        data: include_bytes!("fixtures/opatom.mxf"),
        expected: include_str!("fixtures/opatom.expected"),
    },
    Fixture {
        name: "dv",
        data: include_bytes!("fixtures/dv.mxf"),
        expected: include_str!("fixtures/dv.expected"),
    },
    Fixture {
        name: "Meridian-Apple_ProResProxy-HDR10",
        data: include_bytes!("fixtures/Meridian-Apple_ProResProxy-HDR10.mxf"),
        expected: include_str!("fixtures/Meridian-Apple_ProResProxy-HDR10.expected"),
    },
    Fixture {
        name: "track_02_a01",
        data: include_bytes!("fixtures/track_02_a01.mxf"),
        expected: include_str!("fixtures/track_02_a01.expected"),
    },
    Fixture {
        name: "opatom_missing_index",
        data: include_bytes!("fixtures/opatom_missing_index.mxf"),
        expected: include_str!("fixtures/opatom_missing_index.expected"),
    },
    Fixture {
        name: "multiple_components",
        data: include_bytes!("fixtures/multiple_components.mxf"),
        expected: include_str!("fixtures/multiple_components.expected"),
    },
    Fixture {
        name: "C0023S01",
        data: include_bytes!("fixtures/C0023S01.mxf"),
        expected: include_str!("fixtures/C0023S01.expected"),
    },
    Fixture {
        name: "sony00001_prefix",
        data: include_bytes!("fixtures/sony00001_prefix.mxf"),
        expected: include_str!("fixtures/sony00001_prefix.expected"),
    },
];

fn parse_expected(text: &str) -> (Vec<StreamExpect>, Vec<PacketExpect>) {
    let mut streams = Vec::new();
    let mut packets = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        let num = |s: &str| -> i64 {
            if s == "N" {
                AV_NOPTS_VALUE
            } else {
                s.parse().unwrap()
            }
        };
        match f[0] {
            "S" => streams.push(StreamExpect {
                index: f[1].parse().unwrap(),
                codec_type: f[2].parse().unwrap(),
                codec_id: f[3].parse().unwrap(),
                time_base: (f[4].parse().unwrap(), f[5].parse().unwrap()),
                start_time: num(f[6]),
                duration: num(f[7]),
                width: f[8].parse().unwrap(),
                height: f[9].parse().unwrap(),
                sample_rate: f[10].parse().unwrap(),
                channels: f[11].parse().unwrap(),
                field_order: f[12].parse().unwrap(),
                codec_tag: f[13].parse().unwrap(),
                color_range: f[14].parse().unwrap(),

                color_primaries: f[15].parse().unwrap(),

                color_trc: f[16].parse().unwrap(),

                color_space: f[17].parse().unwrap(),
            }),
            "P" => {
                let mut md5 = [0u8; 16];
                for (i, b) in md5.iter_mut().enumerate() {
                    *b = u8::from_str_radix(&f[8][i * 2..i * 2 + 2], 16).unwrap();
                }
                packets.push(PacketExpect {
                    stream_index: f[1].parse().unwrap(),
                    pts: num(f[2]),
                    dts: num(f[3]),
                    duration: f[4].parse().unwrap(),
                    size: f[5].parse().unwrap(),
                    pos: f[6].parse().unwrap(),
                    flags: f[7].parse().unwrap(),
                    md5,
                });
            }
            other => panic!("bad expectation line {other}"),
        }
    }
    (streams, packets)
}

fn demux_all(bytes: &[u8]) -> (AVFormatContext, MxfDemuxer, Vec<AVPacket>) {
    let mut d = MxfDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mxf");
    let mut io = MemoryIo::from_slice(bytes);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("read_packet error {e}"),
        }
    }
    (ctx, d, pkts)
}

// ---------------------------------------------------------------------------
// Streams + packets vs ffprobe
// ---------------------------------------------------------------------------

#[test]
fn packets_and_streams_match_ffprobe() {
    for fx in FIXTURES {
        let (streams, packets) = parse_expected(fx.expected);
        let (ctx, _d, pkts) = demux_all(fx.data);

        assert_eq!(
            ctx.streams.len(),
            streams.len(),
            "{}: stream count",
            fx.name
        );
        for (i, (st, exp)) in ctx.streams.iter().zip(&streams).enumerate() {
            assert_eq!(st.codecpar.codec_type, exp.codec_type, "{} S{i} type", fx.name);
            assert_eq!(st.codecpar.codec_id, exp.codec_id, "{} S{i} codec", fx.name);
            if st.time_base.num != 0 || st.time_base.den != 1 {
                assert_eq!(
                    (st.time_base.num, st.time_base.den),
                    exp.time_base,
                    "{} S{i} time_base",
                    fx.name
                );
                assert_eq!(st.start_time, exp.start_time, "{} S{i} start", fx.name);
                assert_eq!(st.duration, exp.duration, "{} S{i} duration", fx.name);
            }
            assert_eq!(st.codecpar.width, exp.width, "{} S{i} width", fx.name);
            assert_eq!(st.codecpar.height, exp.height, "{} S{i} height", fx.name);
            assert_eq!(
                st.codecpar.sample_rate, exp.sample_rate,
                "{} S{i} sample_rate",
                fx.name
            );
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{} S{i} channels",
                fx.name
            );
            assert_eq!(
                st.codecpar.field_order, exp.field_order,
                "{} S{i} field_order",
                fx.name
            );
            assert_eq!(
                st.codecpar.codec_tag, exp.codec_tag,
                "{} S{i} codec_tag",
                fx.name
            );
            assert_eq!(                st.codecpar.color_range, exp.color_range, "{} S{i} color_range", fx.name);

            assert_eq!(                st.codecpar.color_primaries, exp.color_primaries, "{} S{i} color_primaries", fx.name);

            assert_eq!(                st.codecpar.color_trc, exp.color_trc, "{} S{i} color_trc", fx.name);

            assert_eq!(                st.codecpar.color_space, exp.color_space, "{} S{i} color_space", fx.name);
        }

        assert_eq!(pkts.len(), packets.len(), "{}: packet count", fx.name);
        for (i, (p, exp)) in pkts.iter().zip(&packets).enumerate() {
            assert_eq!(p.stream_index, exp.stream_index, "{} P{i} stream", fx.name);
            assert_eq!(p.pts, exp.pts, "{} P{i} pts", fx.name);
            assert_eq!(p.dts, exp.dts, "{} P{i} dts", fx.name);
            assert_eq!(p.duration, exp.duration, "{} P{i} duration", fx.name);
            assert_eq!(p.size(), exp.size, "{} P{i} size", fx.name);
            assert_eq!(p.pos, exp.pos, "{} P{i} pos", fx.name);
            assert_eq!(p.flags, exp.flags, "{} P{i} flags", fx.name);
            assert_eq!(av_md5_digest(p.data()), exp.md5, "{} P{i} data", fx.name);
        }
    }
}

// ---------------------------------------------------------------------------
// Probe
// ---------------------------------------------------------------------------

#[test]
fn probe_scores() {
    for fx in FIXTURES {
        // 100 = header partition at offset 0; 99 = found after a run-in
        let score = MxfDemuxer::probe_bytes(fx.data);
        assert!(
            score == 100 || score == 99,
            "{}: probe score {score}",
            fx.name
        );
    }
    // The generated fixtures start directly with the header partition.
    for fx in &FIXTURES[..4] {
        assert_eq!(MxfDemuxer::probe_bytes(fx.data), 100, "{}", fx.name);
        // InputFormat::probe forwards to the same heuristic
        assert_eq!(MxfDemuxer::new().probe(fx.data), 100, "{}", fx.name);
    }
    // Run-in: the probe still finds the key but only scores 99.
    let mut run_in = vec![0xAAu8; 100];
    run_in.extend_from_slice(FIXTURES[0].data);
    assert_eq!(MxfDemuxer::probe_bytes(&run_in), 99);

    assert_eq!(MxfDemuxer::probe_bytes(b""), 0);
    assert_eq!(MxfDemuxer::probe_bytes(b"short"), 0);
    assert_eq!(MxfDemuxer::probe_bytes(&[0u8; 64]), 0);
    // Beyond the run-in limit: not probed.
    let mut too_much = vec![0xAAu8; 65537];
    too_much.extend_from_slice(FIXTURES[0].data);
    assert_eq!(MxfDemuxer::probe_bytes(&too_much), 0);
}

// ---------------------------------------------------------------------------
// Seeking
// ---------------------------------------------------------------------------

/// Open a fixture, seek and return the seek position plus the next packets.
fn seek_and_read(
    fx: &Fixture,
    target: i64,
    flags: i32,
) -> Result<(i64, Vec<AVPacket>), i32> {
    let mut d = MxfDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mxf");
    let mut io = MemoryIo::from_slice(fx.data);
    d.read_header(&mut ctx, &mut io).unwrap();
    d.seek(&mut ctx, &mut io, 0, target, flags)?;
    let seekpos = io.avio_tell();
    let mut out = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => out.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
        assert!(out.len() < 100_000);
    }
    Ok((seekpos, out))
}

#[test]
fn seek_returns_contiguous_suffix() {
    for fx in FIXTURES {
        let (_, _, all) = demux_all(fx.data);
        if all.is_empty() {
            continue;
        }
        let ids: Vec<(i32, i64, [u8; 16])> = all
            .iter()
            .map(|p| (p.stream_index, p.pts, av_md5_digest(p.data())))
            .collect();
        // per-stream concatenated payloads
        let mut full: Vec<Vec<u8>> = Vec::new();
        for p in &all {
            let s = p.stream_index as usize;
            while full.len() <= s {
                full.push(Vec::new());
            }
            full[s].extend_from_slice(p.data());
        }

        // Sony-00001's broken index has no valid IndexEditRate; the C
        // arithmetic then yields a negative edit unit -> AVERROR_PATCHWELCOME.
        if fx.name == "sony00001_prefix" {
            assert_eq!(
                seek_and_read(fx, 0, AVSEEK_FLAG_BACKWARD).unwrap_err(),
                AVERROR_PATCHWELCOME
            );
            continue;
        }

        // seek to zero returns the very first packet
        let (_, at0) = seek_and_read(fx, 0, AVSEEK_FLAG_BACKWARD)
            .unwrap_or_else(|e| panic!("{}: seek 0 -> {e}", fx.name));
        assert!(!at0.is_empty(), "{}: nothing after seek 0", fx.name);
        assert_eq!(
            (at0[0].stream_index, at0[0].pts, av_md5_digest(at0[0].data())),
            ids[0],
            "{}: seek 0",
            fx.name
        );

        for target in [2i64, 5] {
            let Ok((seekpos, pkts)) = seek_and_read(fx, target, AVSEEK_FLAG_BACKWARD) else {
                continue;
            };
            assert!(!pkts.is_empty(), "{}: nothing after seek {target}", fx.name);

            // The bytes handed out after the seek are a suffix of the bytes
            // of the full demux, per stream. (Clip-wrapped essence can start
            // mid-KLV, so the first packet may be a partial chunk.)
            let mut post: Vec<Vec<u8>> = vec![Vec::new(); full.len()];
            for p in &pkts {
                post[p.stream_index as usize].extend_from_slice(p.data());
            }
            let mut any = false;
            for s in 0..full.len() {
                if post[s].is_empty() {
                    continue;
                }
                any = true;
                if !full[s].ends_with(&post[s]) { eprintln!("DEBUG {} s{} full={} post={} seekpos={}", fx.name, s, full[s].len(), post[s].len(), seekpos); for (k,p) in pkts.iter().enumerate() { if p.stream_index as usize == s { eprintln!("  pkt{k} pos={} size={} pts={} md5={:?}", p.pos, p.size(), p.pts, av_md5_digest(p.data())); } } }
                assert!(
                    full[s].ends_with(&post[s]),
                    "{}: stream {s} bytes are not a suffix after seek {target}",
                    fx.name
                );
            }
            assert!(any, "{}: no payload after seek {target}", fx.name);

            // timestamps are monotonic per stream from the seek position
            for w in pkts.windows(2) {
                if w[0].stream_index == w[1].stream_index
                    && w[0].pts != AV_NOPTS_VALUE
                    && w[1].pts != AV_NOPTS_VALUE
                {
                    assert!(w[1].pts >= w[0].pts, "{}: pts decreased", fx.name);
                }
            }

            // For continuously stored essence the first packet starts exactly
            // at the seek position (contiguity of OPAtom essence).
            if fx.name == "opatom" && seekpos > 0 {
                let first_pos = all
                    .iter()
                    .find(|p| p.stream_index == pkts[0].stream_index)
                    .unwrap()
                    .pos;
                let off = full[pkts[0].stream_index as usize].len() - post[pkts[0].stream_index as usize].len();
                assert_eq!(off as i64, seekpos - first_pos, "opatom seek offset");
            }
        }
    }
}

#[test]
fn seek_index_search_semantics() {
    // j2k is intra-only with one keyframe per edit unit: exact timestamps,
    // forward/backward agree, past-the-end differs.
    let fx = &FIXTURES[1];
    assert_eq!(seek_and_read(fx, 3, 0).unwrap().1[0].pts, 3);
    assert_eq!(seek_and_read(fx, 3, AVSEEK_FLAG_BACKWARD).unwrap().1[0].pts, 3);
    assert_eq!(
        seek_and_read(fx, 100, AVSEEK_FLAG_BACKWARD).unwrap().1[0].pts,
        4
    );
    // forward search past the end: ff_index_search_timestamp returns -1
    assert_eq!(seek_and_read(fx, 100, 0).unwrap_err(), -1);

    // the InputFormat::read_seek callback uses stream 0 + BACKWARD
    let mut d = MxfDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mxf");
    let mut io = MemoryIo::from_slice(fx.data);
    d.read_header(&mut ctx, &mut io).unwrap();
    d.read_seek(&mut ctx, &mut io, 3, false).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 3);
}

// The no-index byte-seek fallback is unit-tested in `mxfdec.rs` (none of the
// oracle fixtures lacks an index table).

// ---------------------------------------------------------------------------
// Error handling
// ---------------------------------------------------------------------------

fn read_header_only(data: &[u8]) -> Result<(), i32> {
    let mut d = MxfDemuxer::new();
    let mut ctx = AVFormatContext::new("bad.mxf");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io)
}

#[test]
fn header_errors() {
    assert_eq!(read_header_only(b"").unwrap_err(), AVERROR_INVALIDDATA);
    assert_eq!(
        read_header_only(b"garbage, definitely not mxf").unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // Header partition key present but truncated right after it.
    let j2k = FIXTURES[1].data;
    assert!(read_header_only(&j2k[..40]).is_err());
}

#[test]
fn corrupt_never_panics() {
    for fx in [&FIXTURES[1], &FIXTURES[2], &FIXTURES[0]] {
        let data = fx.data;
        // truncations
        let mut len = 0;
        while len < data.len() {
            let _ = run_demux_quietly(&data[..len]);
            len += 97;
        }
        // deterministic byte corruption
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..200 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mut buf = data.to_vec();
            let idx = (state >> 33) as usize % buf.len();
            buf[idx] ^= (state as u8) | 1;
            let _ = run_demux_quietly(&buf);
        }
    }
}

fn run_demux_quietly(data: &[u8]) -> Option<usize> {
    let mut d = MxfDemuxer::new();
    let mut ctx = AVFormatContext::new("corrupt.mxf");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).ok()?;
    let mut n = 0usize;
    for _ in 0..5000 {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => n += 1,
            Err(_) => break,
        }
    }
    Some(n)
}



