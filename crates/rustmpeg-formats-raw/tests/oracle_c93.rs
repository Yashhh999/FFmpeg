//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! Interplay C93 demuxer ported from release/9.1 (`libavformat/c93.c`,
//! `ff_c93_demuxer`), including its embedded VOC packet parsing
//! (`libavformat/voc_packet.c`).
//!
//! Fixture bytes are embedded as hex under `tests/c93/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output (`ffprobe -f c93
//! -show_format -show_streams -show_packets`) captured by
//! `gen_fixtures.py`. C93 has no muxer in FFmpeg 9.1.
//!
//! Demuxer-owned stream fields are checked against the reference (and the
//! frame count against the block table). `codecpar.bits_per_coded_sample` /
//! `bit_rate` and packet durations are filled by avformat_find_stream_info /
//! demux.c, not by the demuxer, so the port must leave them at the demuxer
//! values (0) - the reference values are documented in the ffprobe output.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_C93, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_U8, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::C93Demuxer;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, pkt_flag};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "c93_video",
        input: "tests/c93/c93_video.c93.hex",
        reference: "tests/c93/c93_video.c93.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "c93_audio",
        input: "tests/c93/c93_audio.c93.hex",
        reference: "tests/c93/c93_audio.c93.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "c93_audio_small",
        input: "tests/c93/c93_audio_small.c93.hex",
        reference: "tests/c93/c93_audio_small.c93.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "c93_pal_two",
        input: "tests/c93/c93_pal_two.c93.hex",
        reference: "tests/c93/c93_pal_two.c93.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "c93_voc_eof",
        input: "tests/c93/c93_voc_eof.c93.hex",
        reference: "tests/c93/c93_voc_eof.c93.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "c93_bad_probe",
        input: "tests/c93/c93_bad_probe.c93.hex",
        reference: "tests/c93/c93_bad_probe.c93.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "c93_short",
        input: "tests/c93/c93_short.c93.hex",
        reference: "tests/c93/c93_short.c93.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: Some(AVERROR_EOF),
    },
    Fixture {
        name: "c93_bad_pal",
        input: "tests/c93/c93_bad_pal.c93.hex",
        reference: "tests/c93/c93_bad_pal.c93.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: Some(AVERROR_INVALIDDATA),
    },
    Fixture {
        name: "c93_bad_frames",
        input: "tests/c93/c93_bad_frames.c93.hex",
        reference: "tests/c93/c93_bad_frames.c93.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
    },
];

/// Sum of the 512 `frames` bytes in the block table.
fn frame_count(data: &[u8]) -> i64 {
    (0..512)
        .map(|i| i64::from(data.get(i * 4 + 3).copied().unwrap_or(0)))
        .sum()
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn codec_id_for_name(name: &str) -> i32 {
    match name {
        "c93" => AV_CODEC_ID_C93,
        "pcm_u8" => AV_CODEC_ID_PCM_U8,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped oracle codec name {other}"),
    }
}

#[test]
fn oracle_c93_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = C93Demuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "c93", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Interplay C93", "{}: long name", f.name);
        assert_eq!(
            ctx.format_name,
            r.format_field("format_name").unwrap_or("c93"),
            "{}: ref format name",
            f.name
        );

        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(
                p.time_base,
                ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt {idx} tb",
                f.name
            );

            if p.stream_index == 0 {
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
                assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
                // First byte: HAS_PALETTE | FIRST_FRAME flags.
                let has_pal = p.data()[0] & 1 != 0;
                assert_eq!(
                    p.data()[0] & 2 != 0,
                    idx == 0,
                    "{}: pkt {idx} first-frame flag",
                    f.name
                );
                let body = &p.data()[1..];
                let video_len = if has_pal { body.len() - 768 } else { body.len() };
                let video = &body[..video_len];
                if !video.is_empty() {
                    let off = find(&data, video).unwrap_or_else(|| {
                        panic!("{}: pkt {idx} video bytes not in file", f.name)
                    });
                    let stored_len = u16::from_le_bytes([data[off - 2], data[off - 1]]);
                    assert_eq!(stored_len as usize, video_len, "{}: pkt {idx} video len", f.name);
                    let pal_len =
                        u16::from_le_bytes([data[off + video_len], data[off + video_len + 1]]);
                    if has_pal {
                        assert_eq!(pal_len, 768, "{}: pkt {idx} pal len", f.name);
                        assert_eq!(
                            &body[video_len..],
                            &data[off + video_len + 2..off + video_len + 2 + 768],
                            "{}: pkt {idx} palette",
                            f.name
                        );
                    } else {
                        assert_eq!(pal_len, 0, "{}: pkt {idx} no palette", f.name);
                    }
                }
            } else {
                assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
                assert_eq!(p.dts, rp.dts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} dts", f.name);
                let pos = rp.pos.unwrap() as usize;
                assert_eq!(
                    p.data(),
                    &data[pos..pos + p.size()],
                    "{}: pkt {idx} audio payload",
                    f.name
                );
            }
        }

        // Streams (the audio stream is created lazily while reading packets).
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        let v = &ctx.streams[0];
        assert_eq!(v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: video type", f.name);
        assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_C93, "{}: video codec", f.name);
        assert_eq!(v.codecpar.width, 320, "{}: width", f.name);
        assert_eq!(v.codecpar.height, 192, "{}: height", f.name);
        assert_eq!(v.sample_aspect_ratio, AVRational::new(5, 6), "{}: sar", f.name);
        assert_eq!(v.time_base, AVRational::new(2, 25), "{}: tb", f.name);
        assert_eq!(v.time_base, r.time_base(0), "{}: ref tb", f.name);
        assert_eq!(v.start_time, 0, "{}: start", f.name);
        assert_eq!(v.nb_frames, frame_count(&data), "{}: nb_frames", f.name);
        assert_eq!(v.duration, frame_count(&data), "{}: duration", f.name);
        assert_eq!(
            r.stream_field(0, "sample_aspect_ratio").unwrap(),
            "5:6",
            "{}: ref sar",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "width").unwrap(),
            "320",
            "{}: ref width",
            f.name
        );

        if ctx.streams.len() > 1 {
            let a = &ctx.streams[1];
            let name = r.stream_field(1, "codec_name").unwrap();
            assert_eq!(a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: audio type", f.name);
            assert_eq!(
                a.codecpar.codec_id,
                codec_id_for_name(name),
                "{}: audio codec",
                f.name
            );
            assert_eq!(
                a.codecpar.sample_rate.to_string(),
                r.stream_field(1, "sample_rate").unwrap(),
                "{}: audio rate",
                f.name
            );
            assert_eq!(
                a.codecpar.ch_layout.nb_channels.to_string(),
                r.stream_field(1, "channels").unwrap(),
                "{}: audio channels",
                f.name
            );
            assert_eq!(a.time_base, r.time_base(1), "{}: audio tb", f.name);
            assert_eq!(a.codecpar.codec_tag, 0, "{}: audio tag", f.name);
            // Demuxer values; find_stream_info fills the ffprobe ones later.
            assert_eq!(a.codecpar.bits_per_coded_sample, 0, "{}: audio bits", f.name);
            assert_eq!(a.codecpar.bit_rate, 0, "{}: audio bit rate", f.name);
        }

        if let Some(end) = f.end {
            let err = demux
                .read_packet(&mut ctx, &mut io)
                .err()
                .unwrap_or_else(|| panic!("{}: expected end error {end}", f.name));
            assert_eq!(err, end, "{}: end error", f.name);
        }
    }
}

#[test]
fn c93_probe_heuristics() {
    let mut hdr = vec![0u8; 16];
    hdr[0..2].copy_from_slice(&1u16.to_le_bytes());
    hdr[2] = 1;
    hdr[3] = 1;
    hdr[4..6].copy_from_slice(&2u16.to_le_bytes());
    hdr[6] = 1;
    hdr[7] = 1;
    hdr[8..10].copy_from_slice(&3u16.to_le_bytes());
    hdr[10] = 1;
    hdr[11] = 1;
    hdr[12..14].copy_from_slice(&4u16.to_le_bytes());
    hdr[14] = 1;
    hdr[15] = 1;
    assert_eq!(C93Demuxer::new().probe(&hdr), 100);

    let mut bad = hdr.clone();
    bad[4..6].copy_from_slice(&9u16.to_le_bytes());
    assert_eq!(C93Demuxer::new().probe(&bad), 0);

    let mut bad = hdr.clone();
    bad[2] = 0;
    assert_eq!(C93Demuxer::new().probe(&bad), 0);

    assert_eq!(C93Demuxer::new().probe(&hdr[..15]), 0);
}
