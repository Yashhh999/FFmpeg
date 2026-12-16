//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build).
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time with, e.g.:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" \
//!        -c:a pcm_s16be -f au mono16.au
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" \
//!        -c:a pcm_s24be -ac 2 -f au stereo24.au
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" \
//!        -c:a pcm_alaw -metadata title=Hello -metadata artist=Me -f au alaw_meta.au
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.2" \
//!        -c:a pcm_s16be -f au long.au
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" \
//!        -c:a pcm_s32le -metadata comment="hello comment" -f sox comment.sox
//! ```
//!
//! The expected codecpar/packet values below are the ffprobe 9.1 output for
//! those files. At dev time `ffmpeg -i fixture -c copy -f au out.au` (and
//! `-f sox`) reproduced every fixture byte-for-byte, so the mux assertions
//! compare our output against the embedded oracle bytes directly.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_au::{AuDemuxer, AuMuxer, SoxDemuxer, SoxMuxer};
use rustmpeg_util::{AVPacket, AVRational, AVERROR_EOF, AV_NOPTS_VALUE};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Au,
    Sox,
}

/// (size, pts, duration, pos)
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    kind: Kind,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    bits: i32,
    block_align: i32,
    bit_rate: i64,
    start_time: i64,
    duration: i64,
    metadata: &'static [(&'static str, &'static str)],
    packets: &'static [Pkt],
}

const AU_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono16.au",
        hex: "tests/fixtures/mono16.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 3,
        sample_rate: 8000,
        channels: 1,
        bits: 16,
        block_align: 2,
        bit_rate: 128_000,
        start_time: 0,
        duration: 400,
        metadata: &[],
        packets: &[(800, 0, 400, 32)],
    },
    Fixture {
        name: "stereo24.au",
        hex: "tests/fixtures/stereo24.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_PCM_S24BE,
        codec_tag: 4,
        sample_rate: 8000,
        channels: 2,
        bits: 24,
        block_align: 6,
        bit_rate: 384_000,
        start_time: 0,
        duration: 400,
        metadata: &[],
        packets: &[(2400, 0, 400, 32)],
    },
    Fixture {
        name: "f32be.au",
        hex: "tests/fixtures/f32be.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_PCM_F32BE,
        codec_tag: 6,
        sample_rate: 8000,
        channels: 1,
        bits: 32,
        block_align: 4,
        bit_rate: 256_000,
        start_time: 0,
        duration: 400,
        metadata: &[],
        packets: &[(1600, 0, 400, 32)],
    },
    Fixture {
        name: "mulaw.au",
        hex: "tests/fixtures/mulaw.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_PCM_MULAW,
        codec_tag: 1,
        sample_rate: 8000,
        channels: 1,
        bits: 8,
        block_align: 1,
        bit_rate: 64000,
        start_time: 0,
        duration: 400,
        metadata: &[],
        packets: &[(400, 0, 400, 32)],
    },
    Fixture {
        name: "alaw_meta.au",
        hex: "tests/fixtures/alaw_meta.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_PCM_ALAW,
        codec_tag: 27,
        sample_rate: 8000,
        channels: 1,
        bits: 8,
        block_align: 1,
        bit_rate: 64000,
        start_time: 0,
        duration: 400,
        metadata: &[("title", "Hello"), ("artist", "Me")],
        packets: &[(400, 0, 400, 48)],
    },
    Fixture {
        name: "meta.au",
        hex: "tests/fixtures/meta.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 3,
        sample_rate: 8000,
        channels: 1,
        bits: 16,
        block_align: 2,
        bit_rate: 128_000,
        start_time: 0,
        duration: 400,
        metadata: &[("title", "Hello"), ("artist", "Me")],
        packets: &[(800, 0, 400, 48)],
    },
    Fixture {
        name: "long.au",
        hex: "tests/fixtures/long.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 3,
        sample_rate: 8000,
        channels: 1,
        bits: 16,
        block_align: 2,
        bit_rate: 128_000,
        start_time: 0,
        duration: 1600,
        metadata: &[],
        packets: &[
            (1024, 0, 512, 32),
            (1024, 512, 512, 1056),
            (1024, 1024, 512, 2080),
            (128, 1536, 64, 3104),
        ],
    },
    Fixture {
        name: "g722.au",
        hex: "tests/fixtures/g722.au.hex",
        kind: Kind::Au,
        codec_id: AV_CODEC_ID_ADPCM_G722,
        codec_tag: 24,
        sample_rate: 8000,
        channels: 1,
        bits: 4,
        block_align: 1,
        bit_rate: 32000,
        start_time: 0,
        duration: 400,
        metadata: &[],
        packets: &[(200, 0, 400, 32)],
    },
];

const SOX_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono32.sox",
        hex: "tests/fixtures/mono32.sox.hex",
        kind: Kind::Sox,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        bits: 32,
        block_align: 4,
        bit_rate: 256_000,
        start_time: AV_NOPTS_VALUE,
        duration: AV_NOPTS_VALUE,
        metadata: &[],
        packets: &[(1600, 0, 400, 32)],
    },
    Fixture {
        name: "comment.sox",
        hex: "tests/fixtures/comment.sox.hex",
        kind: Kind::Sox,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        bits: 32,
        block_align: 4,
        bit_rate: 256_000,
        start_time: AV_NOPTS_VALUE,
        duration: AV_NOPTS_VALUE,
        metadata: &[("comment", "hello comment")],
        packets: &[(1600, 0, 400, 48)],
    },
    Fixture {
        name: "be32.sox",
        hex: "tests/fixtures/be32.sox.hex",
        kind: Kind::Sox,
        codec_id: AV_CODEC_ID_PCM_S32BE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        bits: 32,
        block_align: 4,
        bit_rate: 256_000,
        start_time: AV_NOPTS_VALUE,
        duration: AV_NOPTS_VALUE,
        metadata: &[],
        packets: &[(1600, 0, 400, 32)],
    },
    Fixture {
        name: "long32.sox",
        hex: "tests/fixtures/long32.sox.hex",
        kind: Kind::Sox,
        codec_id: AV_CODEC_ID_PCM_S32LE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        bits: 32,
        block_align: 4,
        bit_rate: 256_000,
        start_time: AV_NOPTS_VALUE,
        duration: AV_NOPTS_VALUE,
        metadata: &[],
        packets: &[(2048, 0, 512, 32), (2048, 512, 512, 2080), (704, 1024, 176, 4128)],
    },
];

/// One demuxer instance per fixture so seek state is exercised for real.
enum Demux {
    Au(AuDemuxer),
    Sox(SoxDemuxer),
}

impl Demux {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::Au => Demux::Au(AuDemuxer::new()),
            Kind::Sox => Demux::Sox(SoxDemuxer::new()),
        }
    }

    fn inner(&mut self) -> &mut dyn InputFormat {
        match self {
            Demux::Au(d) => d,
            Demux::Sox(d) => d,
        }
    }
}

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

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut d = Demux::new(f.kind);
    let demux = d.inner();

    assert_eq!(demux.probe(&data), 100, "{} probe", f.name);
    demux.read_header(&mut ctx, &mut io).unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{} tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{} ch", f.name);
    assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{} bits", f.name);
    assert_eq!(st.codecpar.block_align, f.block_align, "{} ba", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(st.time_base, AVRational::new(1, f.sample_rate), "{} tb", f.name);
    assert_eq!(st.start_time, f.start_time, "{} start", f.name);
    assert_eq!(st.duration, f.duration, "{} duration", f.name);
    let md: Vec<(String, String)> =
        f.metadata.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect();
    assert_eq!(st.metadata, md, "{} metadata", f.name);

    // Packet-by-packet parity with ffprobe.
    let mut packets: Vec<Vec<u8>> = Vec::new();
    for (i, &(size, pts, duration, pos)) in f.packets.iter().enumerate() {
        let p = demux.read_packet(&mut ctx, &mut io).unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        packets.push(p.data().to_vec());
    }
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF, "{} eof", f.name);

    // Seek checks on multi-packet fixtures (ff_pcm_read_seek).
    if f.packets.len() > 1 {
        // Exact packet boundary seek.
        let target = 2usize;
        let target_pts = f.packets[target].1;
        demux.read_seek(&mut ctx, &mut io, target_pts, false).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, target_pts, "{} seek pts", f.name);
        assert_eq!(p.data(), &packets[target][..], "{} seek data", f.name);

        // AVSEEK_FLAG_BYTE is ignored by ff_pcm_read_seek: identical result.
        demux.read_seek(&mut ctx, &mut io, target_pts, true).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, target_pts, "{} byte-seek pts", f.name);
        assert_eq!(p.data(), &packets[target][..], "{} byte-seek data", f.name);

        // Mid-packet seek: next packet starts exactly at the requested sample.
        let mid = f.packets[0].1 + 100;
        demux.read_seek(&mut ctx, &mut io, mid, false).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, mid, "{} mid-seek pts", f.name);
        assert_eq!(p.data().len(), f.packets[0].0, "{} mid-seek size", f.name);

        // Back to the beginning.
        demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 0, "{} rewind pts", f.name);
        assert_eq!(p.data(), &packets[0][..], "{} rewind data", f.name);
    }

    // Re-mux and require byte-identical output to the oracle fixture.
    let metadata = ctx.streams[0].metadata.clone();
    let mut out = MemoryIo::new_writable();
    match f.kind {
        Kind::Au => {
            let mut mux = AuMuxer::new();
            let mut mctx = AVFormatContext::new("out.au");
            {
                let st = mctx.new_stream();
                st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, f.codec_id);
                st.codecpar.sample_rate = f.sample_rate;
                st.codecpar.ch_layout.nb_channels = f.channels;
                st.metadata = metadata;
            }
            mux.write_header(&mut mctx, &mut out).unwrap();
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, &AVPacket::new(p)).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
            let mut bytes = out.into_bytes();
            mux.patch_sizes(&mut bytes);
            assert_eq!(bytes, data, "{}", diff_report(f.name, &bytes, &data));
        }
        Kind::Sox => {
            let mut mux = SoxMuxer::new();
            let mut mctx = AVFormatContext::new("out.sox");
            {
                let st = mctx.new_stream();
                st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, f.codec_id);
                st.codecpar.sample_rate = f.sample_rate;
                st.codecpar.ch_layout.nb_channels = f.channels;
                st.metadata = metadata;
            }
            mux.write_header(&mut mctx, &mut out).unwrap();
            for p in &packets {
                mux.write_packet(&mut mctx, &mut out, &AVPacket::new(p)).unwrap();
            }
            mux.write_trailer(&mut mctx, &mut out).unwrap();
            let mut bytes = out.into_bytes();
            mux.patch_samples(&mut bytes, f.codec_id);
            assert_eq!(bytes, data, "{}", diff_report(f.name, &bytes, &data));
        }
    }
}

#[test]
fn oracle_au_mono16() {
    check(&AU_FIXTURES[0]);
}

#[test]
fn oracle_au_stereo24() {
    check(&AU_FIXTURES[1]);
}

#[test]
fn oracle_au_f32be() {
    check(&AU_FIXTURES[2]);
}

#[test]
fn oracle_au_mulaw() {
    check(&AU_FIXTURES[3]);
}

#[test]
fn oracle_au_alaw_annotation() {
    check(&AU_FIXTURES[4]);
}

#[test]
fn oracle_au_s16be_annotation() {
    check(&AU_FIXTURES[5]);
}

#[test]
fn oracle_au_multipacket_seek() {
    check(&AU_FIXTURES[6]);
}

#[test]
fn oracle_au_g722() {
    check(&AU_FIXTURES[7]);
}

#[test]
fn oracle_sox_mono32() {
    check(&SOX_FIXTURES[0]);
}

#[test]
fn oracle_sox_comment() {
    check(&SOX_FIXTURES[1]);
}

#[test]
fn oracle_sox_be32() {
    check(&SOX_FIXTURES[2]);
}

#[test]
fn oracle_sox_multipacket_seek() {
    check(&SOX_FIXTURES[3]);
}
