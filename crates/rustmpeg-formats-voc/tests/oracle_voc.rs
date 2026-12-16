//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build).
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time with (`d` = scratch dir):
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" -c:a pcm_u8    -f voc u8_mono.voc
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" -c:a pcm_s16le -f voc s16_mono.voc
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" -c:a pcm_s16le -ac 2 -f voc s16_stereo.voc
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" -c:a pcm_u8    -ac 2 -f voc u8_stereo.voc
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" -c:a pcm_alaw  -f voc alaw.voc
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.5"  -c:a pcm_s16le -f voc s16_long.voc
//! ```
//!
//! The remaining fixtures are hand-assembled because ffmpeg's VOC encoder
//! (or this build's encoder set) cannot emit them; each is a valid file for
//! the upstream demuxer (verified with ffprobe 9.1):
//! - `sbpro4.voc`: block 1 with ADPCM Sound Blaster Pro 4-bit (`adpcm_sbpro_4`
//!   is decode-only, no encoder exists). Also exercises the `AV_NOPTS_VALUE`
//!   pts transition, since upstream has no duration case for SBPRO.
//! - `blocks_misc.voc`: marker (4), ASCII text (5), silence (3), repetition
//!   start/end (6/7), sound data (1) and continuation (2).
//! - `zero_size.voc`: block 1 with a zero length field -> "rest of file".
//! - `newstyle_u8_stereo.voc`: block 9 with PCM U8 stereo (the encoder only
//!   uses block 9 for `codec_tag` > 3, and PCM U8 has tag 0).
//!
//! The expected codecpar values below are what the upstream *demuxer* sets
//! (`ff_voc_get_packet`), packet tuples are ffprobe 9.1 packet output
//! `(size, pts, duration, pos)` (`N/A` -> `AV_NOPTS_VALUE` / 0). Note that
//! ffprobe's stream `bit_rate`/`bits_per_sample`/`duration` are filled in
//! later by `avformat_find_stream_info` (decoder properties and a bitrate
//! duration estimate), which this crate does not implement: the demuxer
//! leaves `duration` at `AV_NOPTS_VALUE` and, for block-1-only files,
//! `bits_per_coded_sample = 0` and `bit_rate = 0`.
//!
//! `remux_hex` is the exact output of `ffmpeg -i <fixture> -c copy -f voc`
//! (identical to the fixture hex where the file is already in canonical form).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_voc::{VocDemuxer, VocMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

/// (size, pts, duration, pos)
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    remux_hex: &'static str,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    bits: i32,
    bit_rate: i64,
    packets: &'static [Pkt],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "u8_mono.voc",
        hex: "tests/fixtures/u8_mono.voc.hex",
        remux_hex: "tests/fixtures/u8_mono.voc.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 8000,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[(400, 0, 400, 32)],
    },
    Fixture {
        name: "s16_mono.voc",
        hex: "tests/fixtures/s16_mono.voc.hex",
        remux_hex: "tests/fixtures/s16_mono.voc.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 1,
        bits: 16,
        bit_rate: 128_000,
        packets: &[(800, 0, 400, 42)],
    },
    Fixture {
        name: "s16_stereo.voc",
        hex: "tests/fixtures/s16_stereo.voc.hex",
        remux_hex: "tests/fixtures/s16_stereo.voc.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 2,
        bits: 16,
        bit_rate: 256_000,
        packets: &[(1600, 0, 400, 42)],
    },
    Fixture {
        name: "u8_stereo.voc",
        hex: "tests/fixtures/u8_stereo.voc.hex",
        remux_hex: "tests/fixtures/u8_stereo.voc.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 8000,
        channels: 2,
        bits: 0,
        bit_rate: 0,
        packets: &[(800, 0, 400, 40)],
    },
    Fixture {
        name: "alaw.voc",
        hex: "tests/fixtures/alaw.voc.hex",
        remux_hex: "tests/fixtures/alaw.voc.hex",
        codec_id: AV_CODEC_ID_PCM_ALAW,
        sample_rate: 8000,
        channels: 1,
        bits: 8,
        bit_rate: 64_000,
        packets: &[(400, 0, 400, 42)],
    },
    Fixture {
        name: "s16_long.voc",
        hex: "tests/fixtures/s16_long.voc.hex",
        remux_hex: "tests/fixtures/s16_long.voc.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 1,
        bits: 16,
        bit_rate: 128_000,
        packets: &[
            (2048, 0, 1024, 42),
            (2048, 1024, 1024, 2094),
            (2048, 2048, 1024, 4146),
            (1856, 3072, 928, 6198),
        ],
    },
    Fixture {
        name: "sbpro4.voc",
        hex: "tests/fixtures/sbpro4.voc.hex",
        remux_hex: "tests/fixtures/sbpro4.voc.remux.hex",
        codec_id: AV_CODEC_ID_ADPCM_SBPRO_4,
        sample_rate: 8000,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[(2048, 0, 0, 32), (952, AV_NOPTS_VALUE, 0, 2080)],
    },
    Fixture {
        name: "blocks_misc.voc",
        hex: "tests/fixtures/blocks_misc.voc.hex",
        remux_hex: "tests/fixtures/blocks_misc.voc.remux.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 8000,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[(400, 0, 400, 69), (100, 400, 100, 473)],
    },
    Fixture {
        name: "zero_size.voc",
        hex: "tests/fixtures/zero_size.voc.hex",
        remux_hex: "tests/fixtures/zero_size.voc.remux.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 8000,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[(500, 0, 500, 32)],
    },
    Fixture {
        name: "newstyle_u8_stereo.voc",
        hex: "tests/fixtures/newstyle_u8_stereo.voc.hex",
        remux_hex: "tests/fixtures/newstyle_u8_stereo.voc.remux.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 8000,
        channels: 2,
        bits: 8,
        bit_rate: 128_000,
        packets: &[(800, 0, 400, 42)],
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

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = VocDemuxer::new();

    assert_eq!(demux.probe(&data), 100, "{} probe", f.name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    assert_eq!(ctx.format_name, "voc", "{} format", f.name);
    // Upstream sets AVFMTCTX_NOHEADER: the stream appears with the first packet.
    assert!(ctx.streams.is_empty(), "{} lazy stream", f.name);

    let mut packets: Vec<Vec<u8>> = Vec::new();
    for (i, &(size, pts, duration, pos)) in f.packets.iter().enumerate() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(
            p.flags & pkt_flag::KEY,
            pkt_flag::KEY,
            "{} pkt {i} key",
            f.name
        );
        assert_eq!(
            p.time_base,
            AVRational::new(1, f.sample_rate),
            "{} pkt {i} tb",
            f.name
        );
        packets.push(p.data().to_vec());
    }

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    // ff_voc_get_packet never sets codec_tag on the demux side.
    assert_eq!(st.codecpar.codec_tag, 0, "{} tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{} ch",
        f.name
    );
    assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{} bits", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(
        st.time_base,
        AVRational::new(1, f.sample_rate),
        "{} tb",
        f.name
    );
    assert_eq!(st.start_time, 0, "{} start", f.name);
    // Upstream demuxer never sets the stream duration.
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{} duration", f.name);
    // Text/marker blocks are skipped, not turned into metadata.
    assert!(st.metadata.is_empty(), "{} metadata", f.name);

    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // Index-based seek (voc_read_seek). Every fixture with more than one
    // index entry can seek back to 0; with a single entry upstream's
    // read_seek returns -1 and only seek_frame_generic could recover (not
    // part of this crate), see oracle_voc_seek_edge_cases.
    if demux.index_entries().len() > 1 {
        demux
            .read_seek(&mut ctx, &mut io, 0, false)
            .unwrap_or_else(|e| panic!("{} seek0: {e}", f.name));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 0, "{} seek0 pts", f.name);
        assert_eq!(p.data(), &packets[0][..], "{} seek0 data", f.name);
    }

    // Multi-packet fixture: seek to an exact inner packet timestamp.
    if f.packets.len() > 2 {
        let target = 2usize;
        let target_pts = f.packets[target].1;
        demux
            .read_seek(&mut ctx, &mut io, target_pts, false)
            .unwrap_or_else(|e| panic!("{} seek: {e}", f.name));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, target_pts, "{} seek pts", f.name);
        assert_eq!(p.data(), &packets[target][..], "{} seek data", f.name);
    }

    // Re-mux and require byte-identical output to the ffmpeg 9.1 remux.
    let demuxed_par = ctx.streams[0].codecpar.clone();
    let mut out = MemoryIo::new_writable();
    let mut mux = VocMuxer::new();
    let mut mctx = AVFormatContext::new("out.voc");
    mctx.new_stream().codecpar = demuxed_par;
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(p))
            .unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let bytes = out.into_bytes();
    let oracle = load_hex(f.remux_hex);
    assert_eq!(bytes, oracle, "{}", diff_report(f.name, &bytes, &oracle));
}

#[test]
fn oracle_voc_u8_mono() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_voc_s16_mono() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_voc_s16_stereo() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_voc_u8_stereo_extended() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_voc_alaw() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_voc_multipacket_seek() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_voc_adpcm_sbpro4() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_voc_misc_blocks() {
    check(&FIXTURES[7]);
}

#[test]
fn oracle_voc_zero_size_block() {
    check(&FIXTURES[8]);
}

#[test]
fn oracle_voc_new_style_u8_stereo() {
    check(&FIXTURES[9]);
}

#[test]
fn oracle_voc_seek_edge_cases() {
    let f = &FIXTURES[6]; // sbpro4: second packet has pts AV_NOPTS_VALUE
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = VocDemuxer::new();

    // Cannot seek before any stream was found.
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 0, false).unwrap_err(),
        -22
    );

    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_packet(&mut ctx, &mut io).unwrap();
    demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );

    // The pts of the second packet is AV_NOPTS_VALUE, and av_add_index_entry
    // rejects that: only the entry for the first packet exists.
    assert_eq!(demux.index_entries().len(), 1);
    assert_eq!(demux.index_entries()[0].timestamp, 0);
    // With a single entry voc_read_seek always returns -1 (upstream then
    // relies on seek_frame_generic, which is outside this crate).
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 0, false).unwrap_err(),
        -1
    );
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 2048, false).unwrap_err(),
        -1
    );
}
