//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for the
//! Sony Wave64 demuxer/muxer.
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time from small WAV inputs with:
//!
//! ```text
//! ffmpeg -i in.wav -c:a pcm_s16le -f w64 mono16.w64
//! ffmpeg -i in.wav -c:a pcm_s16le -ac 2 -ar 44100 -f w64 stereo16.w64
//! ffmpeg -i in.wav -c:a pcm_s24le -f w64 s24.w64
//! ffmpeg -i in.wav -c:a pcm_s32le -f w64 s32.w64
//! ffmpeg -i in.wav -c:a pcm_f32le -f w64 f32.w64
//! ffmpeg -i in.wav -c:a pcm_f64le -f w64 f64.w64
//! ffmpeg -i in.wav -c:a pcm_mulaw -f w64 mulaw.w64
//! ffmpeg -i in.wav -c:a pcm_alaw  -f w64 alaw.w64
//! ffmpeg -i in.wav -c:a pcm_u8    -f w64 u8pad.w64   (401-sample input)
//! ffmpeg -i in.wav -c:a pcm_s16le -t 0.3 -f w64 long.w64
//! ```
//!
//! The expected codecpar/packet values below come from ffprobe 9.1 on those
//! files. At dev time `ffmpeg -i fixture -c copy -f w64 out.w64` reproduced
//! every fixture byte-for-byte, so the mux assertions compare our output
//! against the embedded oracle bytes directly.
//!
//! Note on `duration`: `w64_read_header` only sets `st->duration` from a
//! `fact` chunk. ffprobe additionally estimates a duration from data size /
//! bit rate in `avformat_find_stream_info`; for fixtures without a `fact`
//! chunk the expected stream duration is therefore `AV_NOPTS_VALUE` here,
//! and the packet durations (checked below) sum to ffprobe's `duration_ts`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_w64::{W64Demuxer, W64Muxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational};

/// (size, pts, duration, pos)
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    channel_mask: u64,
    bits: i32,
    block_align: i32,
    bit_rate: i64,
    duration: i64,
    packets: &'static [Pkt],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono16.w64",
        hex: "tests/fixtures/mono16.w64.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_tag: 1,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0,
        bits: 16,
        block_align: 2,
        bit_rate: 128_000,
        duration: AV_NOPTS_VALUE,
        packets: &[(800, 0, 400, 104)],
    },
    Fixture {
        name: "stereo16.w64",
        hex: "tests/fixtures/stereo16.w64.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_tag: 1,
        sample_rate: 44100,
        channels: 2,
        channel_mask: 0,
        bits: 16,
        block_align: 4,
        bit_rate: 1_411_200,
        duration: AV_NOPTS_VALUE,
        packets: &[(16384, 0, 4096, 104), (1256, 4096, 314, 16488)],
    },
    Fixture {
        name: "s24.w64",
        hex: "tests/fixtures/s24.w64.hex",
        codec_id: AV_CODEC_ID_PCM_S24LE,
        codec_tag: 1,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0x4,
        bits: 24,
        block_align: 3,
        bit_rate: 192_000,
        duration: AV_NOPTS_VALUE,
        packets: &[(1200, 0, 400, 128)],
    },
    Fixture {
        name: "s32.w64",
        hex: "tests/fixtures/s32.w64.hex",
        codec_id: AV_CODEC_ID_PCM_S32LE,
        codec_tag: 1,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0x4,
        bits: 32,
        block_align: 4,
        bit_rate: 256_000,
        duration: AV_NOPTS_VALUE,
        packets: &[(1600, 0, 400, 128)],
    },
    Fixture {
        name: "f32.w64",
        hex: "tests/fixtures/f32.w64.hex",
        codec_id: AV_CODEC_ID_PCM_F32LE,
        codec_tag: 3,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0,
        bits: 32,
        block_align: 4,
        bit_rate: 256_000,
        duration: 400,
        packets: &[(1600, 0, 400, 144)],
    },
    Fixture {
        name: "f64.w64",
        hex: "tests/fixtures/f64.w64.hex",
        codec_id: AV_CODEC_ID_PCM_F64LE,
        codec_tag: 3,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0,
        bits: 64,
        block_align: 8,
        bit_rate: 512_000,
        duration: 400,
        packets: &[(3200, 0, 400, 144)],
    },
    Fixture {
        name: "mulaw.w64",
        hex: "tests/fixtures/mulaw.w64.hex",
        codec_id: AV_CODEC_ID_PCM_MULAW,
        codec_tag: 7,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0,
        bits: 8,
        block_align: 1,
        bit_rate: 64_000,
        duration: 400,
        packets: &[(400, 0, 400, 144)],
    },
    Fixture {
        name: "alaw.w64",
        hex: "tests/fixtures/alaw.w64.hex",
        codec_id: AV_CODEC_ID_PCM_ALAW,
        codec_tag: 6,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0,
        bits: 8,
        block_align: 1,
        bit_rate: 64_000,
        duration: 400,
        packets: &[(400, 0, 400, 144)],
    },
    Fixture {
        name: "u8pad.w64",
        hex: "tests/fixtures/u8pad.w64.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        codec_tag: 1,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0,
        bits: 8,
        block_align: 1,
        bit_rate: 64_000,
        duration: AV_NOPTS_VALUE,
        // 401 samples are padded to 408 by the muxer; the demuxer's data
        // chunk size covers the padding, so the final packet is 408 bytes.
        packets: &[(408, 0, 408, 104)],
    },
    Fixture {
        name: "long.w64",
        hex: "tests/fixtures/long.w64.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_tag: 1,
        sample_rate: 8000,
        channels: 1,
        channel_mask: 0,
        bits: 16,
        block_align: 2,
        bit_rate: 128_000,
        duration: AV_NOPTS_VALUE,
        packets: &[
            (1024, 0, 512, 104),
            (1024, 512, 512, 1128),
            (1024, 1024, 512, 2152),
            (1024, 1536, 512, 3176),
            (704, 2048, 352, 4200),
        ],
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
    let mut d = W64Demuxer::new();

    assert_eq!(d.probe(&data), 100, "{} probe", f.name);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    let st = &ctx.streams[0];
    assert_eq!(
        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
        "{} type",
        f.name
    );
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{} tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{} ch",
        f.name
    );
    assert_eq!(
        st.codecpar.ch_layout.mask, f.channel_mask,
        "{} mask",
        f.name
    );
    assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{} bits", f.name);
    assert_eq!(st.codecpar.block_align, f.block_align, "{} ba", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(
        st.time_base,
        AVRational::new(1, f.sample_rate),
        "{} tb",
        f.name
    );
    // w64_read_header never sets start_time; ffprobe reports N/A.
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start", f.name);
    assert_eq!(st.duration, f.duration, "{} duration", f.name);

    // Packet-by-packet parity with ffprobe.
    let mut packets: Vec<(Vec<u8>, i64, i64)> = Vec::new();
    let mut sum_duration = 0i64;
    for (i, &(size, pts, duration, pos)) in f.packets.iter().enumerate() {
        let p = d
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        sum_duration += p.duration;
        packets.push((p.data().to_vec(), p.pts, p.duration));
    }
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );
    // Total decoded samples: what ffprobe's duration_ts reports (from
    // avformat_find_stream_info when there is no fact chunk).
    if f.duration == AV_NOPTS_VALUE {
        assert!(sum_duration > 0, "{} sample sum", f.name);
    } else {
        assert_eq!(sum_duration, f.duration, "{} sample sum", f.name);
    }

    // Seek checks on multi-packet fixtures (ff_pcm_read_seek).
    if f.packets.len() > 1 {
        // Exact packet boundary seek.
        let target = if f.packets.len() > 2 { 2usize } else { 1 };
        let target_pts = f.packets[target].1;
        d.read_seek(&mut ctx, &mut io, target_pts, false).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, target_pts, "{} seek pts", f.name);
        assert_eq!(p.data(), &packets[target].0[..], "{} seek data", f.name);

        // AVSEEK_FLAG_BYTE is ignored by ff_pcm_read_seek: identical result.
        d.read_seek(&mut ctx, &mut io, target_pts, true).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, target_pts, "{} byte-seek pts", f.name);
        assert_eq!(
            p.data(),
            &packets[target].0[..],
            "{} byte-seek data",
            f.name
        );

        // Mid-packet seek: next packet starts exactly at the requested sample.
        let mid = f.packets[0].1 + 100;
        d.read_seek(&mut ctx, &mut io, mid, false).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, mid, "{} mid-seek pts", f.name);
        assert_eq!(p.data().len(), f.packets[0].0, "{} mid-seek size", f.name);

        // Back to the beginning.
        d.read_seek(&mut ctx, &mut io, 0, false).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 0, "{} rewind pts", f.name);
        assert_eq!(p.data(), &packets[0].0[..], "{} rewind data", f.name);
    }

    // Re-mux and require byte-identical output to the oracle fixture.
    let par = ctx.streams[0].codecpar.clone();
    let tb = ctx.streams[0].time_base;
    let mut out = MemoryIo::new_writable();
    let mut mux = W64Muxer::new();
    let mut mctx = AVFormatContext::new("out.w64");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, par.codec_id);
        st.codecpar.codec_tag = par.codec_tag;
        st.codecpar.sample_rate = par.sample_rate;
        st.codecpar.ch_layout = par.ch_layout;
        st.codecpar.bits_per_coded_sample = par.bits_per_coded_sample;
        st.codecpar.block_align = par.block_align;
        st.codecpar.bit_rate = par.bit_rate;
        st.codecpar.extradata.clone_from(&par.extradata);
        st.time_base = tb;
    }
    mux.write_header(&mut mctx, &mut out).unwrap();
    for (bytes, pts, dur) in &packets {
        let mut pkt = AVPacket::new(bytes);
        pkt.pts = *pts;
        pkt.dts = *pts;
        pkt.duration = *dur;
        pkt.time_base = tb;
        mux.write_packet(&mut mctx, &mut out, &pkt).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch_trailer(&mut bytes);
    assert_eq!(bytes, data, "{}", diff_report(f.name, &bytes, &data));
}

#[test]
fn oracle_w64_mono16() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_w64_stereo16_multipacket_seek() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_w64_s24_extensible() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_w64_s32_extensible() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_w64_f32_fact() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_w64_f64_fact() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_w64_mulaw_fact() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_w64_alaw_fact() {
    check(&FIXTURES[7]);
}

#[test]
fn oracle_w64_u8_padding() {
    check(&FIXTURES[8]);
}

#[test]
fn oracle_w64_long_multipacket_seek() {
    check(&FIXTURES[9]);
}
