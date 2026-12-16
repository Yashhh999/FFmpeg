//! Differential oracle tests against FFmpeg 9.1 (Gyan full build).
//! Fixtures were produced with:
//!   ffmpeg -f lavfi -i sine=... -c:a <codec> -f caf ...
//! and ffprobe stream/packet values are asserted below; each fixture is
//! then re-muxed with our muxer and compared byte-for-byte with the
//! oracle file.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_caf::caf::layout_masks;
use rustmpeg_formats_caf::{CafDemuxer, CafMuxer};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

struct Fixture {
    name: &'static str,
    path: &'static str,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    mask: u64,
    bits: i32,
    block_align: i32,
    bit_rate: i64,
    nb_frames: i64,
    packet_size: usize,
    packet_duration: i64,
    metadata: &'static [(&'static str, &'static str)],
}

const ENCODER_TAG: (&str, &str) = ("encoder", "Lavf63.16.100");

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono16.caf",
        path: "tests/fixtures/mono16.caf",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0x6D63706C, // lpcm LE
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 16,
        block_align: 2,
        bit_rate: 128000,
        nb_frames: 400,
        packet_size: 800,
        packet_duration: 400,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "stereo24le.caf",
        path: "tests/fixtures/stereo24le.caf",
        codec_id: AV_CODEC_ID_PCM_S24LE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 2,
        mask: layout_masks::STEREO,
        bits: 24,
        block_align: 6,
        bit_rate: 384000,
        nb_frames: 400,
        packet_size: 2400,
        packet_duration: 400,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "mono_f32be.caf",
        path: "tests/fixtures/mono_f32be.caf",
        codec_id: AV_CODEC_ID_PCM_F32BE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 32,
        block_align: 4,
        bit_rate: 256000,
        nb_frames: 400,
        packet_size: 1600,
        packet_duration: 400,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "multi51.caf",
        path: "tests/fixtures/multi51.caf",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 6,
        mask: layout_masks::FIVE_POINT_ONE,
        bits: 16,
        block_align: 12,
        bit_rate: 768000,
        nb_frames: 160,
        packet_size: 1920,
        packet_duration: 160,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "mono_s8.caf",
        path: "tests/fixtures/mono_s8.caf",
        codec_id: AV_CODEC_ID_PCM_S8,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 8,
        block_align: 1,
        bit_rate: 64000,
        nb_frames: 400,
        packet_size: 400,
        packet_duration: 400,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "meta.caf",
        path: "tests/fixtures/meta.caf",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 16,
        block_align: 2,
        bit_rate: 128000,
        nb_frames: 160,
        packet_size: 320,
        packet_duration: 160,
        metadata: &[("title", "Hello"), ENCODER_TAG],
    },
];

fn check_fixture(f: &Fixture) {
    let data = std::fs::read(f.path).unwrap_or_else(|e| panic!("{}: {e}", f.path));
    assert_eq!(CafDemuxer::probe_bytes(&data), 100, "{} probe", f.name);

    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    assert_eq!(ctx.streams.len(), 1);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{} tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{} ch", f.name);
    assert_eq!(st.codecpar.ch_layout.mask, f.mask, "{} mask", f.name);
    assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{} bits", f.name);
    assert_eq!(st.codecpar.block_align, f.block_align, "{} ba", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(st.nb_frames, f.nb_frames, "{} nb_frames", f.name);
    assert_eq!(st.time_base, AVRational::new(1, f.sample_rate), "{} tb", f.name);
    let expected_md: Vec<(String, String)> = f
        .metadata
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    assert_eq!(st.metadata, expected_md, "{} metadata", f.name);

    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.data().len(), f.packet_size, "{} pkt size", f.name);
    assert_eq!(p.duration, f.packet_duration, "{} pkt dur", f.name);
    assert_eq!(p.pts, 0, "{} pts", f.name);
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF, "{} eof", f.name);

    // Re-mux and require byte-identical output.
    let audio = &ctx.streams[0];
    let mut mux = CafMuxer::new();
    let mut mctx = AVFormatContext::new("out.caf");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, audio.codecpar.codec_id);
        st.codecpar.sample_rate = audio.codecpar.sample_rate;
        st.codecpar.ch_layout = audio.codecpar.ch_layout;
        st.codecpar.block_align = audio.codecpar.block_align;
        st.codecpar.bits_per_coded_sample = audio.codecpar.bits_per_coded_sample;
        st.metadata = audio.metadata.clone();
    }
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    let mut pkt = AVPacket::new(p.data());
    pkt.duration = p.duration;
    mux.write_packet(&mut mctx, &mut out, &pkt).unwrap();
    // Stub: simulate nb_frames (upstream muxers track st->nb_frames).
    mctx.streams[0].nb_frames = f.nb_frames;
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch_data_size(&mut bytes);
    if bytes != data {
        let diff_at = bytes
            .iter()
            .zip(data.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(bytes.len().min(data.len()));
        panic!(
            "{} mux mismatch: len {} vs {}, diff at {}: ours {:02x?} oracle {:02x?}",
            f.name,
            bytes.len(),
            data.len(),
            diff_at,
            &bytes[diff_at.saturating_sub(8)..(diff_at + 8).min(bytes.len())],
            &data[diff_at.saturating_sub(8)..(diff_at + 8).min(data.len())]
        );
    }
}

#[test]
fn oracle_mono16() {
    check_fixture(&FIXTURES[0]);
}

#[test]
fn oracle_stereo24le() {
    check_fixture(&FIXTURES[1]);
}

#[test]
fn oracle_mono_f32be() {
    check_fixture(&FIXTURES[2]);
}

#[test]
fn oracle_multi51_chan() {
    check_fixture(&FIXTURES[3]);
}

#[test]
fn oracle_mono_s8() {
    check_fixture(&FIXTURES[4]);
}

#[test]
fn oracle_metadata_info() {
    check_fixture(&FIXTURES[5]);
}
