//! Differential oracle tests against FFmpeg 9.1 (Gyan full build).
//!
//! Fixtures were produced by:
//!   ffmpeg -f lavfi -i sine=... -c:a pcm_s16be -f aiff ...
//!   ffmpeg -f lavfi -i sine=... -ac 2 -c:a pcm_s16le -f aiff ...
//!   ffmpeg -f lavfi -i anullsrc=r=8000:cl=5.1 -t 0.02 -c:a pcm_s16be -f aiff ...
//! and ffprobe metadata is asserted below. Each fixture is demuxed, its
//! packet stream checked against ffprobe, then re-muxed with our muxer
//! and required to be byte-identical to the oracle's output.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_aiff::aiff::layout_masks;
use rustmpeg_formats_aiff::{AiffDemuxer, AiffMuxer};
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
    packet_sizes: &'static [usize],
    packet_durations: &'static [i64],
    metadata: &'static [(&'static str, &'static str)],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono16.aiff",
        path: "tests/fixtures/mono16.aiff",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        bits: 16,
        block_align: 2,
        bit_rate: 128000,
        nb_frames: 400,
        packet_sizes: &[800],
        packet_durations: &[400],
        metadata: &[],
    },
    Fixture {
        name: "stereo16le.aifc",
        path: "tests/fixtures/stereo16le.aifc",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_tag: 0x7477_6F73, // 'sowt'
        sample_rate: 8000,
        channels: 2,
        mask: 0,
        bits: 16,
        block_align: 4,
        bit_rate: 256000,
        nb_frames: 400,
        packet_sizes: &[1600],
        packet_durations: &[400],
        metadata: &[],
    },
    Fixture {
        name: "stereo24.aiff",
        path: "tests/fixtures/stereo24.aiff",
        codec_id: AV_CODEC_ID_PCM_S24BE,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        mask: 0,
        bits: 24,
        block_align: 6,
        bit_rate: 2_116_800,
        nb_frames: 1764,
        packet_sizes: &[4092, 4092, 2400],
        packet_durations: &[682, 682, 400],
        metadata: &[],
    },
    Fixture {
        name: "multi51.aiff",
        path: "tests/fixtures/multi51.aiff",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 6,
        mask: layout_masks::FIVE_POINT_ONE, // 5.1(side) per ffprobe
        bits: 16,
        block_align: 12,
        bit_rate: 768000,
        nb_frames: 160,
        packet_sizes: &[1920],
        packet_durations: &[160],
        metadata: &[],
    },
    Fixture {
        name: "metadata.aiff",
        path: "tests/fixtures/metadata.aiff",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        bits: 16,
        block_align: 2,
        bit_rate: 128000,
        nb_frames: 160,
        packet_sizes: &[320],
        packet_durations: &[160],
        metadata: &[
            ("title", "TestTitle"),
            ("author", "TestAuthor"),
            ("copyright", "TestCopy"),
            ("comment", "TestComment"),
        ],
    },
    Fixture {
        name: "odd_s8.aiff",
        path: "tests/fixtures/odd_s8.aiff",
        codec_id: AV_CODEC_ID_PCM_S8,
        codec_tag: 0,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        bits: 8,
        block_align: 1,
        bit_rate: 64000,
        nb_frames: 3,
        packet_sizes: &[3],
        packet_durations: &[3],
        metadata: &[],
    },
];

fn check_fixture(f: &Fixture) {
    let data = std::fs::read(f.path).unwrap_or_else(|e| panic!("{}: {e}", f.path));
    assert_eq!(AiffDemuxer::probe_bytes(&data), 100, "{} probe", f.name);

    let mut demux = AiffDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    assert_eq!(ctx.streams.len(), 1, "{}", f.name);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{} tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{} channels", f.name);
    assert_eq!(st.codecpar.ch_layout.mask, f.mask, "{} mask", f.name);
    assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{} bits", f.name);
    assert_eq!(st.codecpar.block_align, f.block_align, "{} block_align", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} bit_rate", f.name);
    assert_eq!(st.nb_frames, f.nb_frames, "{} nb_frames", f.name);
    assert_eq!(st.duration, f.nb_frames, "{} duration", f.name);
    assert_eq!(st.time_base, AVRational::new(1, f.sample_rate), "{} tb", f.name);
    assert_eq!(st.start_time, 0, "{} start", f.name);
    let expected_md: Vec<(String, String)> = f
        .metadata
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    assert_eq!(st.metadata, expected_md, "{} metadata", f.name);

    let mut packets: Vec<AVPacket> = Vec::new();
    let mut pts = 0i64;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                assert_eq!(p.stream_index, 0, "{}", f.name);
                assert_eq!(p.pts, pts, "{} packet pts", f.name);
                pts += p.duration;
                packets.push(p);
            }
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("{} packet error {e}", f.name),
        }
    }
    assert_eq!(packets.len(), f.packet_sizes.len(), "{} packet count", f.name);
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.data().len(), f.packet_sizes[i], "{} packet {i} size", f.name);
        assert_eq!(p.duration, f.packet_durations[i], "{} packet {i} dur", f.name);
    }
    assert_eq!(pts, f.nb_frames, "{} total samples", f.name);

    // Seek: land on the last packet's first sample and compare bytes.
    if packets.len() >= 2 {
        let last_idx = packets.len() - 1;
        let last_pts: i64 = f.packet_durations[..last_idx].iter().sum();
        demux
            .read_seek(&mut ctx, &mut io, last_pts, false)
            .unwrap_or_else(|e| panic!("{} seek: {e}", f.name));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, last_pts, "{} seek pts", f.name);
        assert_eq!(p.data(), packets[last_idx].data(), "{} seek data", f.name);
    }

    // Re-mux all packets and require byte-exact oracle output.
    let audio = &ctx.streams[0];
    let mut mux = AiffMuxer::new();
    let mut mctx = AVFormatContext::new("out.aiff");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, audio.codecpar.codec_id);
        st.codecpar.codec_tag = audio.codecpar.codec_tag;
        st.codecpar.sample_rate = audio.codecpar.sample_rate;
        st.codecpar.ch_layout = audio.codecpar.ch_layout;
        st.codecpar.bits_per_coded_sample = audio.codecpar.bits_per_coded_sample;
        st.codecpar.block_align = audio.codecpar.block_align;
        st.metadata = audio.metadata.clone();
    }
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux header: {e}", f.name));
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p)
            .unwrap_or_else(|e| panic!("{} mux packet: {e}", f.name));
    }
    mux.write_trailer(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux trailer: {e}", f.name));
    let mut bytes = out.into_bytes();
    mux.patch_sizes(&mut bytes);
    if bytes != data {
        let diff_at = bytes
            .iter()
            .zip(data.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(bytes.len().min(data.len()));
        panic!(
            "{} mux mismatch: len {} vs oracle {}, first diff at {}: ours {:02x?} oracle {:02x?}",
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
fn oracle_stereo16le_aifc() {
    check_fixture(&FIXTURES[1]);
}

#[test]
fn oracle_stereo24_multipacket() {
    check_fixture(&FIXTURES[2]);
}

#[test]
fn oracle_multi51_chan() {
    check_fixture(&FIXTURES[3]);
}

#[test]
fn oracle_metadata_chunks() {
    check_fixture(&FIXTURES[4]);
}

#[test]
fn oracle_odd_s8_padding() {
    check_fixture(&FIXTURES[5]);
}
