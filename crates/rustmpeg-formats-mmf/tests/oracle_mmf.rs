//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build).
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time with:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=<rate>:duration=<d>" \
//!        -ac <ch> -c:a pcm_s16le in.wav
//! ffmpeg -i in.wav -c:a adpcm_yamaha [-strict -2] -f mmf out.mmf
//! ```
//!
//! `aspi_variant.mmf` is hand-assembled (the MMF muxer never writes `AspI`):
//! it inserts an `AspI` chunk before `Awa` in `mono8000_01.mmf` and fixes the
//! `ATR`/`MMMD` size fields; ffprobe 9.1 decodes it like the original with
//! `pos` shifted by 11. `mono8000_01_bitexact.mmf` comes from
//! `ffmpeg -i mono8000_01.mmf -c copy -fflags +bitexact -f mmf`.
//!
//! Expected stream/packet values below are ffprobe 9.1 output for those
//! files. At dev time `ffmpeg -i fixture -c copy [-strict -2] -f mmf out.mmf`
//! reproduced every fixture byte-for-byte, so the mux assertions compare our
//! output against the embedded oracle bytes directly.
//!
//! Stream `start_time`/`duration` are `AV_NOPTS_VALUE`: `mmf_read_header`
//! never sets them (ffprobe's `duration_ts` comes from
//! `avformat_find_stream_info`, which is outside this crate).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{flags, AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mmf::{
    layout_masks, MmfDemuxer, MmfMuxer, FF_COMPLIANCE_EXPERIMENTAL,
};
use rustmpeg_util::{
    pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF,
};

/// `(size, pts, duration, pos)`.
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    /// Oracle bytes for the re-muxed output (usually the fixture itself).
    remux_hex: &'static str,
    /// Stereo muxing needs `-strict -2` / `FF_COMPLIANCE_EXPERIMENTAL`.
    strict: bool,
    bitexact: bool,
    sample_rate: i32,
    channels: i32,
    bit_rate: i64,
    packets: &'static [Pkt],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono8000_01.mmf",
        hex: "tests/fixtures/mono8000_01.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 92)],
    },
    Fixture {
        name: "mono8000_2s.mmf",
        hex: "tests/fixtures/mono8000_2s.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_2s.mmf.hex",
        strict: false,
        bitexact: false,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(4096, 0, 8192, 92), (4096, 8192, 8192, 4188)],
    },
    Fixture {
        name: "mono8000_25s.mmf",
        hex: "tests/fixtures/mono8000_25s.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_25s.mmf.hex",
        strict: false,
        bitexact: false,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[
            (4096, 0, 8192, 92),
            (4096, 8192, 8192, 4188),
            (2048, 16384, 4096, 8284),
        ],
    },
    Fixture {
        name: "stereo8000_01.mmf",
        hex: "tests/fixtures/stereo8000_01.mmf.hex",
        remux_hex: "tests/fixtures/stereo8000_01.mmf.hex",
        strict: true,
        bitexact: false,
        sample_rate: 8000,
        channels: 2,
        bit_rate: 32000,
        packets: &[(1024, 0, 1024, 92)],
    },
    Fixture {
        name: "mono44100_01.mmf",
        hex: "tests/fixtures/mono44100_01.mmf.hex",
        remux_hex: "tests/fixtures/mono44100_01.mmf.hex",
        strict: false,
        bitexact: false,
        sample_rate: 44100,
        channels: 1,
        bit_rate: 176_400,
        packets: &[(3072, 0, 6144, 92)],
    },
    Fixture {
        name: "mono11025_02.mmf",
        hex: "tests/fixtures/mono11025_02.mmf.hex",
        remux_hex: "tests/fixtures/mono11025_02.mmf.hex",
        strict: false,
        bitexact: false,
        sample_rate: 11025,
        channels: 1,
        bit_rate: 44100,
        packets: &[(2048, 0, 4096, 92)],
    },
    Fixture {
        name: "aspi_variant.mmf",
        hex: "tests/fixtures/aspi_variant.mmf.hex",
        // Hand-assembled input: re-muxing drops the AspI chunk, yielding the
        // canonical file.
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 103)],
    },
    Fixture {
        name: "mono8000_01_bitexact.mmf",
        hex: "tests/fixtures/mono8000_01_bitexact.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01_bitexact.mmf.hex",
        strict: false,
        bitexact: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 83)],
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

fn layout(channels: i32) -> rustmpeg_codec_core::codec_par::ChannelLayout {
    match channels {
        1 => rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: layout_masks::MONO,
            nb_channels: 1,
        },
        2 => rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: layout_masks::STEREO,
            nb_channels: 2,
        },
        n => rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
    }
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = MmfDemuxer::new();

    assert_eq!(demux.probe(&data), 100, "{} probe", f.name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_YAMAHA, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_tag, 0, "{} tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{} ch", f.name);
    assert_eq!(st.codecpar.ch_layout, layout(f.channels), "{} layout", f.name);
    assert_eq!(st.codecpar.bits_per_coded_sample, 4, "{} bits", f.name);
    assert_eq!(st.codecpar.block_align, 0, "{} ba", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(st.time_base, AVRational::new(1, f.sample_rate), "{} tb", f.name);
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start", f.name);
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{} duration", f.name);
    assert_eq!(st.metadata.len(), 0, "{} metadata", f.name);

    // Packet-by-packet parity with ffprobe.
    let tb = ctx.streams[0].time_base;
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
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.time_base, tb, "{} pkt {i} tb", f.name);
        packets.push(p.data().to_vec());
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // Re-mux and require byte-identical output to the oracle.
    let mut out = MemoryIo::new_writable();
    let mut mux = MmfMuxer::new();
    if f.strict {
        mux.strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
    }
    let mut mctx = AVFormatContext::new("out.mmf");
    if f.bitexact {
        mctx.flags |= flags::BITEXACT;
    }
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_YAMAHA);
        st.codecpar.sample_rate = f.sample_rate;
        st.codecpar.ch_layout = layout(f.channels);
    }
    mux.write_header(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux header: {e}", f.name));
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(p))
            .unwrap_or_else(|e| panic!("{} mux pkt: {e}", f.name));
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch(&mut bytes);
    let oracle = load_hex(f.remux_hex);
    assert_eq!(bytes, oracle, "{}", diff_report(f.name, &bytes, &oracle));
}

#[test]
fn oracle_mmf_mono8000() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_mmf_multipacket() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_mmf_multipacket_tail_and_varlength() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_mmf_stereo() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_mmf_44100() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_mmf_11025() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_mmf_aspi_skipped_chunk() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_mmf_bitexact_version() {
    check(&FIXTURES[7]);
}
