//! Byte-identical oracle test against FFmpeg 9.1 for the OMA (Sony OpenMG)
//! muxer (`libavformat/omaenc.c`).
//!
//! References under `tests/oma_mux/` were captured at dev time by remuxing a
//! crafted OMA file through the system ffmpeg 9.1 demuxer/muxer with
//! `-fflags +bitexact -flags +bitexact -map_metadata -1`:
//!
//! * `<name>.oma.hex` - exact muxer output (empty ID3v2.3 "ea3" tag with
//!   10 padding bytes, 96-byte EA3 header, raw packets).
//! * `<name>.pkt.hex` - packet payloads fed to the muxer.
//!
//! The muxer must reproduce the reference bytes exactly.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ATRAC3, AV_CODEC_ID_ATRAC3P, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_formats_raw::OmaMuxer;
use rustmpeg_util::AVPacket;

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

#[derive(Clone, Copy)]
struct Fixture {
    name: &'static str,
    reference: &'static str,
    packets: &'static str,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    block_align: i32,
    /// ATRAC3 joint-stereo flag (extradata[6]); ignored for ATRAC3+.
    jsflag: u16,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "oma_a3_js0",
        reference: "tests/oma_mux/oma_a3_js0.oma.hex",
        packets: "tests/oma_mux/oma_a3_js0.pkt.hex",
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        block_align: 192,
        jsflag: 0,
    },
    Fixture {
        name: "oma_a3_js1",
        reference: "tests/oma_mux/oma_a3_js1.oma.hex",
        packets: "tests/oma_mux/oma_a3_js1.pkt.hex",
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        block_align: 192,
        jsflag: 1,
    },
    Fixture {
        name: "oma_a3p_st",
        reference: "tests/oma_mux/oma_a3p_st.oma.hex",
        packets: "tests/oma_mux/oma_a3p_st.pkt.hex",
        codec_id: AV_CODEC_ID_ATRAC3P,
        codec_tag: 1,
        sample_rate: 44100,
        channels: 2,
        block_align: 192,
        jsflag: 0,
    },
    Fixture {
        name: "oma_a3p_mono",
        reference: "tests/oma_mux/oma_a3p_mono.oma.hex",
        packets: "tests/oma_mux/oma_a3p_mono.pkt.hex",
        codec_id: AV_CODEC_ID_ATRAC3P,
        codec_tag: 1,
        sample_rate: 48000,
        channels: 1,
        block_align: 64,
        jsflag: 0,
    },
];

/// The 14-byte WAV-style ATRAC3 extradata omadec.c fakes.
fn atrac3_extradata(sample_rate: i32, jsflag: u16) -> Vec<u8> {
    let mut e = vec![0u8; 14];
    e[0..2].copy_from_slice(&1u16.to_le_bytes());
    e[2..6].copy_from_slice(&(sample_rate as u32).to_le_bytes());
    e[6..8].copy_from_slice(&jsflag.to_le_bytes());
    e[8..10].copy_from_slice(&jsflag.to_le_bytes());
    e[10..12].copy_from_slice(&1u16.to_le_bytes());
    e
}

fn make_ctx(f: &Fixture) -> AVFormatContext {
    let mut ctx = AVFormatContext::new(f.name);
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = f.codec_id;
    st.codecpar.codec_tag = f.codec_tag;
    st.codecpar.sample_rate = f.sample_rate;
    st.codecpar.ch_layout.nb_channels = f.channels;
    st.codecpar.block_align = f.block_align;
    if f.codec_id == AV_CODEC_ID_ATRAC3 {
        st.codecpar.extradata = atrac3_extradata(f.sample_rate, f.jsflag);
    }
    ctx
}

#[test]
fn oracle_oma_mux_byte_identical() {
    for f in FIXTURES {
        let reference = load_hex(f.reference);
        let packets = load_hex(f.packets);
        let mut ctx = make_ctx(f);
        let mut mux = OmaMuxer::new();
        let mut io = MemoryIo::new_writable();

        mux.write_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));
        for (i, chunk) in packets.chunks(f.block_align as usize).enumerate() {
            let pkt = AVPacket::new(chunk);
            mux.write_packet(&mut ctx, &mut io, &pkt)
                .unwrap_or_else(|e| panic!("{}: packet {i} error {e}", f.name));
        }
        mux.write_trailer(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: trailer error {e}", f.name));

        let out = io.into_bytes();
        assert_eq!(out.len(), reference.len(), "{}: output size", f.name);
        assert_eq!(out, reference, "{}: output bytes", f.name);
    }
}

#[test]
fn oma_mux_parameter_errors() {
    let base = Fixture {
        name: "err",
        reference: "",
        packets: "",
        codec_id: AV_CODEC_ID_ATRAC3,
        codec_tag: 0,
        sample_rate: 44100,
        channels: 2,
        block_align: 192,
        jsflag: 0,
    };

    // Unsupported sample rate: rejected before anything is written.
    let mut f = base;
    f.sample_rate = 12345;
    let mut ctx = make_ctx(&f);
    let mut io = MemoryIo::new_writable();
    assert_eq!(OmaMuxer::new().write_header(&mut ctx, &mut io), Err(-22));
    assert!(io.as_bytes().is_empty(), "rate error writes nothing");

    // ATRAC3 requires 2 channels and 10/14-byte extradata; the ID3 tag and the
    // fixed EA3 prefix (52 bytes) are already written when these fail.
    for (channels, extradata_len) in [(1, 14), (2, 12)] {
        let mut f = base;
        f.channels = channels;
        let mut ctx = make_ctx(&f);
        if extradata_len != 14 {
            ctx.streams[0].codecpar.extradata = vec![0u8; extradata_len];
        }
        let mut io = MemoryIo::new_writable();
        assert_eq!(OmaMuxer::new().write_header(&mut ctx, &mut io), Err(-22));
        assert_eq!(io.as_bytes().len(), 52, "partial header written");
        assert_eq!(&io.as_bytes()[..10], b"ea3\x03\x00\x00\x00\x00\x00\x0a");
        assert_eq!(&io.as_bytes()[20..24], b"EA3\0");
    }

    // Unknown codec tag.
    let mut f = base;
    f.codec_tag = 2;
    let mut ctx = make_ctx(&f);
    let mut io = MemoryIo::new_writable();
    assert_eq!(OmaMuxer::new().write_header(&mut ctx, &mut io), Err(-22));
    assert_eq!(io.as_bytes().len(), 52);

    // No streams.
    let mut ctx = AVFormatContext::new("empty");
    let mut io = MemoryIo::new_writable();
    assert_eq!(OmaMuxer::new().write_header(&mut ctx, &mut io), Err(-22));
    assert!(io.as_bytes().is_empty());
}

#[test]
fn oma_mux_rm_extradata_joint_stereo() {
    // 10-byte RM-style extradata: joint stereo when extradata[8] == 0x12.
    let mut ctx = AVFormatContext::new("rm");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_ATRAC3;
    st.codecpar.sample_rate = 44100;
    st.codecpar.ch_layout.nb_channels = 2;
    st.codecpar.block_align = 192;
    st.codecpar.extradata = vec![0u8; 10];
    st.codecpar.extradata[8] = 0x12;

    let mut io = MemoryIo::new_writable();
    OmaMuxer::new().write_header(&mut ctx, &mut io).unwrap();
    let bytes = io.into_bytes();
    let word = u32::from_be_bytes([bytes[52], bytes[53], bytes[54], bytes[55]]);
    assert_eq!(word & (1 << 17), 1 << 17, "joint stereo bit");
    assert_eq!(word & 0x3FF, 24, "block_align / 8");
}
