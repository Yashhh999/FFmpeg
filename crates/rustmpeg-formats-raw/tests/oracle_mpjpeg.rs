//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! multipart JPEG muxer ported from release/9.1 (`libavformat/mpjpeg.c`,
//! `ff_mpjpeg_muxer`).
//!
//! Fixtures under `tests/mpjpeg/`: two raw MJPEG frames (`mpjpeg_in.mjpg`,
//! with its real ffprobe 9.1 packet list) and the byte-exact
//! `ffmpeg -f mjpeg -i mpjpeg_in.mjpg -c copy -f mpjpeg` output
//! (`mpjpeg_out.mjpg`). The Rust muxer is fed the packets at the reference
//! positions/sizes and its output must match the ffmpeg file byte for byte.

mod common;

use common::{load_hex, Reference};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_formats_raw::MpjpegMuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::AVPacket;

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[test]
fn oracle_mpjpeg_mux() {
    let input = load_hex("tests/mpjpeg/mpjpeg_in.mjpg.hex");
    let expected = load_hex("tests/mpjpeg/mpjpeg_out.mjpg.hex");
    let r = Reference::parse("tests/mpjpeg/mpjpeg_in.mjpg.ffprobe.txt");
    assert_eq!(r.format_field("format_name"), Some("mjpeg"), "input format");
    assert_eq!(r.packets.len(), 2, "input packets");

    let mut ctx = AVFormatContext::new("mpjpeg_out.mjpg");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG;
        st.time_base = rustmpeg_util::AVRational::new(1, 25);
    }
    let mut mux = MpjpegMuxer::new();
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.format_name, "mpjpeg");
    assert_eq!(ctx.format_long_name, "MIME multipart JPEG");

    for (idx, rp) in r.packets.iter().enumerate() {
        let pos = rp.pos.unwrap() as usize;
        let frame = &input[pos..pos + rp.size];
        // The ffprobe packet boundaries are the real demuxer output.
        if let Some(hash) = &rp.data_hash {
            assert_eq!(md5_hex(frame), *hash, "pkt {idx} input hash");
        }
        let pkt = AVPacket::new(frame);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut io).unwrap();

    let out = io.into_bytes();
    assert_eq!(out.len(), expected.len(), "output size");
    assert_eq!(out, expected, "byte-exact mpjpeg output");
}
