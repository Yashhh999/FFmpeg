//! Oracle differential for the TTA muxer (`libavformat/ttaenc.c`).
//!
//! Fixtures are real ffmpeg 9.1 outputs encoded with `-c:a tta` (no
//! metadata).  Demuxing and remuxing them with `-f tta` reproduces the
//! input byte for byte in ffmpeg; the muxer here must do the same: 14-byte
//! header, total samples + header CRC32, seek-table CRC32 + sizes, then the
//! queued frames.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_TTA, AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_tta::{TtaDemuxer, TtaMuxer};
use rustmpeg_util::{AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

const MONO: &[u8] = include_bytes!("data/tta_mono.tta");
const STEREO: &[u8] = include_bytes!("data/tta_stereo.tta");
// Two frames: one full 46080-sample frame and a short 42120-sample last one,
// so the seek table has two entries and the last-frame track is exercised.
const LONG: &[u8] = include_bytes!("data/tta_long.tta");

fn remux(input: &[u8]) -> Vec<u8> {
    let mut demux = TtaDemuxer::new();
    let mut dctx = AVFormatContext::new("in.tta");
    let mut io = MemoryIo::from_slice(input);
    demux.read_header(&mut dctx, &mut io).unwrap();

    let mut mux = TtaMuxer::new();
    let mut mctx = AVFormatContext::new("out.tta");
    mctx.streams = dctx.streams.clone();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    loop {
        match demux.read_packet(&mut dctx, &mut io) {
            Ok(p) => mux.write_packet(&mut mctx, &mut out, &p).unwrap(),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    out.into_bytes()
}

#[test]
fn tta_mono_remux_is_byte_identical() {
    assert_eq!(remux(MONO), MONO);
}

#[test]
fn tta_stereo_remux_is_byte_identical() {
    assert_eq!(remux(STEREO), STEREO);
    // The 48 kHz frame size truncates: 48000 * 256 / 245 == 50155.
    assert_eq!(48000 * 256 / 245, 50155);
}

#[test]
fn tta_multiframe_remux_is_byte_identical() {
    assert_eq!(remux(LONG), LONG);
}

fn mux_ctx(codec_id: i32, sample_rate: i32) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("o.tta");
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
    st.codecpar.sample_rate = sample_rate;
    st.codecpar.ch_layout.nb_channels = 2;
    st.codecpar.bits_per_raw_sample = 16;
    ctx
}

#[test]
fn tta_muxer_rejects_unsupported_codec() {
    let mut mux = TtaMuxer::new();
    let mut ctx = mux_ctx(AV_CODEC_ID_PCM_S16LE, 44100);
    let mut io = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut io), Err(-22));
}

#[test]
fn tta_muxer_rejects_short_extradata() {
    let mut mux = TtaMuxer::new();
    let mut ctx = mux_ctx(AV_CODEC_ID_TTA, 44100);
    ctx.streams[0].codecpar.extradata = vec![0u8; 10];
    let mut io = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
}

#[test]
fn tta_muxer_rejects_large_sample_rate() {
    let mut mux = TtaMuxer::new();
    let mut ctx = mux_ctx(AV_CODEC_ID_TTA, 0x80_0000);
    let mut io = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut io), Err(-22));
}

#[test]
fn tta_muxer_rejects_two_non_default_frames() {
    let mut mux = TtaMuxer::new();
    let mut ctx = mux_ctx(AV_CODEC_ID_TTA, 44100);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let frame_size = 44100 * 256 / 245;
    let mut odd = AVPacket::new(&[0u8; 8]);
    odd.duration = i64::from(frame_size) - 1;
    mux.write_packet(&mut ctx, &mut io, &odd).unwrap();
    assert_eq!(
        mux.write_packet(&mut ctx, &mut io, &odd),
        Err(AVERROR_INVALIDDATA)
    );
}
