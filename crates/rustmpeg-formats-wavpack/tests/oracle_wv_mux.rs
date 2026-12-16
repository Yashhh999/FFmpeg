//! Oracle differential for the WavPack muxer (`libavformat/wvenc.c`).
//!
//! Fixtures are real ffmpeg 9.1 outputs encoded with `-c:a wavpack`.  The
//! `ref_*` files are `ffmpeg -i in.wv -c copy -fflags +bitexact -f wv
//! ref.wv`; the test demuxes each input with the existing WavPack demuxer,
//! muxes with the new muxer and requires the result to match byte for byte.
//! `wv_streaming.wv` is `wv_mono16.wv` with the first block's total-samples
//! field patched to 0xFFFFFFFF (as a streaming encoder leaves it), so the
//! trailer patch at offset 12 is exercised: its reference equals the
//! original non-streaming file.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_wavpack::{WavpackDemuxer, WavpackMuxer};
use rustmpeg_util::{AVPacket, AVERROR_EOF};

const MONO16: &[u8] = include_bytes!("data/wv_mono16.wv");
const REF_MONO16: &[u8] = include_bytes!("data/ref_wv_mono16.wv");
const STEREO24: &[u8] = include_bytes!("data/wv_stereo24.wv");
const REF_STEREO24: &[u8] = include_bytes!("data/ref_wv_stereo24.wv");
const STREAMING: &[u8] = include_bytes!("data/wv_streaming.wv");
const REF_STREAMING: &[u8] = include_bytes!("data/ref_wv_streaming.wv");
const SURROUND: &[u8] = include_bytes!("data/wv_6ch.wv");
const REF_SURROUND: &[u8] = include_bytes!("data/ref_wv_6ch.wv");

/// Demux `input` and mux every packet.  `patch` applies
/// `wv_write_trailer`'s seek-back update of the total-samples field, which
/// the caller performs because `AvioWrite` is write-only in this port.
fn remux(input: &[u8], patch: bool) -> (Vec<u8>, WavpackMuxer) {
    let mut demux = WavpackDemuxer::new();
    let mut dctx = AVFormatContext::new("in.wv");
    let mut io = MemoryIo::from_slice(input);
    demux.read_header(&mut dctx, &mut io).unwrap();

    let mut mux = WavpackMuxer::new();
    let mut mctx = AVFormatContext::new("out.wv");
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
    let mut bytes = out.into_bytes();
    if patch {
        assert!(mux.patch_samples(&mut bytes));
    }
    (bytes, mux)
}

fn check(input: &[u8], reference: &[u8], samples: u64) {
    let (out, mux) = remux(input, true);
    assert_eq!(mux.samples(), samples);
    assert_eq!(out.len(), reference.len(), "muxed size differs");
    assert_eq!(out, reference, "muxed bytes differ from ffmpeg");
}

#[test]
fn wv_mono16_remux_is_byte_identical() {
    check(MONO16, REF_MONO16, 11025);
}

#[test]
fn wv_stereo24_remux_is_byte_identical() {
    check(STEREO24, REF_STEREO24, 12000);
}

#[test]
fn wv_6ch_remux_is_byte_identical() {
    // Multichannel: each packet groups several blocks (INITIAL..FINAL);
    // only the first block's sample count feeds the trailer patch.
    check(SURROUND, REF_SURROUND, 8820);
}

#[test]
fn wv_streaming_total_samples_patch() {
    // The patched input carries 0xFFFFFFFF in the first block header...
    assert_eq!(&STREAMING[12..16], &[0xFF; 4]);
    let (unpatched, mux) = remux(STREAMING, false);
    assert_eq!(mux.samples(), 11025);
    assert_eq!(&unpatched[12..16], &[0xFF; 4]);
    // ...and the trailer patch restores the summed count, reproducing the
    // original file exactly (as ffmpeg's remux does).
    let (patched, _) = remux(STREAMING, true);
    assert_eq!(&patched[12..16], &11025u32.to_le_bytes());
    assert_eq!(patched, REF_STREAMING);
    assert_eq!(REF_STREAMING, MONO16);
}

#[test]
fn wv_muxer_rejects_invalid_packets() {
    let mut mux = WavpackMuxer::new();
    let mut ctx = AVFormatContext::new("o.wv");
    {
        let st = ctx.new_stream();
        st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
            rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_WAVPACK,
        );
    }
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    // Too short.
    assert_eq!(
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 10])),
        Err(-22)
    );
    // 32 bytes but not a WavPack block.
    assert_eq!(
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 32])),
        Err(-22)
    );
    // Valid header with zero samples accumulates nothing.
    let mut zero_samples = MONO16[..32].to_vec();
    zero_samples[20..24].copy_from_slice(&0u32.to_le_bytes());
    mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&zero_samples))
        .unwrap();
    assert_eq!(mux.samples(), 0);
    let mut bytes = io.into_bytes();
    assert!(!mux.patch_samples(&mut bytes));
}

#[test]
fn wv_muxer_patch_needs_16_bytes() {
    let mux = WavpackMuxer::new();
    let mut short = [0u8; 8];
    assert!(!mux.patch_samples(&mut short));
}
