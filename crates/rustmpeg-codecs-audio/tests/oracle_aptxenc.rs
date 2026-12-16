//! Oracle differential for the aptX / aptX HD encoders: encode the embedded
//! PCM fixtures with our encoder and compare byte-for-byte with the packet
//! payloads produced by system ffmpeg 9.1 (generated offline; this test needs
//! no ffmpeg).
//!
//! Fixtures: deterministic multitone + noise, stereo 48 kHz.
//!  - `aptxenc_s16_st_2048.pcm`: s16le interleaved, 2048 samples/ch (2 frames
//!    of 1024) -> aptx.
//!  - `aptxenc_s32_st_1024.pcm`: s32le interleaved (24-bit content), 1024
//!    samples/ch -> aptx.
//!  - `aptxenc_hd_s16_st_1536.pcm`: s16le interleaved, 1536 samples/ch
//!    (one full 1024 frame + a 512-sample tail) -> aptx_hd.
//!  - `aptxenc_hd_s32_st_1024.pcm`: s32le interleaved, 1024 samples/ch ->
//!    aptx_hd.
//!
//! ffmpeg was run as `ffmpeg -f s16le|s32le -ar 48000 -ac 2 -i in.pcm
//! -c:a aptx|aptx_hd -f aptx|aptx_hd out.bin`; the CLI feeds 1024-sample
//! frames and passes the final partial frame through unchanged.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APTX, AV_CODEC_ID_APTX_HD};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::aptx::{AptxDecoder, AptxEncoder};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P};

fn params(codec_id: i32, fmt: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, codec_id);
    par.format = fmt;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout { mask: 0x3, nb_channels: 2 };
    par
}

/// One frame from an interleaved PCM chunk (samples per channel `n`).
fn frame_packed(chunk: &[u8], fmt: i32, n: usize) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = fmt;
    f.nb_samples = n as i32;
    f.channels = 2;
    f.sample_rate = 48000;
    f.buf[0] = Some(AVBuffer::from_bytes(chunk));
    f.linesize[0] = chunk.len() as i32;
    f
}

/// One frame from interleaved PCM, split into planar planes.
fn frame_planar(chunk: &[u8], fmt: i32, n: usize) -> AVFrame {
    let bps = if fmt == AV_SAMPLE_FMT_S16P { 2 } else { 4 };
    let mut f = AVFrame::new();
    f.format = fmt;
    f.nb_samples = n as i32;
    f.channels = 2;
    f.sample_rate = 48000;
    for c in 0..2 {
        let mut plane = Vec::with_capacity(n * bps);
        for i in 0..n {
            let off = (i * 2 + c) * bps;
            plane.extend_from_slice(&chunk[off..off + bps]);
        }
        f.linesize[c] = plane.len() as i32;
        f.buf[c] = Some(AVBuffer::from_bytes(&plane));
    }
    f
}

/// Encode `pcm` in 1024-sample frames (the CLI's encoder frame size) and
/// concatenate the packet payloads.
fn encode_all(enc: &mut AptxEncoder, pcm: &[u8], fmt: i32, n_total: usize, planar: bool) -> Vec<u8> {
    let bps = if fmt == AV_SAMPLE_FMT_S16 || fmt == AV_SAMPLE_FMT_S16P { 2 } else { 4 };
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < n_total {
        let n = (n_total - pos).min(1024);
        let chunk = &pcm[pos * 2 * bps..(pos + n) * 2 * bps];
        let frame = if planar {
            frame_planar(chunk, fmt, n)
        } else {
            frame_packed(chunk, fmt, n)
        };
        enc.send_frame(Some(&frame)).unwrap();
        out.extend_from_slice(enc.receive_packet().unwrap().data());
        pos += n;
    }
    out
}

fn check(codec_id: i32, pcm: &[u8], reference: &[u8], fmt: i32, n_total: usize, planar: bool) {
    let mut enc = AptxEncoder::new(codec_id);
    enc.open(&params(codec_id, fmt)).unwrap();
    let got = encode_all(&mut enc, pcm, fmt, n_total, planar);
    assert_eq!(got.len(), reference.len(), "encoded size");
    if got != reference {
        let at = got.iter().zip(reference).position(|(a, b)| a != b).unwrap();
        panic!(
            "aptx encoder output differs from ffmpeg at byte {at}: got {:02x} want {:02x}",
            got[at], reference[at]
        );
    }
}

fn decode_roundtrip(codec_id: i32, reference: &[u8]) {
    let block = if codec_id == AV_CODEC_ID_APTX_HD { 6 } else { 4 };
    let mut dec = AptxDecoder::new();
    dec.open(&params(codec_id, AV_SAMPLE_FMT_S32P)).unwrap();
    let mut total = 0usize;
    let mut nonzero = 0usize;
    for pkt in reference.chunks(block * 7) {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples as usize, (pkt.len() / block) * 4);
        let p0 = f.plane(0);
        nonzero += p0.chunks_exact(4).filter(|c| c != &&[0, 0, 0, 0]).count();
        total += f.nb_samples as usize;
    }
    assert!(nonzero > total / 2, "decoded mostly silence ({nonzero}/{total})");
    assert_eq!(total, (reference.len() / block) * 4);
}

#[test]
fn aptx_s16_stereo_byte_exact() {
    check(
        AV_CODEC_ID_APTX,
        include_bytes!("aptxenc_s16_st_2048.pcm"),
        include_bytes!("aptxenc_s16_st_2048.ref"),
        AV_SAMPLE_FMT_S16,
        2048,
        false,
    );
}

#[test]
fn aptx_s16p_stereo_byte_exact() {
    check(
        AV_CODEC_ID_APTX,
        include_bytes!("aptxenc_s16_st_2048.pcm"),
        include_bytes!("aptxenc_s16_st_2048.ref"),
        AV_SAMPLE_FMT_S16P,
        2048,
        true,
    );
}

#[test]
fn aptx_s32_stereo_byte_exact() {
    check(
        AV_CODEC_ID_APTX,
        include_bytes!("aptxenc_s32_st_1024.pcm"),
        include_bytes!("aptxenc_s32_st_1024.ref"),
        AV_SAMPLE_FMT_S32,
        1024,
        false,
    );
}

#[test]
fn aptx_s32p_stereo_byte_exact() {
    check(
        AV_CODEC_ID_APTX,
        include_bytes!("aptxenc_s32_st_1024.pcm"),
        include_bytes!("aptxenc_s32_st_1024.ref"),
        AV_SAMPLE_FMT_S32P,
        1024,
        true,
    );
}

#[test]
fn aptx_hd_s16_stereo_partial_frame_byte_exact() {
    // 1536 samples/ch: the last frame has 512 samples (no padding) and still
    // produces 512/4 * 6 = 768 bytes.
    check(
        AV_CODEC_ID_APTX_HD,
        include_bytes!("aptxenc_hd_s16_st_1536.pcm"),
        include_bytes!("aptxenc_hd_s16_st_1536.ref"),
        AV_SAMPLE_FMT_S16,
        1536,
        false,
    );
}

#[test]
fn aptx_hd_s32_stereo_byte_exact() {
    check(
        AV_CODEC_ID_APTX_HD,
        include_bytes!("aptxenc_hd_s32_st_1024.pcm"),
        include_bytes!("aptxenc_hd_s32_st_1024.ref"),
        AV_SAMPLE_FMT_S32,
        1024,
        false,
    );
}

#[test]
fn aptx_decode_roundtrip() {
    decode_roundtrip(AV_CODEC_ID_APTX, include_bytes!("aptxenc_s16_st_2048.ref"));
    decode_roundtrip(AV_CODEC_ID_APTX_HD, include_bytes!("aptxenc_hd_s32_st_1024.ref"));
}

#[test]
fn aptx_open_rejects_non_stereo() {
    let mut par = params(AV_CODEC_ID_APTX, AV_SAMPLE_FMT_S16);
    par.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
    let mut enc = AptxEncoder::new(AV_CODEC_ID_APTX);
    assert!(enc.open(&par).is_err());
}
