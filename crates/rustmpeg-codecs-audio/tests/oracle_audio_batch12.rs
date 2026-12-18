//! Batch 12 oracle tests: Nellymoser encoder.
//!
//! The embedded PCM (raw f32le mono, 44.1 kHz) is fed to
//! [`NellymoserEncoder`] and every 64-byte packet must be byte-identical to
//! the system FFmpeg 9.1 `nellymoser` encoder run with `-cpuflags 0` (the C
//! av_tx MDCT path this crate ports):
//!
//!   ffmpeg -cpuflags 0 -f f32le -ar 44100 -ac 1 -i in.f32 \
//!          -c:a nellymoser -f flv out.flv
//!   ffmpeg -i out.flv -map 0:a -c copy -f data packets.bin
//!
//! Three vectors cover the frame paths: an exact multiple plus a partial
//! tail that marks the last frame, a partial tail below 128 samples that
//! needs a flush packet, and a single sub-frame input. Fixtures live under
//! `tests/nellymoserenc/`; the test never invokes ffmpeg.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_NELLYMOSER, AV_CODEC_ID_WMAV1, AV_CODEC_ID_WMAV2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::nellymoserenc::NellymoserEncoder;
use rustmpeg_codecs_audio::wmaenc::WmaEncoder;
use rustmpeg_util::{AVBuffer, AVFrame, AVERROR_EOF, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP};

fn unhex(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn enc_par() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_NELLYMOSER);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = 1;
    par.format = AV_SAMPLE_FMT_FLT;
    par
}

fn flt_frame(samples: &[u8]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_FLT;
    f.nb_samples = (samples.len() / 4) as i32;
    f.channels = 1;
    f.sample_rate = 44100;
    f.buf[0] = Some(AVBuffer::from_bytes(samples));
    f.linesize[0] = samples.len() as i32;
    f
}

fn drain(enc: &mut NellymoserEncoder) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.extend_from_slice(p.data()),
            Err(e) if e == AVERROR_EOF || e == AVERROR_EAGAIN => break,
            Err(e) => panic!("encoder error {e}"),
        }
    }
    out
}

fn encode_all(input: &[u8]) -> Vec<u8> {
    let mut enc = NellymoserEncoder::new();
    enc.open(&enc_par()).unwrap();
    let mut got = Vec::new();
    for chunk in input.chunks(256 * 4) {
        enc.send_frame(Some(&flt_frame(chunk))).unwrap();
        got.extend_from_slice(&drain(&mut enc));
    }
    enc.send_frame(None).unwrap();
    got.extend_from_slice(&drain(&mut enc));
    got
}

fn check(input_hex: &str, packets_hex: &str, label: &str) {
    let input = unhex(input_hex);
    let want = unhex(packets_hex);
    assert_eq!(input.len() % 4, 0);
    assert_eq!(want.len() % 64, 0);

    let got = encode_all(&input);

    assert_eq!(got.len(), want.len(), "{label}: packet byte count");
    for (i, (g, w)) in got.chunks(64).zip(want.chunks(64)).enumerate() {
        assert_eq!(
            g, w,
            "{label}: packet {i} differs from the ffmpeg 9.1 oracle"
        );
    }
}

#[test]
fn nellymoser_encoder_matches_oracle() {
    check(
        include_str!("nellymoserenc/input.hex"),
        include_str!("nellymoserenc/packets.hex"),
        "4000 samples (tail >= 128 marks the last frame)",
    );
}

#[test]
fn nellymoser_encoder_matches_oracle_flush() {
    check(
        include_str!("nellymoserenc/input2.hex"),
        include_str!("nellymoserenc/packets2.hex"),
        "1900 samples (tail < 128 needs a flush packet)",
    );
}

#[test]
fn nellymoser_encoder_matches_oracle_short() {
    check(
        include_str!("nellymoserenc/input3.hex"),
        include_str!("nellymoserenc/packets3.hex"),
        "100 samples (single sub-frame input)",
    );
}

#[test]
fn nellymoser_encoder_truncated_input_never_panics() {
    let mut enc = NellymoserEncoder::new();
    enc.open(&enc_par()).unwrap();

    // nb_samples claims 256 but the plane only holds 3 bytes.
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_FLT;
    f.nb_samples = 256;
    f.channels = 1;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0x12, 0x34, 0x56]));
    f.linesize[0] = 3;

    enc.send_frame(Some(&f)).unwrap();
    let p = enc.receive_packet().unwrap();
    assert_eq!(p.data().len(), 64);

    // nb_samples larger than the frame size is clamped, not trusted.
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_FLT;
    f.nb_samples = 100_000;
    f.channels = 1;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 16]));
    f.linesize[0] = 16;
    enc.send_frame(Some(&f)).unwrap();
    assert_eq!(enc.receive_packet().unwrap().data().len(), 64);

    enc.send_frame(None).unwrap();
    let _ = enc.receive_packet();
}

#[test]
fn nellymoser_encoder_rejects_bad_params() {
    let mut par = enc_par();
    par.ch_layout.nb_channels = 2;
    let mut enc = NellymoserEncoder::new();
    assert!(enc.open(&par).is_err());

    let mut par = enc_par();
    par.sample_rate = 12345;
    let mut enc = NellymoserEncoder::new();
    assert!(enc.open(&par).is_err());
}

// ---------------------------------------------------------------------------
// WMA v1/v2 encoder
// ---------------------------------------------------------------------------

fn wma_par(codec_id: i32, channels: i32, rate: i32, bit_rate: i64) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(channels, codec_id);
    par.sample_rate = rate;
    par.ch_layout.nb_channels = channels;
    par.format = AV_SAMPLE_FMT_FLTP;
    par.bit_rate = bit_rate;
    par
}

/// Encode raw interleaved f32le the way the ffmpeg CLI drives the encoder:
/// frame-sized chunks, the last one zero-padded (`pad_last_frame`), no drain
/// packet (release/9.1 has no `AV_CODEC_CAP_DELAY` for WMA).
fn wma_encode(input: &[u8], par: &AVCodecParameters) -> Vec<u8> {
    let channels = par.ch_layout.nb_channels as usize;
    let interleaved: Vec<f32> = input
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); channels];
    for s in interleaved.chunks(channels) {
        for (c, v) in s.iter().enumerate() {
            planes[c].push(*v);
        }
    }

    let mut enc = WmaEncoder::new();
    enc.open(par).unwrap();
    let frame_len = enc.frame_size() as usize;

    let mut out = Vec::new();
    let total = planes[0].len();
    let mut pos = 0usize;
    while pos < total {
        let n = (total - pos).min(frame_len);
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_FLTP;
        f.nb_samples = frame_len as i32;
        f.channels = channels as i32;
        f.sample_rate = par.sample_rate;
        for (c, plane) in planes.iter().enumerate() {
            let mut chunk: Vec<f32> = plane[pos..pos + n].to_vec();
            chunk.resize(frame_len, 0.0);
            let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
            f.buf[c] = Some(AVBuffer::from_bytes(&bytes));
        }
        enc.send_frame(Some(&f)).unwrap();
        out.extend_from_slice(&drain_wma(&mut enc));
        pos += n;
    }
    out
}

fn drain_wma(enc: &mut WmaEncoder) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.extend_from_slice(p.data()),
            Err(e) if e == AVERROR_EOF || e == AVERROR_EAGAIN => break,
            Err(e) => panic!("encoder error {e}"),
        }
    }
    out
}

fn check_wma(
    input_hex: &str,
    packets_hex: &str,
    codec_id: i32,
    channels: i32,
    rate: i32,
    bit_rate: i64,
    label: &str,
) {
    let input = unhex(input_hex);
    let want = unhex(packets_hex);
    let par = wma_par(codec_id, channels, rate, bit_rate);
    let got = wma_encode(&input, &par);
    assert_eq!(got.len(), want.len(), "{label}: packet byte count");
    let block = {
        let mut enc = WmaEncoder::new();
        enc.open(&par).unwrap();
        enc.block_align() as usize
    };
    for (i, (g, w)) in got.chunks(block).zip(want.chunks(block)).enumerate() {
        assert_eq!(
            g, w,
            "{label}: packet {i} differs from the ffmpeg 9.1 oracle"
        );
    }
}

#[test]
fn wma_v1_encoder_matches_oracle() {
    check_wma(
        include_str!("wmaenc/v1_st44_128k_in.hex"),
        include_str!("wmaenc/v1_st44_128k_pkts.hex"),
        AV_CODEC_ID_WMAV1,
        2,
        44100,
        128_000,
        "wmav1 stereo 44.1k 128k",
    );
}

#[test]
fn wma_v2_encoder_matches_oracle_noise_coding() {
    // 16 kHz mono keeps use_noise_coding=1, exercising the high-band bits.
    check_wma(
        include_str!("wmaenc/v2_m16_32k_in.hex"),
        include_str!("wmaenc/v2_m16_32k_pkts.hex"),
        AV_CODEC_ID_WMAV2,
        1,
        16000,
        32_000,
        "wmav2 mono 16k 32k",
    );
}

#[test]
fn wma_encoder_truncated_input_never_panics() {
    let par = wma_par(AV_CODEC_ID_WMAV2, 2, 44100, 128_000);
    let mut enc = WmaEncoder::new();
    enc.open(&par).unwrap();
    let frame_len = enc.frame_size() as usize;

    // nb_samples claims a full frame but the planes hold 3 bytes each.
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_FLTP;
    f.nb_samples = frame_len as i32;
    f.channels = 2;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0x12, 0x34, 0x56]));
    f.buf[1] = Some(AVBuffer::from_bytes(&[0x78, 0x9a]));
    enc.send_frame(Some(&f)).unwrap();
    let p = enc.receive_packet().unwrap();
    assert_eq!(p.data().len(), enc.block_align() as usize);
}
