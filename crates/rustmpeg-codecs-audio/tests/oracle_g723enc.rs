//! Oracle differential for the G.723.1 encoder: encode the embedded s16 mono
//! 8 kHz PCM fixtures with our encoder and compare byte-for-byte with the
//! packets produced by system ffmpeg 9.1 (generated offline; no ffmpeg needed
//! at test time).
//!
//! Fixtures are deterministic multitone + noise, 240 / 960 / 1200 samples
//! (1, 4 and 5 frames of 240). ffmpeg was run as
//! `ffmpeg -f s16le -ar 8000 -ac 1 -i in.pcm -c:a g723_1 -b:a 6300 -f g723_1 out.bin`.
//! The 6.3 kbit/s mode is the only mode the upstream encoder implements;
//! `-b:a 5300` is rejected with "Use bitrate 6300 instead of 5300" /
//! AVERROR_PATCHWELCOME, which the open() test checks.
//!
//! Also decodes our packets with the existing G.723.1 decoder and checks the
//! reconstruction correlates with the input.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G723_1;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::g723_1::{G723Decoder, G723Encoder};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_PATCHWELCOME, AV_SAMPLE_FMT_S16};

fn params(bit_rate: i64) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_G723_1);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 8000;
    par.bit_rate = bit_rate;
    par.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
    par
}

fn frame(samples: &[i16]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = samples.len() as i32;
    f.channels = 1;
    f.sample_rate = 8000;
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    f.linesize[0] = bytes.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&bytes));
    f
}

fn s16(pcm: &[u8]) -> Vec<i16> {
    pcm.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

/// Encode in 240-sample frames (the encoder's frame size) and concatenate.
fn encode_all(enc: &mut G723Encoder, pcm: &[i16]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in pcm.chunks(240) {
        enc.send_frame(Some(&frame(chunk))).unwrap();
        out.extend_from_slice(enc.receive_packet().unwrap().data());
    }
    out
}

fn check(pcm_bytes: &[u8], reference: &[u8]) {
    let pcm = s16(pcm_bytes);
    let mut enc = G723Encoder::new();
    enc.open(&params(6300)).unwrap();
    let got = encode_all(&mut enc, &pcm);
    assert_eq!(got.len(), reference.len(), "encoded size");
    if got != reference {
        let at = got.iter().zip(reference).position(|(a, b)| a != b).unwrap();
        panic!(
            "g723_1 encoder output differs from ffmpeg at byte {at} (packet {}): got {:02x} want {:02x}\n  got: {:02x?}\n want: {:02x?}",
            at / 24,
            got[at],
            reference[at],
            &got[..got.len().min(48)],
            &reference[..reference.len().min(48)]
        );
    }
}

#[test]
fn g723_one_frame_byte_exact() {
    check(
        include_bytes!("g723enc_s16_mono_240.pcm"),
        include_bytes!("g723enc_s16_mono_240.ref"),
    );
}

#[test]
fn g723_four_frames_byte_exact() {
    check(
        include_bytes!("g723enc_s16_mono_960.pcm"),
        include_bytes!("g723enc_s16_mono_960.ref"),
    );
}

#[test]
fn g723_five_frames_byte_exact() {
    check(
        include_bytes!("g723enc_s16_mono_1200.pcm"),
        include_bytes!("g723enc_s16_mono_1200.ref"),
    );
}

#[test]
fn g723_encode_decode_roundtrip() {
    let pcm = s16(include_bytes!("g723enc_s16_mono_960.pcm"));
    let reference = include_bytes!("g723enc_s16_mono_960.ref");
    let mut enc = G723Encoder::new();
    enc.open(&params(6300)).unwrap();
    let encoded = encode_all(&mut enc, &pcm);
    assert_eq!(&encoded[..], &reference[..]);

    let mut dec = G723Decoder::new();
    dec.open(&params(6300)).unwrap();
    let mut decoded = Vec::new();
    for pkt in encoded.chunks(24) {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples as usize, 240);
        let plane = f.plane(0);
        decoded.extend(plane.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
    }
    assert_eq!(decoded.len(), pcm.len());

    // Lossy CELP with a synthesis delay: check the best normalized
    // correlation over a lag window is meaningful.
    let mut best = 0.0f64;
    for lag in 0..200usize {
        let n = pcm.len().min(decoded.len().saturating_sub(lag));
        if n < 240 {
            continue;
        }
        let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let x = pcm[i] as f64;
            let y = decoded[i + lag] as f64;
            num += x * y;
            da += x * x;
            db += y * y;
        }
        if da > 0.0 && db > 0.0 {
            best = best.max(num / (da * db).sqrt());
        }
    }
    assert!(best > 0.5, "roundtrip correlation too low: {best}");
}

#[test]
fn g723_open_rejects_5300() {
    let mut enc = G723Encoder::new();
    assert_eq!(enc.open(&params(5300)).unwrap_err(), AVERROR_PATCHWELCOME);
    // AVERROR_PATCHWELCOME = -MKTAG('P','A','W','E'), same value ffmpeg exits with.
    assert_eq!(AVERROR_PATCHWELCOME, -1163346256);
    assert_eq!(enc.open(&params(1234)).unwrap_err(), -22);
    let mut par = params(6300);
    par.sample_rate = 16000;
    assert_eq!(enc.open(&par).unwrap_err(), -22);
}
