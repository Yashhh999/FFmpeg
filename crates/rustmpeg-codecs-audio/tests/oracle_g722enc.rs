//! Oracle differential for the G.722 encoder: encode the embedded 16 kHz s16
//! PCM fixture with our encoder and compare byte-for-byte with the raw g722
//! stream produced by system ffmpeg 9.1 (generated offline; no ffmpeg needed
//! at test time). Also checks the odd-frame tail handling and a decode
//! roundtrip sanity check.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::g722::{G722Decoder, G722Encoder};
use rustmpeg_util::{AVBuffer, AVFrame, AV_SAMPLE_FMT_S16};

fn hex(s: &str) -> Vec<u8> {
    let s: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    s.chunks_exact(2)
        .map(|c| {
            let d = |b: u8| (b as char).to_digit(16).unwrap() as u8;
            (d(c[0]) << 4) | d(c[1])
        })
        .collect()
}

fn s16(s: &str) -> Vec<i16> {
    hex(s).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

fn frame(samples: &[i16]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = samples.len() as i32;
    f.channels = 1;
    f.sample_rate = 16000;
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    f.linesize[0] = bytes.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&bytes));
    f
}

fn params() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_G722);
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = 16000;
    par.ch_layout = ChannelLayout { mask: 0x4, nb_channels: 1 };
    par
}

fn encode(enc: &mut G722Encoder, samples: &[i16]) -> Vec<u8> {
    enc.send_frame(Some(&frame(samples))).unwrap();
    let pkt = enc.receive_packet().unwrap();
    pkt.data().to_vec()
}

/// 440 Hz sine at 16 kHz, 320 samples (one 20 ms frame).
const PCM320: &str = concat!(
        "0000c0026b05ed07320a2a0cc50df60eb60fff0fcd0f220f050e7c0c940a5c08e4053e038100bffd0ffb84f833f62bf47ff239f164f005f021f0b6f0bff135f3",
        "0cf537f7a6f944fcfffec1017604090766097c0b3b0d940e7e0ff20fed0f6e0f7a0e170d500b3309d00639048201bffe06fc6bf903f7def40ff3a3f1a4f01af0",
        "09f072f051f1a1f257f465f6bdf84bfbfefdc0007d031f069208c40aa40c230e370fd60ffd0faa0fe00ea40d000c010ab5072f058102c0ff01fd59fadcf79df5",
        "adf31bf2f3f03ef001f03ef0f3f01bf2acf39cf5dbf758fa00fdc0ff80022e05b407000aff0ba30ddf0eaa0ffd0fd60f370f230ea40cc40a93081f067d03c100",
        "fffd4cfbbdf866f657f4a2f252f172f009f01af0a3f0a2f10ff3def402f76bf905fcbefe81013804cf063209500b160d790e6e0fed0ff30f7f0f950e3b0d7d0b",
        "67090a077704c201fffe45fca6f938f70df535f3bff1b6f021f005f063f039f17ef22bf432f684f80efbbefd80003e03e3055b08940a7c0c040e220fcd0fff0f",
        "b70ff70ec50d2a0c330aed076c05c102000040fd95fa13f8cef5d6f33bf20af14af001f033f0def0fbf184f36cf5a4f71cfac2fc7fff4102f1047c07cd09d50b",
        "810dc70e9c0ffb0fdf0f4a0f410ecb0cf40ac9085a06bc0301013ffe8afbf7f89af684f4c5f26cf182f00ef013f092f086f1e9f2b0f4cdf630f9c7fb7efe4101",
        "fa039506fd08220bf10c5d0e5c0fe60ff70f8e0faf0e5f0da90b9b094307b504020240ff83fce1f96ef73cf55cf3ddf1c9f02af003f056f020f15cf200f4fff5",
        "4bf8d1fa7ffd4000ff02a7052408630a530ce50d0d0fc20fff0fc20f0d0fe50d540c640a2508a8050003400080fdd2fa4cf800f601f45df221f156f003f02af0"
    );

/// ffmpeg's raw g722 output for PCM320.
const ENC320: &str = concat!(
        "fadb329b2795a0a0a0e0e1ec71f7fed9d5d2d2539699ddfcf6f3f1b0f072f6bbdedbd895d454d69afefbb8f3f2f171f3b8fbdeda98d454d496dcdebaf6f4f0ef",
        "7374b5fb9edcd6d6d5d596dbdffaf8f3f3f2f171b6f9bfdbda96d4d399d7fedef8f4f0f0ef76b4f6bfddda95d5d4d496defebcf4f1f1f0f073bafbdc99d8d3d7",
        "97d9d89ef9f7f5eff5ef77b7fcfa98d7d9d399d5da9efafbb5f0f0eff8f2fcfa"
    );

/// ffmpeg's second packet for the same 320-sample frame encoded twice.
const ENC320_FRAME2: &str = "9b1c911a902ab30faa79f2f57cdf73d6ded8d459ddd7f9dff8f2f8f1f2f7f9b6dd5edcd39dd4d4dc5cdff3fdb1b0f175f4b9fddfdbd7d8d29adadddef6faf1f1f274b1bbfede9dd5d6d798d4dddff6faf4eff772b3bef8fa95dbdad29ed7dedff7deeef9f071b8b6fcbedadcd2de96dcd6f6dbf0f7faf2f475b79abaddd7be52dc9bfb97f0fdf574f1fff39cfcf9d8d5dfd99afddab9f7fbf8aedfefdbf6dbfb";

#[test]
fn g722_64k_byte_exact() {
    let pcm = s16(PCM320);
    assert_eq!(pcm.len(), 320);
    let mut enc = G722Encoder::new();
    enc.open(&params()).unwrap();
    let got = encode(&mut enc, &pcm);
    assert_eq!(got, hex(ENC320), "g722 encoder output differs from ffmpeg");
    assert_eq!(got.len(), 160);
}

#[test]
fn g722_odd_frame_byte_exact() {
    // 321 samples: ffmpeg encodes 320 samples then duplicates the last one.
    let pcm = s16(&(PCM320.to_string() + "c9f0"));
    let pcm = pcm[..321].to_vec();
    let mut enc = G722Encoder::new();
    enc.open(&params()).unwrap();
    let got = encode(&mut enc, &pcm);
    assert_eq!(got.len(), 161);
    let even = hex(ENC320);
    assert_eq!(&got[..160], &even[..]);
    assert_eq!(got[160], 0xdb, "odd tail byte");
}

/// Normalized cross-correlation of the decoded signal against the input at
/// the best lag (the G.722 QMF introduces a delay; the codec is lossy).
fn best_correlation(input: &[i16], decoded: &[i16]) -> f64 {
    let mut best = 0.0f64;
    for lag in 0..48usize {
        let n = input.len().min(decoded.len().saturating_sub(lag));
        if n < 128 {
            continue;
        }
        let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let x = input[i] as f64;
            let y = decoded[i + lag] as f64;
            num += x * y;
            da += x * x;
            db += y * y;
        }
        if da > 0.0 && db > 0.0 {
            best = best.max(num / (da * db).sqrt());
        }
    }
    best
}

#[test]
fn g722_roundtrip_sanity() {
    let pcm = s16(PCM320);
    let mut enc = G722Encoder::new();
    enc.open(&params()).unwrap();
    let bits = encode(&mut enc, &pcm);

    let mut dec = G722Decoder::new();
    dec.open(&params()).unwrap();
    dec.send_packet(Some(&rustmpeg_util::AVPacket::new(&bits))).unwrap();
    let f = dec.receive_frame().unwrap();
    let plane = f.plane(0);
    let decoded: Vec<i16> = plane.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(decoded.len(), 320);
    let corr = best_correlation(&pcm, &decoded);
    assert!(corr > 0.95, "roundtrip correlation too low: {corr}");
}


#[test]
fn g722_multi_frame_state_continuity() {
    // Two consecutive 320-sample frames of the same PCM: the second packet
    // must equal ffmpeg's second packet (QMF and band state carry over).
    let pcm = s16(PCM320);
    let mut enc = G722Encoder::new();
    enc.open(&params()).unwrap();
    let p1 = encode(&mut enc, &pcm);
    let p2 = encode(&mut enc, &pcm);
    assert_eq!(p1, hex(ENC320));
    assert_eq!(p2, hex(ENC320_FRAME2));
}