//! APAC oracle tests.
//!
//! FFmpeg release/9.1 has no APAC FATE samples (checked against the
//! fate-suite index and tests/ref/fate), so the oracle references here were
//! produced with system ffmpeg 9.1 through the raw APAC demuxer
//! (`libavformat/apac.c` header + 1024-byte packets), i.e. the real
//! `ff_apac_decoder` output. References are the native packed sample format
//! (`s16le` for > 8 bits, `u8` for 8 bits) and are compared sample-exactly.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APAC, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_codecs_audio::apac::ApacDecoder;
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_U8P, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket,
};

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn make_decoder(channels: i32, bits: i32) -> ApacDecoder {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APAC);
    par.ch_layout = ChannelLayout::from_mask(if channels == 1 { 0x4 } else { 0x3 });
    par.bits_per_coded_sample = bits;
    par.sample_rate = 48000;
    let mut d = ApacDecoder::new();
    d.open(&par).unwrap();
    d
}

fn drain_frames(d: &mut ApacDecoder, channels: i32, planes: &mut [Vec<u8>]) -> usize {
    let mut frames = 0;
    loop {
        match d.receive_frame() {
            Ok(f) => {
                frames += 1;
                assert_eq!(f.channels, channels);
                assert_eq!(f.sample_rate, 48000);
                for (ch, plane) in planes.iter_mut().enumerate() {
                    plane.extend_from_slice(f.plane(ch));
                }
            }
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => break,
            Err(e) => panic!("unexpected receive error {e}"),
        }
    }
    frames
}

/// Decode all packets (as fed by the raw demuxer) then drain, returning
/// per-channel plane bytes and the frame count.
fn decode_packets(pkts: &[Vec<u8>], channels: i32, bits: i32) -> (Vec<Vec<u8>>, usize) {
    let mut d = make_decoder(channels, bits);
    let mut planes: Vec<Vec<u8>> = vec![Vec::new(); channels as usize];
    let mut frames = 0;
    for data in pkts {
        let pkt = AVPacket::new(data);
        d.send_packet(Some(&pkt)).unwrap();
        frames += drain_frames(&mut d, channels, &mut planes);
    }
    d.send_packet(None).unwrap();
    frames += drain_frames(&mut d, channels, &mut planes);
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    (planes, frames)
}

fn decode_all(pkts_hex: &str, channels: i32, bits: i32) -> (Vec<Vec<u8>>, usize) {
    let pkts: Vec<Vec<u8>> = pkts_hex
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| hex_bytes(l))
        .collect();
    decode_packets(&pkts, channels, bits)
}

fn interleave(planes: &[Vec<u8>], channels: usize, wide: bool) -> Vec<u8> {
    let step = if wide { 2 } else { 1 };
    let n = planes.iter().map(|p| p.len() / step).min().unwrap_or(0);
    let mut out = Vec::with_capacity(n * channels * step);
    for i in 0..n {
        for p in planes.iter().take(channels) {
            out.extend_from_slice(&p[i * step..(i + 1) * step]);
        }
    }
    out
}

fn check(name: &str, pkts_hex: &str, ref_hex: &str, channels: i32, bits: i32) {
    let (planes, frames) = decode_all(pkts_hex, channels, bits);
    assert!(frames > 0, "{name}: no frames decoded");
    let wide = bits > 8;
    let got = interleave(&planes, channels as usize, wide);
    let want = hex_bytes(ref_hex);
    assert_eq!(got.len(), want.len(), "{name}: output length");
    if got != want {
        let step = if wide { 2 } else { 1 };
        let first = (0..got.len()).find(|&i| got[i] != want[i]).unwrap();
        let sample = first / (step * channels as usize);
        let ch = (first / step) % channels as usize;
        panic!(
            "{name}: mismatch at sample {sample} ch {ch} byte {first}: got {:02x?} want {:02x?}",
            &got[first..(first + step).min(got.len())],
            &want[first..(first + step).min(want.len())]
        );
    }
}

fn check_fmt(pkts_hex: &str, channels: i32, bits: i32) {
    let mut d = make_decoder(channels, bits);
    let pkt = AVPacket::new(&hex_bytes(pkts_hex.lines().next().unwrap()));
    d.send_packet(Some(&pkt)).unwrap();
    let f = d.receive_frame().unwrap();
    let want = if bits > 8 {
        AV_SAMPLE_FMT_S16P
    } else {
        AV_SAMPLE_FMT_U8P
    };
    assert_eq!(f.format, want);
    assert_eq!(f.channels, channels);
    assert_eq!(f.channel_layout, if channels == 1 { 0x4 } else { 0x3 });
}

#[test]
fn apac_mono16_sample_exact() {
    check(
        "apac_mono16",
        include_str!("apac/apac_mono16_pkts.hex"),
        include_str!("apac/apac_mono16_ref.hex"),
        1,
        16,
    );
    check_fmt(include_str!("apac/apac_mono16_pkts.hex"), 1, 16);
}

#[test]
fn apac_stereo16_sample_exact() {
    check(
        "apac_stereo16",
        include_str!("apac/apac_stereo16_pkts.hex"),
        include_str!("apac/apac_stereo16_ref.hex"),
        2,
        16,
    );
    check_fmt(include_str!("apac/apac_stereo16_pkts.hex"), 2, 16);
}

#[test]
fn apac_mono8_sample_exact() {
    check(
        "apac_mono8",
        include_str!("apac/apac_mono8_pkts.hex"),
        include_str!("apac/apac_mono8_ref.hex"),
        1,
        8,
    );
    check_fmt(include_str!("apac/apac_mono8_pkts.hex"), 1, 8);
}

#[test]
fn apac_stereo8_sample_exact() {
    check(
        "apac_stereo8",
        include_str!("apac/apac_stereo8_pkts.hex"),
        include_str!("apac/apac_stereo8_ref.hex"),
        2,
        8,
    );
}

#[test]
fn apac_stereo12_sample_exact() {
    check(
        "apac_stereo12",
        include_str!("apac/apac_stereo12_pkts.hex"),
        include_str!("apac/apac_stereo12_ref.hex"),
        2,
        12,
    );
}

#[test]
fn apac_mono9_sample_exact() {
    check(
        "apac_mono9",
        include_str!("apac/apac_mono9_pkts.hex"),
        include_str!("apac/apac_mono9_ref.hex"),
        1,
        9,
    );
}

#[test]
fn apac_stereo15_sample_exact() {
    check(
        "apac_stereo15",
        include_str!("apac/apac_stereo15_pkts.hex"),
        include_str!("apac/apac_stereo15_ref.hex"),
        2,
        15,
    );
}

#[test]
fn apac_truncated_stream_sample_exact() {
    check(
        "apac_trunc16",
        include_str!("apac/apac_trunc16_pkts.hex"),
        include_str!("apac/apac_trunc16_ref.hex"),
        2,
        16,
    );
}

#[test]
fn apac_packet_boundaries_do_not_change_output() {
    // The decoder buffers the bitstream across packets and carries the
    // bit offset (`skip`) and the interrupted channel/block state. Any
    // packet split must therefore produce the same sample sequence as the
    // 1024-byte demuxer split used for the oracle reference.
    let payload: Vec<u8> = include_str!("apac/apac_stereo16_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .flat_map(|l| hex_bytes(l))
        .collect();
    let want = hex_bytes(include_str!("apac/apac_stereo16_ref.hex"));
    for chunk in [1usize, 3, 7, 64, 1024, 4096] {
        let split: Vec<Vec<u8>> = payload.chunks(chunk).map(<[u8]>::to_vec).collect();
        let (planes, frames) = decode_packets(&split, 2, 16);
        assert!(frames > 0, "chunk {chunk}: no frames");
        assert_eq!(interleave(&planes, 2, true), want, "chunk size {chunk}");
    }
}

#[test]
fn apac_open_rejects_invalid_parameters() {
    for (channels, bits) in [(0, 16), (3, 16), (1, 7), (1, 17), (2, 0)] {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APAC);
        par.ch_layout.nb_channels = channels;
        par.bits_per_coded_sample = bits;
        let mut d = ApacDecoder::new();
        assert_eq!(
            d.open(&par).unwrap_err(),
            AVERROR_INVALIDDATA,
            "ch={channels} bits={bits}"
        );
    }
    // 1 and 2 channels, 8..=16 bits are accepted.
    for (channels, bits) in [(1, 8), (2, 8), (1, 16), (2, 16), (2, 9)] {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APAC);
        par.ch_layout.nb_channels = channels;
        par.bits_per_coded_sample = bits;
        let mut d = ApacDecoder::new();
        assert!(d.open(&par).is_ok(), "ch={channels} bits={bits}");
    }
}

#[test]
fn apac_invalid_bit_length_returns_invalid_data() {
    // 1 + 2 + 5 bits: code 2 -> bit_length = 18 (outside 0..=17).
    let payload: [u8; 5] = [0b1101_0010, 0, 0, 0, 0];
    let mut d = make_decoder(1, 16);
    assert_eq!(
        d.send_packet(Some(&AVPacket::new(&payload))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // The C decoder resets its buffered bitstream on this path.
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn apac_not_opened_is_invalid_data() {
    let mut d = ApacDecoder::new();
    assert_eq!(
        d.send_packet(Some(&AVPacket::new(&[0u8; 8]))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn apac_empty_packet_and_flush_semantics() {
    let mut d = make_decoder(2, 16);
    d.send_packet(Some(&AVPacket::new(&[]))).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    d.flush();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
}

// A tiny deterministic PRNG so the garbage tests need no dev-dependency.
struct Lcg(u64);

impl Lcg {
    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next_u8()).collect()
    }
}

#[test]
fn apac_garbage_never_panics() {
    let mut rng = Lcg(0x5eed_1234_abcd_9876);
    for bits in [8, 9, 12, 15, 16] {
        for channels in [1, 2] {
            for len in [0usize, 1, 2, 3, 7, 8, 15, 16, 31, 33, 64, 127, 257, 1024] {
                let data = rng.bytes(len);
                let mut d = make_decoder(channels, bits);
                // Errors are allowed; panics/hangs are not.
                let _ = d.send_packet(Some(&AVPacket::new(&data)));
                while d.receive_frame().is_ok() {}
                let _ = d.send_packet(None);
                while d.receive_frame().is_ok() {}
            }
        }
    }
}

#[test]
fn apac_truncated_valid_packets_never_panic() {
    let pkts = hex_bytes(
        include_str!("apac/apac_stereo16_pkts.hex")
            .lines()
            .next()
            .unwrap(),
    );
    for cut in 0..pkts.len() {
        let mut d = make_decoder(2, 16);
        let _ = d.send_packet(Some(&AVPacket::new(&pkts[..cut])));
        while d.receive_frame().is_ok() {}
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}

#[test]
fn apac_header_garbage_never_panics() {
    // Random bytes reinterpreted as codec parameters; open must reject or
    // initialize safely, never panic.
    let mut rng = Lcg(0xdead_beef_0bad_f00d);
    for _ in 0..200 {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APAC);
        par.ch_layout.nb_channels = (rng.next_u8() % 5) as i32;
        par.bits_per_coded_sample = (rng.next_u8() % 24) as i32;
        par.sample_rate = rng.next_u8() as i32 * 100;
        let mut d = ApacDecoder::new();
        if d.open(&par).is_ok() {
            let data = rng.bytes(64);
            let _ = d.send_packet(Some(&AVPacket::new(&data)));
            while d.receive_frame().is_ok() {}
            let _ = d.send_packet(None);
            while d.receive_frame().is_ok() {}
        }
    }
}
