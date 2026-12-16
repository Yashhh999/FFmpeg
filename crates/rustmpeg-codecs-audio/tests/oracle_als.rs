//! MPEG-4 ALS oracle tests.
//!
//! Fixtures come from the FFmpeg FATE suite (`fate-suite.ffmpeg.org`,
//! `lossless-audio/als_*.mp4`, the MPEG-4 ALS conformance streams) and the
//! reference PCM was produced by the system FFmpeg 9.1 (the oracle):
//!
//! * `als00_pkts` - `als_00_2ch48k16b.mp4`, 48 kHz 16-bit stereo, the full
//!   348-packet stream (one ALS frame per packet, RA distance 1, the last
//!   frame is 253 samples). Exercises adaptive order, max order 127,
//!   sub-block partition and RA units.
//! * `als01_pkts` - `als_01_2ch48k16b.mp4`, block switching (level 3) and
//!   joint stereo. The MP4 sample is the whole stream as one packet.
//! * `als02_pkts` - `als_02_2ch48k16b.mp4`, long-term prediction.
//! * `als03_pkts` - `als_03_2ch48k16b.mp4`, joint stereo.
//! * `als04_pkts` - `als_04_2ch48k16b.mp4`, multi-channel correlation (MCC).
//! * `als05_pkts` - `als_05_2ch48k16b.mp4`, Block Gilbert-Moore coding.
//! * `als07_pkts` - `als_07_2ch192k32bF.mp4`, 192 kHz 32-bit floating point,
//!   coefficient table 2. A documented prefix: the first 1,000,000 bytes of
//!   the packet; the test checks the first 16 complete frames (8192 samples
//!   each) against the oracle PCM.
//! * `als09_pkts` - `als_09_512ch2k16b.mp4`, 512 channels, 2 kHz, one frame
//!   of 3081 samples. MCC + joint stereo + BGMC + block switching + LTP with
//!   max order 1023.
//!
//! The six conformance files are different encodings of the same 14.81 s of
//! audio: `als_conformance_ref.s16` is shared, so every configuration must
//! reproduce exactly the same PCM.
//!
//! Because ALS is lossless the comparison is exact: zero mismatching samples,
//! maximum error 0. The fixtures were produced by demuxing the MP4 samples
//! (ffprobe packet pos/size), taking the stream extradata (AudioSpecificConfig)
//! verbatim and decoding with `ffmpeg -i x.mp4 -f s16le|s32le|f32le`.
//! `*_pkts.bin` is a sequence of little-endian `u32` length prefixes followed
//! by the packet payload.
//!
//! Regenerating needs the system ffmpeg 9.1 and network access to the FATE
//! suite; everything embedded here is self-contained, so the tests run
//! standalone.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP4ALS};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::als::AlsDecoder;
use rustmpeg_util::{
    AVPacket, AVERROR_EOF, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16,
};

const CONFORMANCE_REF: &[u8] = include_bytes!("als/als_conformance_ref.s16");

const ALS00_EXTRA: &[u8] = include_bytes!("als/als00_extra.bin");
const ALS00_PKTS: &[u8] = include_bytes!("als/als00_pkts.bin");
const ALS01_EXTRA: &[u8] = include_bytes!("als/als01_extra.bin");
const ALS01_PKTS: &[u8] = include_bytes!("als/als01_pkts.bin");
const ALS02_EXTRA: &[u8] = include_bytes!("als/als02_extra.bin");
const ALS02_PKTS: &[u8] = include_bytes!("als/als02_pkts.bin");
const ALS03_EXTRA: &[u8] = include_bytes!("als/als03_extra.bin");
const ALS03_PKTS: &[u8] = include_bytes!("als/als03_pkts.bin");
const ALS04_EXTRA: &[u8] = include_bytes!("als/als04_extra.bin");
const ALS04_PKTS: &[u8] = include_bytes!("als/als04_pkts.bin");
const ALS05_EXTRA: &[u8] = include_bytes!("als/als05_extra.bin");
const ALS05_PKTS: &[u8] = include_bytes!("als/als05_pkts.bin");
const ALS07_EXTRA: &[u8] = include_bytes!("als/als07_extra.bin");
const ALS07_PKTS: &[u8] = include_bytes!("als/als07_pkts.bin");
const ALS07_REF: &[u8] = include_bytes!("als/als07_ref_prefix.f32");
const ALS09_EXTRA: &[u8] = include_bytes!("als/als09_extra.bin");
const ALS09_PKTS: &[u8] = include_bytes!("als/als09_pkts.bin");
const ALS09_REF: &[u8] = include_bytes!("als/als09_ref.s16");

struct Fixture {
    name: &'static str,
    extra: &'static [u8],
    pkts: &'static [u8],
    sample_rate: i32,
    channels: i32,
    /// Bytes per sample of the decoder output (2 = s16, 4 = s32/flt).
    bps: usize,
    format: i32,
    /// Samples per full ALS frame (from the stream header).
    frame_length: i32,
}

/// Split the length-prefixed packet container.
fn packets(blob: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= blob.len() {
        let n = u32::from_le_bytes([blob[pos], blob[pos + 1], blob[pos + 2], blob[pos + 3]]) as usize;
        pos += 4;
        let end = (pos + n).min(blob.len());
        out.push(&blob[pos..end]);
        pos = end;
    }
    out
}

fn open(f: &Fixture) -> AlsDecoder {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP4ALS);
    par.extradata = f.extra.to_vec();
    par.sample_rate = f.sample_rate;
    // ALS stores no channel layout; upstream leaves it unspecified.
    par.ch_layout = ChannelLayout { mask: 0, nb_channels: f.channels };
    let mut d = AlsDecoder::new();
    d.open(&par).unwrap();
    d
}

/// Decode every packet; returns (interleaved output bytes, per-frame sample
/// counts, output sample format).
fn decode(f: &Fixture) -> (Vec<u8>, Vec<i32>, i32) {
    let mut d = open(f);
    let mut out = Vec::new();
    let mut counts = Vec::new();
    let mut fmt = -1;
    for pkt in packets(f.pkts) {
        // a truncated final frame may fail; earlier frames are still queued
        let _ = d.send_packet(Some(&AVPacket::new(pkt)));
        loop {
            match d.receive_frame() {
                Ok(frame) => {
                    assert_eq!(frame.channels, f.channels, "{}: channels", f.name);
                    assert_eq!(frame.sample_rate, f.sample_rate, "{}: rate", f.name);
                    fmt = frame.format;
                    counts.push(frame.nb_samples);
                    let n = frame.nb_samples as usize * f.channels as usize * f.bps;
                    out.extend_from_slice(&frame.plane(0)[..n]);
                }
                Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => break,
                Err(e) => panic!("{}: decode error {e}", f.name),
            }
        }
    }
    (out, counts, fmt)
}

fn sample_at(buf: &[u8], i: usize, bps: usize) -> i64 {
    if bps == 2 {
        i64::from(i16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]))
    } else {
        i64::from(i32::from_le_bytes([
            buf[i * 4],
            buf[i * 4 + 1],
            buf[i * 4 + 2],
            buf[i * 4 + 3],
        ]))
    }
}

/// Compare `ours` with `reference` and require exact equality.
fn compare_exact(f: &Fixture, ours: &[u8], reference: &[u8]) {
    assert_eq!(ours.len(), reference.len(), "{}: output size", f.name);
    assert_eq!(ours.len() % f.bps, 0);
    let nsamples = ours.len() / f.bps;
    let mut max_err: i64 = 0;
    let mut mismatches = 0usize;
    for k in 0..nsamples {
        let a = sample_at(ours, k, f.bps);
        let b = sample_at(reference, k, f.bps);
        if a != b {
            mismatches += 1;
            max_err = max_err.max((a - b).abs());
        }
    }
    eprintln!(
        "{}: {} samples, {}-bit, max error {max_err} ({mismatches} mismatching samples)",
        f.name,
        nsamples / f.channels as usize,
        f.bps * 8
    );
    assert_eq!(mismatches, 0, "{}: max error {max_err}", f.name);
}

fn conformance(name: &'static str, extra: &'static [u8], pkts: &'static [u8], frame_length: i32) {
    let f = Fixture {
        name,
        extra,
        pkts,
        sample_rate: 48000,
        channels: 2,
        bps: 2,
        format: AV_SAMPLE_FMT_S16,
        frame_length,
    };
    let (ours, counts, fmt) = decode(&f);
    assert_eq!(fmt, f.format, "{name}: sample format");
    // Every frame is full length except the last one.
    let total = (CONFORMANCE_REF.len() / 4) as i32; // 2 channels, 2 bytes
    let n = (total + frame_length - 1) / frame_length;
    assert_eq!(counts.len(), n as usize, "{name}: frame count");
    assert!(counts[..n as usize - 1].iter().all(|&c| c == frame_length), "{name}: full frames");
    assert_eq!(counts[n as usize - 1], total - (n - 1) * frame_length, "{name}: last frame");
    assert_eq!(counts.iter().sum::<i32>(), total, "{name}: samples");
    compare_exact(&f, &ours, CONFORMANCE_REF);
}

#[test]
fn als_conformance_00_basic() {
    conformance("als00", ALS00_EXTRA, ALS00_PKTS, 2048);
}

#[test]
fn als_conformance_01_block_switching_joint_stereo() {
    conformance("als01", ALS01_EXTRA, ALS01_PKTS, 8192);
}

#[test]
fn als_conformance_02_long_term_prediction() {
    conformance("als02", ALS02_EXTRA, ALS02_PKTS, 2048);
}

#[test]
fn als_conformance_03_joint_stereo() {
    conformance("als03", ALS03_EXTRA, ALS03_PKTS, 2048);
}

#[test]
fn als_conformance_04_multi_channel_coding() {
    conformance("als04", ALS04_EXTRA, ALS04_PKTS, 2048);
}

#[test]
fn als_conformance_05_bgmc() {
    conformance("als05", ALS05_EXTRA, ALS05_PKTS, 2048);
}

/// 32-bit floating point path (soft-float, masked LZ). Documented prefix:
/// the packet is cut at 1,000,000 bytes and the first 16 frames are checked.
#[test]
fn als_07_floating_point_prefix() {
    let f = Fixture {
        name: "als07",
        extra: ALS07_EXTRA,
        pkts: ALS07_PKTS,
        sample_rate: 192000,
        channels: 2,
        bps: 4,
        format: AV_SAMPLE_FMT_FLT,
        frame_length: 8192,
    };
    let (ours, counts, fmt) = decode(&f);
    assert_eq!(fmt, f.format, "als07: sample format");
    assert!(counts.len() >= 16, "als07: only {} frames", counts.len());
    for &c in &counts[..16] {
        assert_eq!(c, 8192, "als07: frame length");
    }
    let prefix_len = 16 * 8192 * 2 * 4;
    compare_exact(&f, &ours[..prefix_len], ALS07_REF);
}

/// 512 channels, MCC + joint stereo + BGMC + block switching + LTP.
#[test]
fn als_09_512_channels() {
    let f = Fixture {
        name: "als09",
        extra: ALS09_EXTRA,
        pkts: ALS09_PKTS,
        sample_rate: 2000,
        channels: 512,
        bps: 2,
        format: AV_SAMPLE_FMT_S16,
        frame_length: 20480,
    };
    let (ours, counts, fmt) = decode(&f);
    assert_eq!(fmt, f.format, "als09: sample format");
    assert_eq!(counts, vec![3081], "als09: frame sizes");
    compare_exact(&f, &ours, ALS09_REF);
}

// ---------------------------------------------------------------------------
// malformed input: never panic, always a clean error
// ---------------------------------------------------------------------------

fn lcg(seed: &mut u64) -> u8 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as u8
}

fn feed(d: &mut AlsDecoder, data: &[u8]) {
    // errors are fine - panics are not
    let _ = d.send_packet(Some(&AVPacket::new(data)));
    while d.receive_frame().is_ok() {}
}

#[test]
fn garbage_packets_never_panic() {
    for (extra, channels) in [
        (ALS00_EXTRA, 2i32),
        (ALS04_EXTRA, 2),
        (ALS05_EXTRA, 2),
        (ALS09_EXTRA, 512),
    ] {
        let f = Fixture {
            name: "garbage",
            extra,
            pkts: &[],
            sample_rate: 48000,
            channels,
            bps: 2,
            format: AV_SAMPLE_FMT_S16,
            frame_length: 2048,
        };
        let mut d = open(&f);
        let mut seed = 0x1234_5678u64;
        for len in [0usize, 1, 7, 8, 33, 1024, 8192] {
            let pkt: Vec<u8> = (0..len).map(|_| lcg(&mut seed)).collect();
            feed(&mut d, &pkt);
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}

#[test]
fn truncated_packets_never_panic() {
    let f = Fixture {
        name: "trunc",
        extra: ALS05_EXTRA,
        pkts: &[],
        sample_rate: 48000,
        channels: 2,
        bps: 2,
        format: AV_SAMPLE_FMT_S16,
        frame_length: 2048,
    };
    let mut d = open(&f);
    for cut in [1usize, 2, 3, 7, 8, 9, 100, 4096, 100_000] {
        let pkt = &ALS05_PKTS[4..4 + cut.min(ALS05_PKTS.len() - 4)];
        feed(&mut d, pkt);
    }
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}
}

#[test]
fn bit_flipped_packets_never_panic() {
    let f = Fixture {
        name: "flip",
        extra: ALS01_EXTRA,
        pkts: &[],
        sample_rate: 48000,
        channels: 2,
        bps: 2,
        format: AV_SAMPLE_FMT_S16,
        frame_length: 2048,
    };
    let mut d = open(&f);
    let mut seed = 0xdead_beefu64;
    for _ in 0..8 {
        let mut pkt = ALS01_PKTS[4..4 + 4096].to_vec();
        for _ in 0..16 {
            let i = (u32::from(lcg(&mut seed)) as usize * 8 + (lcg(&mut seed) & 7) as usize)
                % pkt.len();
            pkt[i] ^= 1 << (lcg(&mut seed) & 7);
        }
        feed(&mut d, &pkt);
    }
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}
}

#[test]
fn truncated_extradata_never_panics() {
    for cut in 0..ALS00_EXTRA.len() {
        let mut d = AlsDecoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP4ALS);
        par.extradata = ALS00_EXTRA[..cut].to_vec();
        par.ch_layout = ChannelLayout { mask: 0, nb_channels: 2 };
        if d.open(&par).is_ok() {
            feed(&mut d, &ALS00_PKTS[4..1024]);
        }
    }
}

#[test]
fn send_receive_lifecycle() {    let f = Fixture {
        name: "life",
        extra: ALS00_EXTRA,
        pkts: &[],
        sample_rate: 48000,
        channels: 2,
        bps: 2,
        format: AV_SAMPLE_FMT_S16,
        frame_length: 2048,
    };
    let mut d = open(&f);
    // nothing sent yet
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    // drain with no packets
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    // flush returns to the initial state
    d.flush();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    // first packet of the conformance stream decodes one frame
    let first = &ALS00_PKTS[4..];
    let n = u32::from_le_bytes([ALS00_PKTS[0], ALS00_PKTS[1], ALS00_PKTS[2], ALS00_PKTS[3]]) as usize;
    d.send_packet(Some(&AVPacket::new(&first[..n]))).unwrap();
    let frame = d.receive_frame().unwrap();
    assert_eq!(frame.nb_samples, 2048);
    assert_eq!(frame.format, AV_SAMPLE_FMT_S16);
    assert_eq!(frame.channels, 2);
    assert_eq!(frame.sample_rate, 48000);
}
