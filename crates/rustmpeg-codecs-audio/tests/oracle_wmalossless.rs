//! WMA Lossless oracle test.
//!
//! Fixtures are cut from the FATE samples (fate-suite.ffmpeg.org,
//! `lossless-audio/`) and the reference PCM comes from the system FFmpeg
//! 9.1 (the oracle), decoded with `ffmpeg -i x.wma -f s32le|s16le`
//! (the decoder's native planar formats: S32P for 24-bit, S16P for 16-bit):
//!
//! - `wmal_master24_*`: master_audio_2.0_24bit.wma, 48 kHz 24-bit stereo,
//!   first 2 ASF packets.
//! - `wmal_mega24_*`: Mega_Weird_Audio_Test_24bit.wma, 48 kHz 24-bit stereo,
//!   the complete stream (2 packets). The final frame is decoded past the
//!   end of the bit reservoir, so it pins the exact `GetBitContext`
//!   overread/clamp behaviour.
//! - `wmal_g2_24_*`: g2_24bit.wma, 44.1 kHz 24-bit stereo, the complete
//!   stream. The last frame is trimmed by the frame's end-skip field
//!   (1951 of 2048 samples).
//! - `wmal_lucky16_*`: luckynight-partial.wma, 44.1 kHz 16-bit stereo,
//!   first 8 ASF packets (S16P output path).
//!
//! Each fixture is `(extradata, block_align-sized packets, matching PCM
//! prefix)`. Because the codec is lossless the comparison is exact: zero
//! mismatching samples, maximum error 0.
//!
//! Regenerating (needs system ffmpeg 9.1): extract the packets/extra-data
//! from the ASF stream, then decode the prefix with the oracle and store the
//! interleaved little-endian PCM.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_WMALOSSLESS, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::wmalossless::WmaLosslessDecoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P};

const MASTER24_EXTRA: &[u8] = include_bytes!("wmal_master24_extradata.bin");
const MASTER24_PKTS: &[u8] = include_bytes!("wmal_master24_pkts.bin");
const MASTER24_REF: &[u8] = include_bytes!("wmal_master24_ref.bin");

const MEGA24_EXTRA: &[u8] = include_bytes!("wmal_mega24_extradata.bin");
const MEGA24_PKTS: &[u8] = include_bytes!("wmal_mega24_pkts.bin");
const MEGA24_REF: &[u8] = include_bytes!("wmal_mega24_ref.bin");

const G2_24_EXTRA: &[u8] = include_bytes!("wmal_g2_24_extradata.bin");
const G2_24_PKTS: &[u8] = include_bytes!("wmal_g2_24_pkts.bin");
const G2_24_REF: &[u8] = include_bytes!("wmal_g2_24_ref.bin");

const LUCKY16_EXTRA: &[u8] = include_bytes!("wmal_lucky16_extradata.bin");
const LUCKY16_PKTS: &[u8] = include_bytes!("wmal_lucky16_pkts.bin");
const LUCKY16_REF: &[u8] = include_bytes!("wmal_lucky16_ref.bin");

struct Fixture {
    name: &'static str,
    extra: &'static [u8],
    packets: &'static [u8],
    reference: &'static [u8],
    sample_rate: i32,
    channel_mask: u64,
    block_align: usize,
    bits: i32,
    /// Expected decoded frame sizes.
    counts: &'static [i32],
    /// Drain the bit reservoir at the end (stream is complete).
    drain: bool,
}

fn open(f: &Fixture) -> WmaLosslessDecoder {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_WMALOSSLESS);
    par.extradata = f.extra.to_vec();
    par.sample_rate = f.sample_rate;
    par.ch_layout = ChannelLayout::from_mask(f.channel_mask);
    par.block_align = f.block_align as i32;
    let mut d = WmaLosslessDecoder::new();
    d.open(&par).unwrap();
    d
}

/// Feed every packet (split at `block_align`), then optionally drain, and
/// return the interleaved output bytes and the per-frame sample counts.
fn decode(f: &Fixture) -> (Vec<u8>, Vec<i32>, i32) {
    let mut d = open(f);
    let bps = if f.bits > 16 { 4 } else { 2 };
    let mut off = 0;
    while off < f.packets.len() {
        let n = f.block_align.min(f.packets.len() - off);
        d.send_packet(Some(&AVPacket::new(&f.packets[off..off + n])))
            .unwrap();
        off += n;
    }
    if f.drain {
        d.send_packet(None).unwrap();
    }

    let mut out = Vec::new();
    let mut counts = Vec::new();
    let mut fmt = -1;
    loop {
        match d.receive_frame() {
            Ok(frame) => {
                assert_eq!(frame.channels, f.channel_mask.count_ones() as i32);
                assert_eq!(frame.sample_rate, f.sample_rate);
                assert_eq!(frame.channel_layout, f.channel_mask);
                fmt = frame.format;
                counts.push(frame.nb_samples);
                for i in 0..frame.nb_samples as usize {
                    for ch in 0..frame.channels as usize {
                        let plane = frame.plane(ch);
                        out.extend_from_slice(&plane[i * bps..i * bps + bps]);
                    }
                }
            }
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    (out, counts, fmt)
}

fn check(f: &Fixture) {
    let (ours, counts, fmt) = decode(f);
    assert_eq!(
        fmt,
        if f.bits > 16 {
            AV_SAMPLE_FMT_S32P
        } else {
            AV_SAMPLE_FMT_S16P
        },
        "{}: sample format",
        f.name
    );
    assert_eq!(counts, f.counts, "{}: frame sizes", f.name);

    let bps = if f.bits > 16 { 4 } else { 2 };
    let nch = f.channel_mask.count_ones() as usize;
    let nsamples = f.reference.len() / (bps * nch);
    assert_eq!(ours.len(), f.reference.len(), "{}: output size", f.name);

    let mut max_err: i64 = 0;
    let mut mismatches = 0usize;
    for k in 0..nsamples {
        let a = &ours[k * bps..k * bps + bps];
        let b = &f.reference[k * bps..k * bps + bps];
        if a != b {
            mismatches += 1;
            max_err = max_err.max(if bps == 4 {
                (i32::from_le_bytes([a[0], a[1], a[2], a[3]]) as i64
                    - i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64)
                    .abs()
            } else {
                (i16::from_le_bytes([a[0], a[1]]) as i64 - i16::from_le_bytes([b[0], b[1]]) as i64)
                    .abs()
            });
        }
    }
    eprintln!(
        "{}: {} frames, {} samples, {nch} ch, {}-bit, max error {max_err} ({mismatches} mismatching samples)",
        f.name,
        counts.len(),
        nsamples,
        f.bits
    );
    assert_eq!(mismatches, 0, "{}: max error {max_err}", f.name);
}

#[test]
fn wma_lossless_master_24bit() {
    check(&Fixture {
        name: "master_audio_2.0_24bit",
        extra: MASTER24_EXTRA,
        packets: MASTER24_PKTS,
        reference: MASTER24_REF,
        sample_rate: 48000,
        channel_mask: 0x3,
        block_align: 12288,
        bits: 24,
        counts: &[
            2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
            2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
        ],
        drain: false,
    });
}

/// Complete stream including the final frame decoded past the reservoir end
/// (C reader overread of stale bytes + index clamp).
#[test]
fn wma_lossless_mega_weird_24bit() {
    check(&Fixture {
        name: "Mega_Weird_Audio_Test_24bit",
        extra: MEGA24_EXTRA,
        packets: MEGA24_PKTS,
        reference: MEGA24_REF,
        sample_rate: 48000,
        channel_mask: 0x3,
        block_align: 12288,
        bits: 24,
        counts: &[2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048],
        drain: true,
    });
}

/// Complete stream; the last frame carries an end-skip trim (1951 samples).
#[test]
fn wma_lossless_g2_24bit() {
    check(&Fixture {
        name: "g2_24bit",
        extra: G2_24_EXTRA,
        packets: G2_24_PKTS,
        reference: G2_24_REF,
        sample_rate: 44100,
        channel_mask: 0x3,
        block_align: 13375,
        bits: 24,
        counts: &[2048, 2048, 2048, 2048, 1951],
        drain: true,
    });
}

/// 16-bit stream (S16P output).
#[test]
fn wma_lossless_luckynight_16bit() {
    check(&Fixture {
        name: "luckynight-partial",
        extra: LUCKY16_EXTRA,
        packets: LUCKY16_PKTS,
        reference: LUCKY16_REF,
        sample_rate: 44100,
        channel_mask: 0x3,
        block_align: 13375,
        bits: 16,
        counts: &[
            2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
            2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
        ],
        drain: false,
    });
}

// ---------------------------------------------------------------------------
// malformed input: never panic, always a clean error
// ---------------------------------------------------------------------------

fn params(extra: &[u8], mask: u64, block_align: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_WMALOSSLESS);
    par.extradata = extra.to_vec();
    par.sample_rate = 44100;
    par.ch_layout = ChannelLayout::from_mask(mask);
    par.block_align = block_align;
    par
}

fn lcg(seed: &mut u64) -> u8 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as u8
}

fn feed_garbage(d: &mut WmaLosslessDecoder, len: usize, seed: u64, fill: Option<u8>) {
    let mut s = seed;
    for _ in 0..6 {
        let pkt: Vec<u8> = (0..len).map(|_| fill.unwrap_or_else(|| lcg(&mut s))).collect();
        // errors are fine - panics are not
        let _ = d.send_packet(Some(&AVPacket::new(&pkt)));
        while d.receive_frame().is_ok() {}
    }
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}
    d.flush();
}

#[test]
fn open_rejects_invalid_parameters() {
    let good = LUCKY16_EXTRA;
    let mut d = WmaLosslessDecoder::new();
    // block_align unset
    assert!(d.open(&params(good, 0x3, 0)).is_err());
    // block_align too large
    assert!(d.open(&params(good, 0x3, (1 << 21) + 1)).is_err());
    // short extradata
    assert!(d.open(&params(&good[..17], 0x3, 13375)).is_err());
    // unknown bit depth
    let mut bad = good.to_vec();
    bad[0] = 20;
    assert!(d.open(&params(&bad, 0x3, 13375)).is_err());
    // more than 8 channels (channel mask lives in extradata bytes 2..6)
    let mut wide = good.to_vec();
    wide[2..6].copy_from_slice(&0xFFFFu32.to_le_bytes());
    assert!(d.open(&params(&wide, 0xFFFF, 13375)).is_err());
    // the good one works
    assert!(d.open(&params(good, 0x3, 13375)).is_ok());
}

#[test]
fn garbage_packets_never_panic() {
    for (mask, block_align) in [(0x3u64, 13375i32), (0x4, 4096), (0x63F, 8192)] {
        let mut d = WmaLosslessDecoder::new();
        d.open(&params(LUCKY16_EXTRA, mask, block_align)).unwrap();
        feed_garbage(&mut d, block_align as usize, 0x1234_5678, None);
        feed_garbage(&mut d, block_align as usize, 0x9abc_def0, Some(0x00));
        feed_garbage(&mut d, block_align as usize, 0x0f0f_0f0f, Some(0xff));
    }
}

#[test]
fn garbage_extradata_never_panics() {
    let mut seed = 0xdead_beef_u64;
    for len in 0..40usize {
        let extra: Vec<u8> = (0..len).map(|_| lcg(&mut seed)).collect();
        let mut d = WmaLosslessDecoder::new();
        if d.open(&params(&extra, 0x3, 13375)).is_ok() {
            feed_garbage(&mut d, 1024, seed, None);
        }
    }
    // valid extradata with the 24-bit flag but nonsense decode flags
    let mut extra = LUCKY16_EXTRA.to_vec();
    extra[0] = 24;
    extra[14] = 0xff;
    extra[15] = 0xff;
    let mut d = WmaLosslessDecoder::new();
    // the flag combination may be rejected at open (max_num_subframes > 32)
    if d.open(&params(&extra, 0x3, 13375)).is_ok() {
        feed_garbage(&mut d, 2048, 1, None);
    }
}

#[test]
fn truncated_packet_never_panics() {
    let mut d = WmaLosslessDecoder::new();
    d.open(&params(LUCKY16_EXTRA, 0x3, 13375)).unwrap();
    for cut in [1usize, 2, 3, 7, 8, 100, 4096, 13374] {
        let pkt = &LUCKY16_PKTS[..cut.min(LUCKY16_PKTS.len())];
        let _ = d.send_packet(Some(&AVPacket::new(pkt)));
        while d.receive_frame().is_ok() {}
    }
    let _ = d.send_packet(None);
    while d.receive_frame().is_ok() {}
}

#[test]
fn send_receive_lifecycle() {
    let mut d = WmaLosslessDecoder::new();
    d.open(&params(LUCKY16_EXTRA, 0x3, 13375)).unwrap();
    // nothing sent yet
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    // drain with an empty reservoir
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    // flush returns to the initial state
    d.flush();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    // a real packet decodes after the flush (the first packet only fills the
    // bit reservoir, the second one completes the first frame)
    d.send_packet(Some(&AVPacket::new(&LUCKY16_PKTS[..13375])))
        .unwrap();
    d.send_packet(Some(&AVPacket::new(&LUCKY16_PKTS[13375..26750])))
        .unwrap();
    assert!(d.receive_frame().is_ok());
}
