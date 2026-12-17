//! SBC and ADX encoder oracle tests: byte-identical output vs system
//! FFmpeg 9.1 (`ff_sbc_encoder`, `ff_adpcm_adx_encoder`).
//!
//! Fixtures under `tests/sbcenc/` and `tests/adxenc/` were generated with:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=<sr>:duration=0.2 -ac <n> \
//!        -c:a pcm_s16le -f s16le <tag>.pcm
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=<sr>:duration=0.2 -ac <n> \
//!        -c:a sbc -b:a <br> [-sbc_delay <s>] [-q:a <q>] [-profile:a msbc] \
//!        -f sbc <tag>.sbc
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=<sr>:duration=0.2 -ac <n> \
//!        -c:a adpcm_adx -f adx <tag>.adx
//! ```
//!
//! The PCM fixture is exactly what the encoder receives (the CLI converts the
//! lavfi float output to s16). In the tests it is fed in arbitrary chunks; the
//! encoders' internal FIFOs split it into `frame_size` units like the
//! ffmpeg CLI / `encode.c` do (SBC drops the trailing partial frame, ADX pads
//! it with silence).
//!
//! The `adx` muxer patches the total-sample-count field at header offset 12
//! in its trailer; the expected encoder packets have that field zeroed, and
//! the test re-applies the muxer formula to prove the entire file matches.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ADPCM_ADX, AV_CODEC_ID_SBC, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::{AV_PROFILE_UNKNOWN, AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_audio::adx::AdxDecoder;
use rustmpeg_codecs_audio::adxenc::AdxEncoder;
use rustmpeg_codecs_audio::sbc::SbcDecoder;
use rustmpeg_codecs_audio::sbcenc::{AV_PROFILE_SBC_MSBC, SbcEncoder, SbcEncoderOptions};
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AVBuffer, AVERROR_EOF, AVFrame, AVPacket};
use std::path::{Path, PathBuf};

fn fixture_dir(kind: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(kind)
}

fn read(kind: &str, name: &str) -> Vec<u8> {
    std::fs::read(fixture_dir(kind).join(name))
        .unwrap_or_else(|e| panic!("missing fixture {kind}/{name}: {e}"))
}

fn frame_from_pcm(pcm: &[u8], channels: i32, sample_rate: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = (pcm.len() / (2 * channels as usize)) as i32;
    f.channels = channels;
    f.sample_rate = sample_rate;
    f.linesize[0] = pcm.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(pcm));
    f
}

/// Feed interleaved s16 PCM in `chunk_samples` pieces, flush, collect packets.
fn encode_pcm<E: Encoder>(
    enc: &mut E,
    pcm: &[u8],
    channels: i32,
    sample_rate: i32,
    chunk_samples: usize,
) -> Vec<AVPacket> {
    let bytes_per_sample = 2 * channels as usize;
    let chunk = chunk_samples.max(1) * bytes_per_sample;
    for part in pcm.chunks(chunk) {
        enc.send_frame(Some(&frame_from_pcm(part, channels, sample_rate)))
            .unwrap();
    }
    enc.send_frame(None).unwrap();

    let mut pkts = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => pkts.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("receive_packet: {e}"),
        }
    }
    pkts
}

fn concat(pkts: &[AVPacket]) -> Vec<u8> {
    pkts.iter().flat_map(|p| p.data().to_vec()).collect()
}

// ---------------------------------------------------------------------------
// SBC
// ---------------------------------------------------------------------------

struct SbcCase {
    tag: &'static str,
    channels: i32,
    sample_rate: i32,
    bit_rate: i64,
    max_delay: i64,
    global_quality: i32,
    msbc_option: bool,
    profile: i32,
    chunk: usize,
}

const SBC_CASES: &[SbcCase] = &[
    // 8 subbands, 16 blocks, bitpool 19 (mono, default delay).
    SbcCase {
        tag: "mono_44100_128k",
        channels: 1,
        sample_rate: 44100,
        bit_rate: 128000,
        max_delay: 13000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 1024,
    },
    // Joint stereo (bit_rate < 180k), 8 subbands.
    SbcCase {
        tag: "stereo_44100_128k",
        channels: 2,
        sample_rate: 44100,
        bit_rate: 128000,
        max_delay: 13000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 777,
    },
    // Stereo mode (180k <= bit_rate <= 420k), 8 subbands at 48 kHz.
    SbcCase {
        tag: "stereo_48000_192k",
        channels: 2,
        sample_rate: 48000,
        bit_rate: 192000,
        max_delay: 13000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 1024,
    },
    // 16 kHz: frequency index 0, 8 subbands (delay > 3 ms, bit_rate <= 270k).
    SbcCase {
        tag: "mono_16000_64k",
        channels: 1,
        sample_rate: 16000,
        bit_rate: 64000,
        max_delay: 13000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 512,
    },
    // 32 kHz: frequency index 1.
    SbcCase {
        tag: "mono_32000_64k",
        channels: 1,
        sample_rate: 32000,
        bit_rate: 64000,
        max_delay: 13000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 401,
    },
    // 1 ms delay: 4 subbands, 4 blocks (mono).
    SbcCase {
        tag: "mono_44100_delay1ms_192k",
        channels: 1,
        sample_rate: 44100,
        bit_rate: 192000,
        max_delay: 1000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 1024,
    },
    // 2 ms delay: 4 subbands, 12 blocks, joint stereo.
    SbcCase {
        tag: "stereo_44100_delay2ms_128k",
        channels: 2,
        sample_rate: 44100,
        bit_rate: 128000,
        max_delay: 2000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 1024,
    },
    // 1 ms delay + 128k: 4 subbands, 4 blocks, bitpool 0 (audio bit area empty).
    SbcCase {
        tag: "mono_44100_delay1ms_128k",
        channels: 1,
        sample_rate: 44100,
        bit_rate: 128000,
        max_delay: 1000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 1024,
    },
    // global_quality overrides the bitpool (-q:a 2 => 2*118 / 118 = 2).
    SbcCase {
        tag: "stereo_44100_q2_128k",
        channels: 2,
        sample_rate: 44100,
        bit_rate: 128000,
        max_delay: 13000,
        global_quality: 2 * 118,
        msbc_option: false,
        profile: AV_PROFILE_UNKNOWN,
        chunk: 1024,
    },
    // mSBC profile: mono 16 kHz, 8 subbands, 15 blocks, bitpool 26,
    // 120-sample frames (57-byte packets).
    SbcCase {
        tag: "mono_16000_msbc",
        channels: 1,
        sample_rate: 16000,
        bit_rate: 0,
        max_delay: 13000,
        global_quality: 0,
        msbc_option: false,
        profile: AV_PROFILE_SBC_MSBC,
        chunk: 333,
    },
];

fn sbc_par(case: &SbcCase) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_SBC);
    par.sample_rate = case.sample_rate;
    par.bit_rate = case.bit_rate;
    par.format = AV_SAMPLE_FMT_S16;
    par.profile = case.profile;
    par.ch_layout = ChannelLayout {
        mask: if case.channels == 2 { 0x3 } else { 0x4 },
        nb_channels: case.channels,
    };
    par
}

fn sbc_options(case: &SbcCase) -> SbcEncoderOptions {
    SbcEncoderOptions {
        max_delay: case.max_delay,
        msbc: case.msbc_option,
        global_quality: case.global_quality,
    }
}

/// Frame layout of an SBC packet (header fields, independent of our encoder).
fn sbc_packet_frame_samples(pkt: &[u8]) -> usize {
    if pkt[0] == 0xAD {
        return 15 * 8; // mSBC: MSBC_BLOCKS * 8 subbands
    }
    let b1 = pkt[1];
    let blocks = 4 * (((b1 >> 4) & 3) as usize) + 4;
    let subbands = if b1 & 1 != 0 { 8 } else { 4 };
    blocks * subbands
}

fn sbc_decoder_roundtrip(case: &SbcCase, pkts: &[AVPacket]) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_SBC);
    par.sample_rate = case.sample_rate;
    let mut dec = SbcDecoder::new();
    dec.open(&par).unwrap();

    let mut total = 0usize;
    let mut nonzero = false;
    for p in pkts {
        dec.send_packet(Some(p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(
            f.nb_samples as usize,
            sbc_packet_frame_samples(p.data()),
            "{}: decoded frame size",
            case.tag
        );
        total += f.nb_samples as usize;
        for ch in 0..case.channels as usize {
            nonzero |= f.plane(ch).iter().any(|&b| b != 0);
        }
    }
    let expected: usize = pkts
        .iter()
        .map(|p| sbc_packet_frame_samples(p.data()))
        .sum();
    assert_eq!(total, expected, "{}: decoded sample count", case.tag);
    // bitpool 0 carries no audio bits, so silence is the correct decode there.
    let has_audio_bits = pkts.iter().any(|p| p.data()[0] == 0xAD || p.data()[2] != 0);
    if has_audio_bits {
        assert!(nonzero, "{}: decoded signal is silent", case.tag);
    }
}

#[test]
fn sbc_encoder_byte_exact() {
    for case in SBC_CASES {
        let pcm = read("sbcenc", &format!("{}.pcm", case.tag));
        let want = read("sbcenc", &format!("{}.sbc", case.tag));

        let mut enc = SbcEncoder::with_options(sbc_options(case));
        enc.open(&sbc_par(case)).unwrap();
        let pkts = encode_pcm(&mut enc, &pcm, case.channels, case.sample_rate, case.chunk);

        let got = concat(&pkts);
        assert_eq!(
            got.len(),
            want.len(),
            "{}: encoded size ({} packets)",
            case.tag,
            pkts.len()
        );
        if got != want {
            let first = got
                .iter()
                .zip(want.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            panic!(
                "{}: first difference at byte {first}: got {:02x?} want {:02x?}",
                case.tag,
                &got[first..(first + 8).min(got.len())],
                &want[first..(first + 8).min(want.len())]
            );
        }

        sbc_decoder_roundtrip(case, &pkts);
    }
}

/// The `msbc` AVOption and the `msbc` profile reach the same configuration.
#[test]
fn sbc_msbc_option_matches_profile() {
    let pcm = read("sbcenc", "mono_16000_msbc.pcm");
    let want = read("sbcenc", "mono_16000_msbc.sbc");

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_SBC);
    par.sample_rate = 16000;
    par.format = AV_SAMPLE_FMT_S16;
    par.ch_layout = ChannelLayout {
        mask: 0x4,
        nb_channels: 1,
    };

    let mut enc = SbcEncoder::with_options(SbcEncoderOptions {
        msbc: true,
        ..SbcEncoderOptions::default()
    });
    enc.open(&par).unwrap();
    let pkts = encode_pcm(&mut enc, &pcm, 1, 16000, 1024);
    assert_eq!(concat(&pkts), want, "msbc AVOption output");
}

// ---------------------------------------------------------------------------
// ADX
// ---------------------------------------------------------------------------

struct AdxCase {
    tag: &'static str,
    channels: i32,
    sample_rate: i32,
    chunk: usize,
}

const ADX_CASES: &[AdxCase] = &[
    AdxCase {
        tag: "adx_mono_44100",
        channels: 1,
        sample_rate: 44100,
        chunk: 1024,
    },
    AdxCase {
        tag: "adx_stereo_44100",
        channels: 2,
        sample_rate: 44100,
        chunk: 512,
    },
    AdxCase {
        tag: "adx_mono_22050",
        channels: 1,
        sample_rate: 22050,
        chunk: 1000,
    },
    AdxCase {
        tag: "adx_mono_8000",
        channels: 1,
        sample_rate: 8000,
        chunk: 1024,
    },
];

fn adx_par(case: &AdxCase) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_ADX);
    par.sample_rate = case.sample_rate;
    par.format = AV_SAMPLE_FMT_S16;
    par.ch_layout = ChannelLayout {
        mask: if case.channels == 2 { 0x3 } else { 0x4 },
        nb_channels: case.channels,
    };
    par
}

fn adx_decoder_roundtrip(case: &AdxCase, pkts: &[AVPacket], pcm_samples: usize) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_ADX);
    par.sample_rate = case.sample_rate;
    let mut dec = AdxDecoder::new();
    dec.open(&par).unwrap();
    for p in pkts {
        dec.send_packet(Some(p)).unwrap();
    }
    dec.send_packet(None).unwrap();

    let mut total = 0usize;
    let mut nonzero = false;
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!(f.channels, case.channels);
                total += f.nb_samples as usize;
                for ch in 0..case.channels as usize {
                    nonzero |= f.plane(ch).iter().any(|&b| b != 0);
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{}: decode error {e}", case.tag),
        }
    }
    let expected = pcm_samples.div_ceil(32) * 32;
    assert_eq!(total, expected, "{}: decoded sample count", case.tag);
    assert!(nonzero, "{}: decoded signal is silent", case.tag);
}

#[test]
fn adx_encoder_byte_exact() {
    for case in ADX_CASES {
        let pcm = read("adxenc", &format!("{}.pcm", case.tag));
        let want = read("adxenc", &format!("{}.adx", case.tag));

        let mut enc = AdxEncoder::new();
        enc.open(&adx_par(case)).unwrap();
        let pkts = encode_pcm(&mut enc, &pcm, case.channels, case.sample_rate, case.chunk);
        let got = concat(&pkts);

        // Encoder packets: the muxer's sample-count patch is not ours.
        let mut want_packets = want.clone();
        want_packets[12..16].fill(0);
        assert_eq!(
            got.len(),
            want_packets.len(),
            "{}: encoded size ({} packets)",
            case.tag,
            pkts.len()
        );
        if got != want_packets {
            let first = got
                .iter()
                .zip(want_packets.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want_packets.len()));
            panic!(
                "{}: first difference at byte {first}: got {:02x?} want {:02x?}",
                case.tag,
                &got[first..(first + 8).min(got.len())],
                &want_packets[first..(first + 8).min(want_packets.len())]
            );
        }

        // Re-apply the adx muxer trailer patch: entire file byte-identical.
        let mut patched = got.clone();
        let sample_count = (patched.len() as u64 - 36) / case.channels as u64 / 18 * 32;
        assert!(sample_count <= u64::from(u32::MAX));
        patched[12..16].copy_from_slice(&(sample_count as u32).to_be_bytes());
        assert_eq!(patched, want, "{}: muxer-patched file", case.tag);

        // Header layout: copyright offset points at "(c)CRI".
        let cpy_off = u16::from_be_bytes([want[2], want[3]]) as usize + 4;
        assert_eq!(&want[cpy_off - 6..cpy_off], b"(c)CRI");

        let pcm_samples = pcm.len() / (2 * case.channels as usize);
        adx_decoder_roundtrip(case, &pkts, pcm_samples);
    }
}
