//! MLP / TrueHD oracle test.
//!
//! Fixtures are produced with the system FFmpeg 9.1 (the oracle), whose MLP
//! and TrueHD encoders are lossless:
//!
//! 1. Deterministic multitone+noise PCM WAVs are generated (48 kHz, 16-bit
//!    mono / 24-bit stereo / 24-bit 5.1).
//! 2. `ffmpeg -i in.wav -c:a mlp|truehd -strict -2 -f mlp|truehd out` encodes
//!    them; the raw stream is split into access units with the 12-bit length
//!    prefix every unit carries.
//! 3. `ffmpeg -i out -f s16le|s32le` is the reference decode (the decoder's
//!    native sample format: S16 for 16-bit MLP, S32 for 24-bit MLP/TrueHD).
//! 4. `*_pkts.bin` = the first 20 access units (two major-sync intervals),
//!    `*_ref.raw` = the matching first 20*40 samples of interleaved PCM.
//!
//! Because the codecs are lossless the reference is also byte-identical to
//! the source PCM (verified during generation; the 24-bit WAV samples
//! compare equal to the S32 reference after the <<8 left alignment). During
//! development the complete streams (all 180/240 access units, including
//! the final trimmed frame) were decoded bit-exactly as well, and every
//! rate the encoder supports (44.1/48/88.2/96/176.4/192 kHz) round-tripped
//! losslessly against the oracle.
//!
//! `truehd_atmos` comes from the FATE sample `truehd/atmos.thd`
//! (fate-suite.ffmpeg.org): a real 7.1 TrueHD Atmos stream with four
//! substreams, primitive matrices and the 0x31eb noise generator - paths
//! the FFmpeg encoder never emits (`lossless_matrix_coeffs` is dead code in
//! mlpenc.c). Its first 20 access units and the matching prefix of the
//! oracle s32 decode are embedded.
//!
//! Regenerating (needs system ffmpeg 9.1):
//! `ffmpeg -i in.wav -c:a mlp -strict -2 -f mlp out.mlp`, split access units,
//! `ffmpeg -i out.mlp -f s32le -c:a pcm_s32le ref.raw`.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MLP, AV_CODEC_ID_TRUEHD};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::mlp::MlpDecoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32};

const MLP_MONO16_PKTS: &[u8] = include_bytes!("mlp_mono16_pkts.bin");
const MLP_MONO16_REF: &[u8] = include_bytes!("mlp_mono16_ref.s16");
const MLP_STEREO24_PKTS: &[u8] = include_bytes!("mlp_stereo24_pkts.bin");
const MLP_STEREO24_REF: &[u8] = include_bytes!("mlp_stereo24_ref.s32");
const MLP_51_24_PKTS: &[u8] = include_bytes!("mlp_51_24_pkts.bin");
const MLP_51_24_REF: &[u8] = include_bytes!("mlp_51_24_ref.s32");
const TRUEHD_51_24_PKTS: &[u8] = include_bytes!("truehd_51_24_pkts.bin");
const TRUEHD_51_24_REF: &[u8] = include_bytes!("truehd_51_24_ref.s32");
const TRUEHD_51_24_DMX2CH: &[u8] = include_bytes!("truehd_51_24_dmx2ch.s32");
const TRUEHD_ATMOS_PKTS: &[u8] = include_bytes!("truehd_atmos_pkts.bin");
const TRUEHD_ATMOS_REF: &[u8] = include_bytes!("truehd_atmos_ref.s32");

/// Decode every access unit and return the interleaved output bytes, the
/// per-frame sample counts and the output sample format.
fn decode_ours(
    codec_id: i32,
    channels: i32,
    channel_mask: u64,
    packets: &[u8],
    downmix: Option<u64>,
) -> (Vec<u8>, Vec<i32>, i32) {
    let mut par = AVCodecParameters::new(1, codec_id);
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(channel_mask);

    let mut d = MlpDecoder::new();
    if let Some(mask) = downmix {
        d.set_downmix_layout(mask);
    }
    d.open(&par).unwrap();
    let mut out = Vec::new();
    let mut counts = Vec::new();
    let mut fmt = -1;
    let drain = |d: &mut MlpDecoder, out: &mut Vec<u8>, counts: &mut Vec<i32>, fmt: &mut i32| loop {
        match d.receive_frame() {
            Ok(f) => {
                assert_eq!(f.channels, channels);
                assert_eq!(f.sample_rate, 48000);
                assert_eq!(f.channel_layout, channel_mask);
                *fmt = f.format;
                counts.push(f.nb_samples);
                out.extend_from_slice(f.plane(0));
            }
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    };

    d.send_packet(Some(&AVPacket::new(packets))).unwrap();
    drain(&mut d, &mut out, &mut counts, &mut fmt);
    d.send_packet(None).unwrap();
    drain(&mut d, &mut out, &mut counts, &mut fmt);
    (out, counts, fmt)
}

fn check(
    name: &str,
    codec_id: i32,
    channels: i32,
    bits: i32,
    channel_mask: u64,
    packets: &[u8],
    reference: &[u8],
    downmix: Option<u64>,
) {
    let (ours, counts, fmt) = decode_ours(codec_id, channels, channel_mask, packets, downmix);
    let expected_fmt = if bits > 16 {
        AV_SAMPLE_FMT_S32
    } else {
        AV_SAMPLE_FMT_S16
    };
    assert_eq!(fmt, expected_fmt, "{name}: sample format");

    let bps = if bits > 16 { 4 } else { 2 };
    let nch = channels as usize;
    assert_eq!(
        reference.len() % (bps * nch),
        0,
        "{name}: reference is not whole samples"
    );
    let nsamples = reference.len() / (bps * nch);
    let total: i32 = counts.iter().sum();
    assert_eq!(total as usize, nsamples, "{name}: sample count");
    assert!(counts.iter().all(|&c| c > 0), "{name}: empty frame");

    assert_eq!(ours.len(), reference.len(), "{name}: output size");

    let mut max_err: i64 = 0;
    let mut mismatches = 0usize;
    if bps == 4 {
        for (a, b) in ours.chunks_exact(4).zip(reference.chunks_exact(4)) {
            let a = i32::from_le_bytes([a[0], a[1], a[2], a[3]]);
            let b = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let e = (a as i64 - b as i64).abs();
            if e != 0 {
                mismatches += 1;
                max_err = max_err.max(e);
            }
        }
    } else {
        for (a, b) in ours.chunks_exact(2).zip(reference.chunks_exact(2)) {
            let a = i16::from_le_bytes([a[0], a[1]]);
            let b = i16::from_le_bytes([b[0], b[1]]);
            let e = (a as i64 - b as i64).abs();
            if e != 0 {
                mismatches += 1;
                max_err = max_err.max(e);
            }
        }
    }
    eprintln!(
        "{name}: {} frames, {} samples, {} ch, {bits}-bit, max error {max_err} \
         ({mismatches} mismatching samples)",
        counts.len(),
        nsamples,
        nch
    );
    assert_eq!(mismatches, 0, "{name}: max error {max_err}");
}

#[test]
fn mlp_mono_16bit() {
    check(
        "mlp_mono16",
        AV_CODEC_ID_MLP,
        1,
        16,
        0x4,
        MLP_MONO16_PKTS,
        MLP_MONO16_REF,
        None,
    );
}

#[test]
fn mlp_stereo_24bit() {
    check(
        "mlp_stereo24",
        AV_CODEC_ID_MLP,
        2,
        24,
        0x3,
        MLP_STEREO24_PKTS,
        MLP_STEREO24_REF,
        None,
    );
}

#[test]
fn mlp_51_24bit() {
    check(
        "mlp_51_24",
        AV_CODEC_ID_MLP,
        6,
        24,
        0x3F,
        MLP_51_24_PKTS,
        MLP_51_24_REF,
        None,
    );
}

#[test]
fn truehd_51_24bit() {
    check(
        "truehd_51_24",
        AV_CODEC_ID_TRUEHD,
        6,
        24,
        0x60F,
        TRUEHD_51_24_PKTS,
        TRUEHD_51_24_REF,
        None,
    );
}

/// `downmix stereo`: upstream presents substream 0 (the 2-channel
/// presentation) and stops decoding further substreams.
#[test]
fn truehd_51_24bit_downmix_stereo() {
    check(
        "truehd_51_24_downmix2ch",
        AV_CODEC_ID_TRUEHD,
        2,
        24,
        0x3,
        TRUEHD_51_24_PKTS,
        TRUEHD_51_24_DMX2CH,
        Some(0x3),
    );
}

/// Real 7.1 Atmos stream: 4 substreams, primitive matrices, 0x31eb noise.
#[test]
fn truehd_atmos_71_24bit() {
    check(
        "truehd_atmos",
        AV_CODEC_ID_TRUEHD,
        8,
        24,
        0x63F,
        TRUEHD_ATMOS_PKTS,
        TRUEHD_ATMOS_REF,
        None,
    );
}

fn split_access_units(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 4 <= data.len() {
        let len = ((u16::from_be_bytes([data[off], data[off + 1]]) & 0xfff) as usize) * 2;
        if len < 4 || off + len > data.len() {
            break;
        }
        out.push(&data[off..off + len]);
        off += len;
    }
    out
}

/// A packet stream that starts in the middle (no major sync yet) is skipped
/// until a major sync appears, exactly like upstream `params_valid == 0`.
#[test]
fn mid_stream_start_waits_for_major_sync() {
    let aus = split_access_units(MLP_STEREO24_PKTS);
    assert!(aus.len() > 4);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_MLP);
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    let mut d = MlpDecoder::new();
    d.open(&par).unwrap();

    for au in &aus[1..4] {
        d.send_packet(Some(&AVPacket::new(au))).unwrap();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    }
}
