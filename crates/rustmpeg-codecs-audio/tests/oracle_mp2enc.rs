//! MP2 encoder oracle tests: byte-identical output vs system FFmpeg 9.1.
//!
//! Fixtures under `tests/mp2enc/` were generated with:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=<sr>:duration=0.3 -ac <n> \
//!        -c:a pcm_s16le -f s16le <tag>.pcm
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=<sr>:duration=0.3 -ac <n> \
//!        -c:a <mp2|mp2fixed> -b:a <br> -f mp2 <tag>.mp2
//! ```
//!
//! The PCM fixture is exactly what the encoder receives; the encoder (like
//! `encode.c`) splits it into 1152-sample frames and pads the tail with
//! silence. `<mp2>` covers the float encoder, `<mp2fixed>` the fixed-point
//! one (both live in `mpegaudioenc.c`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MP2, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Encoder;
use rustmpeg_codecs_audio::mp2enc::Mp2Encoder;
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AVBuffer, AVFrame};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mp2enc")
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(data_dir().join(name)).unwrap_or_else(|e| panic!("missing fixture {name}: {e}"))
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

#[allow(clippy::too_many_arguments)]
fn run(
    tag: &str,
    fixed: bool,
    channels: i32,
    sample_rate: i32,
    bit_rate: i64,
    chunk_samples: usize,
) {
    let pcm = read(&format!("{tag}.pcm"));
    let want = read(&format!("{tag}.mp2"));

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP2);
    par.sample_rate = sample_rate;
    par.bit_rate = bit_rate;
    par.ch_layout = ChannelLayout {
        mask: if channels == 2 { 0x3 } else { 0x4 },
        nb_channels: channels,
    };

    let mut enc = if fixed {
        Mp2Encoder::new_fixed()
    } else {
        Mp2Encoder::new()
    };
    enc.open(&par).unwrap();

    // Feed in chunks like the generic encode.c FIFO would.
    let bytes_per_sample = 2 * channels as usize;
    let chunk = chunk_samples.max(1) * bytes_per_sample;
    for part in pcm.chunks(chunk) {
        let f = frame_from_pcm(part, channels, sample_rate);
        enc.send_frame(Some(&f)).unwrap();
    }
    enc.send_frame(None).unwrap();

    let mut got = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => got.extend_from_slice(p.data()),
            Err(_) => break,
        }
    }

    assert_eq!(got.len(), want.len(), "{tag}: encoded size");
    if got != want {
        let first = got
            .iter()
            .zip(want.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(want.len()));
        panic!(
            "{tag}: first difference at byte {first}: got {:02x?} want {:02x?}",
            &got[first..(first + 8).min(got.len())],
            &want[first..(first + 8).min(want.len())]
        );
    }
}

#[test]
fn mp2_44100_stereo_192k_byte_exact() {
    run("st_44100_192", false, 2, 44100, 192000, 1152);
}

#[test]
fn mp2_44100_mono_192k_byte_exact() {
    run("mono_44100_192", false, 1, 44100, 192000, 1024);
}

#[test]
fn mp2_48000_stereo_192k_byte_exact() {
    run("st_48000_192", false, 2, 48000, 192000, 1152);
}

#[test]
fn mp2_22050_mono_64k_lsf_byte_exact() {
    run("mono_22050_64", false, 1, 22050, 64000, 1152);
}

#[test]
fn mp2fixed_44100_stereo_192k_byte_exact() {
    run("st_44100_192_fixed", true, 2, 44100, 192000, 1152);
}

#[test]
fn mp2_44100_mono_48k_byte_exact() {
    // 48 kb/s mono 44.1 kHz -> allocation table 2.
    run("mono_44100_48", false, 1, 44100, 48000, 1152);
}

#[test]
fn mp2_32000_mono_48k_byte_exact() {
    // 48 kb/s mono 32 kHz -> allocation table 3 (freq_index 2).
    run("mono_32000_48", false, 1, 32000, 48000, 1152);
}
