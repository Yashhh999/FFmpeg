//! Oracle test against system FFmpeg 9.1 (Gyan) output.
//!
//! Fixtures (generated once, committed):
//! - `fixtures/sine1000_44100.wav`: `ffmpeg -f lavfi -i
//!   "sine=frequency=1000:duration=0.5:sample_rate=44100" -ac 1 -c:a
//!   pcm_s16le ...` (mono s16, 22050 samples, peak 4095/32768).
//! - `fixtures/sine1000_44100_to_22050.f32le`: `ffmpeg -i
//!   sine1000_44100.wav -ar 22050 -f f32le ...` (11025 f32 samples).
//!
//! The CLI default aresample engine in this FFmpeg build is the *swr*
//! Kaiser sinc (`-resampler` default `swr`), not soxr: the fixture is
//! bit-identical to an explicit `aresample=resampler=swr` run and differs
//! from `resampler=soxr` by up to ~0.0029 absolute. Our port is the same
//! kernel family in f32 (C used its S16P fixed-point path for this graph),
//! so we assert length, interior RMS difference, RMS ratio and frequency
//! content — not bit equality. Edge samples (first/last 512) are excluded
//! from the RMS comparison: reflection vs C's initial-buffer inversion and
//! flush reflection differ there in detail.

use rustmpeg_swresample::resample::{output_sample_count, resample_planar};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// Minimal RIFF walker: extract s16le samples from the `data` chunk.
fn wav_s16_samples(wav: &[u8]) -> Vec<f32> {
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    let mut off = 12usize;
    while off + 8 <= wav.len() {
        let id = &wav[off..off + 4];
        let size = u32::from_le_bytes(wav[off + 4..off + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            let data = &wav[off + 8..(off + 8 + size).min(wav.len())];
            return data
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect();
        }
        off += 8 + size + (size & 1); // chunks are word-aligned
    }
    panic!("no data chunk in wav fixture");
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64).sqrt()
}

fn amplitude_at(x: &[f32], freq: f64, rate: i32) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for (i, v) in x.iter().enumerate() {
        let p = 2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64;
        s += *v as f64 * p.sin();
        c += *v as f64 * p.cos();
    }
    2.0 * (s * s + c * c).sqrt() / x.len().max(1) as f64
}

#[test]
fn ffmpeg_oracle_downsample_44100_to_22050() {
    let input = wav_s16_samples(&fixture("sine1000_44100.wav"));
    assert_eq!(input.len(), 22050);
    let oracle_bytes = fixture("sine1000_44100_to_22050.f32le");
    let oracle: Vec<f32> = oracle_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(oracle.len(), 11025);

    let ours = resample_planar(&[&input], 44100, 22050).unwrap();
    assert_eq!(ours.len(), 1);
    assert_eq!(
        ours[0].len(),
        output_sample_count(input.len(), 44100, 22050)
    );
    assert_eq!(ours[0].len(), oracle.len());

    let skip = 512usize;
    let a = &ours[0][skip..ours[0].len() - skip];
    let b = &oracle[skip..oracle.len() - skip];
    let diff = (a
        .iter()
        .zip(b)
        .map(|(p, q)| {
            let d = *p as f64 - *q as f64;
            d * d
        })
        .sum::<f64>()
        / a.len() as f64)
        .sqrt();
    let rel = diff / rms(b);
    assert!(
        rel < 1e-3,
        "interior RMS diff vs ffmpeg oracle: rel {rel:e} (abs {diff:e})"
    );

    // Amplitude / frequency content agree with the oracle.
    let rms_ratio = rms(a) / rms(b);
    assert!((rms_ratio - 1.0).abs() < 0.01, "rms ratio {rms_ratio}");
    let amp_ours = amplitude_at(a, 1000.0, 22050);
    let amp_oracle = amplitude_at(b, 1000.0, 22050);
    assert!(
        (amp_ours / amp_oracle - 1.0).abs() < 0.01,
        "1000 Hz amp ours {amp_ours} oracle {amp_oracle}"
    );
    let off = amplitude_at(a, 1137.0, 22050);
    assert!(off < 0.05 * amp_ours, "off-freq amp {off} vs {amp_ours}");
}
