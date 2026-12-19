//! Oracle differential for the FLAC DSP ports:
//! `libavcodec/flacdsp.c` (+ `flacdsp_template.c`, the LPC helpers) and
//! `libavcodec/flacencdsp.c` (+ `flacdsp_lpc_template.c`).
//!
//! Two layers:
//! 1. Direct: every instantiated DSP function is compared against a
//!    straightforward scalar reference written from the de-obfuscation
//!    comment in the upstream template, for all LPC orders 0..=32, all
//!    four channel-decorrelation modes and all four sample formats.
//! 2. Through the codec: the FLAC decoder (which now calls the DSP for LPC
//!    synthesis, wasted-bit restore and decorrelation) is checked
//!    sample-exactly on the stored oracle stream, and - when system ffmpeg
//!    is on PATH - on freshly encoded LPC-heavy 16-bit and 24-bit streams
//!    against ffmpeg's own decode.
//!
//! Never-panic coverage: every function is called with len 0, odd lengths,
//! orders larger than the buffers, out-of-range qlevel/shift values and
//! undersized output planes.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{ChannelLayout, AVCodecParameters};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::flac::FlacDecoder;
use rustmpeg_codecs_audio::flacdsp::{
    flac_lpc_16_c, flac_lpc_32_c, flac_lpc_33_c, flac_wasted_32_c, flac_wasted_33_c, FlacDspContext,
    FlacSampleFormat,
};
use rustmpeg_codecs_audio::flacencdsp::{flac_lpc_encode_c_16, flac_lpc_encode_c_32, FlacEncDspContext};
use rustmpeg_util::AVPacket;
use std::process::Command;

fn lcg(state: &mut u32) -> i32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state as i32
}

/// Scalar 16-bit LPC reference (wrapping unsigned 32-bit arithmetic).
/// The FLAC decoder stores coefficients reversed: `coeffs[0]` pairs with the
/// oldest sample `decoded[i - order]`.
fn lpc16_ref(decoded: &mut [i32], coeffs: &[i32], order: usize, qlevel: u32) {
    for i in order..decoded.len() {
        let mut sum: i32 = 0;
        for j in 0..order {
            sum = sum.wrapping_add((coeffs[j] as u32).wrapping_mul(decoded[i - order + j] as u32) as i32);
        }
        decoded[i] = (decoded[i] as u32).wrapping_add(sum.wrapping_shr(qlevel) as u32) as i32;
    }
}

#[test]
fn lpc16_all_orders_match_scalar_reference() {
    let mut st = 0x1234_5678u32;
    for order in 0..=32usize {
        for len in [order, order + 1, order + 2, 33, 64, 65] {
            let samples: Vec<i32> = (0..len).map(|_| lcg(&mut st) >> 8).collect();
            let coeffs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 20).collect();
            let qlevel = (st % 15) as u32;
            let mut a = samples.clone();
            let mut b = samples;
            flac_lpc_16_c(&mut a, &coeffs, order, qlevel, len);
            lpc16_ref(&mut b, &coeffs, order, qlevel);
            assert_eq!(a, b, "order {order} len {len} qlevel {qlevel}");
        }
    }
}

#[test]
fn lpc32_all_orders_match_i64_reference() {
    let mut st = 0x9E37_79B9u32;
    for order in 0..=32usize {
        let len = 65;
        let samples: Vec<i32> = (0..len).map(|_| lcg(&mut st)).collect();
        let coeffs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 16).collect();
        let qlevel = (st % 15) as u32;
        let mut a = samples.clone();
        flac_lpc_32_c(&mut a, &coeffs, order, qlevel, len);
        let mut b = samples;
        for i in order..len {
            let mut sum: i64 = 0;
            for j in 0..order {
                sum += i64::from(coeffs[j]) * i64::from(b[i - order + j]);
            }
            b[i] = b[i].wrapping_add((sum >> qlevel) as i32);
        }
        assert_eq!(a, b, "order {order}");
    }
}

#[test]
fn lpc33_matches_u64_reference() {
    let mut st = 0xDEAD_BEEFu32;
    let len = 48;
    for order in [0usize, 1, 2, 4, 8, 12, 32] {
        let decoded: Vec<i64> = (0..len).map(|i| (i as i64 - 24) << 27).collect();
        let residual: Vec<i32> = (0..len).map(|_| lcg(&mut st) >> 3).collect();
        let coeffs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 18).collect();
        let qlevel = 9u32;
        let mut a = decoded.clone();
        flac_lpc_33_c(&mut a, &residual, &coeffs, order, qlevel, len);
        let mut b = decoded;
        for i in order..len {
            let mut sum: i64 = 0;
            for j in 0..order {
                sum = sum.wrapping_add((coeffs[j] as i64 as u64).wrapping_mul(b[i - order + j] as u64) as i64);
            }
            b[i] = (residual[i] as i64 as u64).wrapping_add((sum >> qlevel) as u64) as i64;
        }
        assert_eq!(a, b, "order {order}");
    }
}

#[test]
fn wasted_helpers() {
    let mut d = [1i32, -2, 3, 0x4000_0001u32 as i32];
    flac_wasted_32_c(&mut d, 1, 4);
    assert_eq!(d, [2, -4, 6, 0x8000_0002u32 as i32]);
    let mut w = [0i64; 3];
    flac_wasted_33_c(&mut w, &[-1, 2, -3], 2, 3);
    assert_eq!(w, [-4, 8, -12]);
}

#[test]
fn decorrelate_all_modes_and_formats_match_reference() {
    let mut st = 0x0BAD_F00Du32;
    for channels in [1usize, 2, 4] {
        // Modes 1..3 take two channels by construction upstream.
        let max_mode = if channels >= 2 { 4 } else { 1 };
        let len = 19;
        let input: Vec<Vec<i32>> =
            (0..channels).map(|_| (0..len).map(|_| lcg(&mut st)).collect()).collect();
        for fmt in [
            FlacSampleFormat::S16,
            FlacSampleFormat::S16P,
            FlacSampleFormat::S32,
            FlacSampleFormat::S32P,
        ] {
            let planar = matches!(fmt, FlacSampleFormat::S16P | FlacSampleFormat::S32P);
            let wide = matches!(fmt, FlacSampleFormat::S32 | FlacSampleFormat::S32P);
            let shift = 3u32;
            let planes = if planar { channels } else { 1 };
            let sample_bytes = if wide { 4 } else { 2 };
            let plane_len = len * sample_bytes * if planar { 1 } else { channels };
            let dsp = FlacDspContext::new(fmt, channels);
            for mode in 0..max_mode {
                let mut out = vec![vec![0u8; plane_len]; planes];
                (dsp.decorrelate[mode])(&mut out, &input, channels, len, shift);
                let get = |out: &[Vec<u8>], c: usize, i: usize| -> i32 {
                    let (plane, pos) = if planar { (c, i) } else { (0, i * channels + c) };
                    if wide {
                        let o = pos * 4;
                        i32::from_le_bytes([out[plane][o], out[plane][o + 1], out[plane][o + 2], out[plane][o + 3]])
                    } else {
                        let o = pos * 2;
                        i32::from(i16::from_le_bytes([out[plane][o], out[plane][o + 1]]))
                    }
                };
                for i in 0..len {
                    let expect: Vec<i32> = match mode {
                        0 => (0..channels)
                            .map(|c| (input[c][i] as u32).wrapping_shl(shift) as i32)
                            .collect(),
                        1 => {
                            let a = input[0][i] as u32;
                            let b = input[1][i] as u32;
                            vec![a.wrapping_shl(shift) as i32, a.wrapping_sub(b).wrapping_shl(shift) as i32]
                        }
                        2 => {
                            let a = input[0][i] as u32;
                            let b = input[1][i] as u32;
                            vec![a.wrapping_add(b).wrapping_shl(shift) as i32, b.wrapping_shl(shift) as i32]
                        }
                        _ => {
                            let mut a = input[0][i] as u32;
                            let b = input[1][i];
                            a = a.wrapping_sub((b >> 1) as u32);
                            vec![a.wrapping_add(b as u32).wrapping_shl(shift) as i32, a.wrapping_shl(shift) as i32]
                        }
                    };
                    for (c, e) in expect.iter().enumerate() {
                        let got = get(&out, c, i);
                        let want = if wide { *e } else { i32::from(*e as i16) };
                        assert_eq!(got, want, "mode {mode} ch {channels} fmt {fmt:?} c {c} i {i}");
                    }
                }
            }
        }
    }
}

#[test]
fn encdsp_all_orders_match_reference() {
    let mut st = 0x2468_ACE0u32;
    let enc = FlacEncDspContext::new();
    for order in 1..=32usize {
        for len in [order, order + 1, order + 2, 33, 64, 65] {
            let smp: Vec<i32> = (0..len).map(|_| lcg(&mut st) >> 8).collect();
            let coefs: Vec<i32> = (0..order).map(|_| lcg(&mut st) >> 24).collect();
            let shift = (st % 15) as u32;

            let mut a = vec![0i32; len];
            (enc.lpc16_encode)(&mut a, &smp, len, order, &coefs, shift);
            for i in order..len {
                let mut p: i32 = 0;
                for j in 0..order {
                    p = p.wrapping_add(coefs[j].wrapping_mul(smp[i - 1 - j]));
                }
                assert_eq!(a[i], smp[i].wrapping_sub(p >> shift), "16 order {order} len {len} i {i}");
            }

            let smp32: Vec<i32> = (0..len).map(|_| lcg(&mut st)).collect();
            let mut b = vec![0i32; len];
            (enc.lpc32_encode)(&mut b, &smp32, len, order, &coefs, shift);
            for i in order..len {
                let mut p: i64 = 0;
                for j in 0..order {
                    p = p.wrapping_add(i64::from(coefs[j]).wrapping_mul(i64::from(smp32[i - 1 - j])));
                }
                let clipped = p.wrapping_shr(shift).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                assert_eq!(b[i], smp32[i].wrapping_sub(clipped), "32 order {order} len {len} i {i}");
            }
        }
    }
}

#[test]
fn dsp_never_panics_on_degenerate_buffers() {
    let mut st = 0x5EED_1234u32;
    for len in [0usize, 1, 2, 3, 5, 32, 33] {
        let samples: Vec<i32> = (0..len).map(|_| lcg(&mut st)).collect();
        let coeffs: Vec<i32> = (0..3).map(|_| lcg(&mut st)).collect();
        for order in [0usize, 1, 2, 3, 8, 40] {
            for qlevel in [0u32, 15, 31, 32, 63] {
                let mut d = samples.clone();
                flac_lpc_16_c(&mut d, &coeffs, order, qlevel, len);
                let mut d = samples.clone();
                flac_lpc_32_c(&mut d, &coeffs, order, qlevel, len);
                let mut d64: Vec<i64> = samples.iter().map(|&x| i64::from(x)).collect();
                flac_lpc_33_c(&mut d64, &samples, &coeffs, order, qlevel, len);
                flac_wasted_32_c(&mut d, 31, len);
                flac_wasted_33_c(&mut d64, &samples, 31, len);
            }
        }
        for fmt in [FlacSampleFormat::S16, FlacSampleFormat::S16P, FlacSampleFormat::S32, FlacSampleFormat::S32P] {
            let dsp = FlacDspContext::new(fmt, 2);
            let input = vec![samples.clone(), samples.clone()];
            let mut out = vec![Vec::new(); 2];
            for mode in 0..4 {
                (dsp.decorrelate[mode])(&mut out, &input, 2, len, 0);
            }
        }
        let enc = FlacEncDspContext::new();
        for order in [0usize, 1, 3, 40] {
            for shift in [0u32, 15, 31, 32, 40] {
                let mut res = vec![0i32; len];
                (enc.lpc16_encode)(&mut res, &samples, len, order, &coeffs, shift);
                (enc.lpc32_encode)(&mut res, &samples, len, order, &coeffs, shift);
                (enc.lpc16_encode)(&mut res[..0], &samples, len, order, &coeffs, shift);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Through the decoder
// ---------------------------------------------------------------------------

fn decode_own(tag: &str, stream: &[u8], channels: usize, sample_rate: i32, wide: bool) -> Vec<Vec<i32>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_FLAC);
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout { mask: if channels == 1 { 0x4 } else { 0x3 }, nb_channels: channels as i32 };
    let mut dec = FlacDecoder::new();
    dec.open(&par).unwrap_or_else(|e| panic!("{tag}: open failed: {e}"));
    dec.send_packet(Some(&AVPacket::new(stream)))
        .unwrap_or_else(|e| panic!("{tag}: send_packet failed: {e}"));
    let mut out: Vec<Vec<i32>> = vec![Vec::new(); channels];
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!(f.channels as usize, channels);
                for (c, plane) in out.iter_mut().enumerate() {
                    let data = f.plane(c);
                    if wide {
                        for chunk in data.chunks_exact(4) {
                            plane.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                        }
                    } else {
                        for chunk in data.chunks_exact(2) {
                            plane.push(i32::from(i16::from_le_bytes([chunk[0], chunk[1]])));
                        }
                    }
                }
            }
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(e) => panic!("own decoder error {e}"),
        }
    }
    out
}

#[test]
fn decodes_stored_oracle_stream_sample_exact() {
    // The existing 16-bit oracle fixture: decoder output (now produced via
    // flacdsp decorrelate/lpc) must still match the stored reference.
    let data = std::fs::read("tests/t_oracle.flac").unwrap();
    let reference = std::fs::read("tests/t_ref.s16").unwrap();
    let planes = decode_own("oracle", &data, 1, 22050, false);
    let got: Vec<u8> = planes[0].iter().flat_map(|&s| (s as i16).to_le_bytes()).collect();
    assert_eq!(got, reference);
}

/// Resolve the *system* ffmpeg (workspace `target` dir shadows it on PATH).
fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(exe);
        let in_target = candidate.components().any(|c| c.as_os_str() == "target");
        if !in_target && candidate.is_file() {
            return Some(candidate.into_os_string());
        }
    }
    None
}

fn tmp_path(tag: &str, ext: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("rustmpeg_flac_dsp_{}_{tag}.{ext}", std::process::id()))
}

#[test]
fn decodes_ffmpeg_lpc_streams_sample_exact() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("skipping: system ffmpeg not on PATH");
        return;
    };

    // (tag, input sample format of the generated WAV, output wide?, extra encode args)
    // compression_level 12 forces high-order LPC subframes; the WAV depths
    // select the stream bps so the decoder picks lpc16 or lpc32 and a
    // non-zero sample shift in the decorrelator.
    let cases: [(&str, &str, bool, &[&str]); 3] = [
        ("s16_stereo", "s16", false, &[]),
        ("s24_stereo", "s24", true, &[]),
        ("s32_stereo_indep", "s32", true, &["-ch_mode", "indep"]),
    ];
    for (tag, depth, wide, extra) in cases {
        let wav_path = tmp_path(tag, "wav");
        let flac_path = tmp_path(tag, "flac");
        let raw_path = tmp_path(tag, "raw");
        let pcm = match depth {
            "s24" => "pcm_s24le",
            "s32" => "pcm_s32le",
            _ => "pcm_s16le",
        };
        // Source WAV: stereo, 44100 Hz, 0.25 s of two tones.
        let out = Command::new(&ffmpeg)
            .args(["-y", "-hide_banner", "-loglevel", "error"])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=0.25"])
            .args(["-f", "lavfi", "-i", "sine=frequency=660:sample_rate=44100:duration=0.25"])
            .args(["-filter_complex", "[0:a][1:a]amerge=inputs=2[a]", "-map", "[a]"])
            .args(["-c:a", pcm])
            .arg(&wav_path)
            .output()
            .expect("run ffmpeg");
        assert!(out.status.success(), "ffmpeg wav failed: {}", String::from_utf8_lossy(&out.stderr));

        let mut cmd = Command::new(&ffmpeg);
        cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&wav_path)
            .args(["-c:a", "flac", "-compression_level", "12"]) // 12 = max LPC search
            .args(extra)
            .arg(&flac_path);
        let out = cmd.output().expect("run ffmpeg");
        assert!(out.status.success(), "ffmpeg encode failed: {}", String::from_utf8_lossy(&out.stderr));

        let stream = std::fs::read(&flac_path).unwrap();
        let own = decode_own(tag, &stream, 2, 44100, wide);

        let out = Command::new(&ffmpeg)
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&flac_path)
            .args(["-f", if wide { "s32le" } else { "s16le" }, "-acodec", if wide { "pcm_s32le" } else { "pcm_s16le" }])
            .arg(&raw_path)
            .output()
            .expect("run ffmpeg decode");
        assert!(out.status.success(), "ffmpeg decode failed: {}", String::from_utf8_lossy(&out.stderr));
        let raw = std::fs::read(&raw_path).unwrap();
        let _ = std::fs::remove_file(&wav_path);
        let _ = std::fs::remove_file(&flac_path);
        let _ = std::fs::remove_file(&raw_path);
        let interleaved: Vec<i32> = if wide {
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else {
            raw.chunks_exact(2)
                .map(|c| i32::from(i16::from_le_bytes([c[0], c[1]])))
                .collect()
        };
        let reference: Vec<Vec<i32>> = (0..2)
            .map(|ch| interleaved.iter().skip(ch).step_by(2).copied().collect())
            .collect();
        assert_eq!(own, reference, "{tag}: decoder output differs from ffmpeg");
    }
}
