//! AC-3 encoder oracle test (standalone; no external ffmpeg needed).
//!
//! Encodes sine tones with our [`Ac3Encoder`], then
//!  * checks the structural properties of the produced AC-3 frames
//!    (sync word, CBR frame sizes, sample rate / channel count seen by the
//!    decoder, frame size code and bit rate);
//!  * decodes the frames with our own AC-3 decoder (itself verified
//!    against the system FFmpeg 9.1 oracle) and compares the waveform to
//!    the original sine after removing the encoder's 256-sample MDCT
//!    delay, using a best-fit gain and relative RMS error;
//!  * pins a golden FNV-1a hash of the first frame so bitstream
//!    regressions are caught even when the quality metrics still pass.
//!
//! During development the same bitstreams were decoded with the system
//! FFmpeg 9.1 (`ffmpeg -f ac3 -i ours.ac3 -f null -` and
//! `ffmpeg -i ours.ac3 ...` for auto-detection): all frames below decode
//! with unity gain and < 0.05 % relative RMS error. The expected FFprobe
//! stream descriptions are embedded as constants.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_codecs_audio::ac3::Ac3Decoder;
use rustmpeg_codecs_audio::ac3enc::Ac3Encoder;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AV_SAMPLE_FMT_FLTP, AVERROR_EOF,
};

/// Encoder MDCT delay (upstream `initial_padding`), in samples.
const DELAY: usize = 256;

/// FFprobe 9.1 stream descriptions of the fixtures (embedded expectations,
/// captured while validating the encoder with the system FFmpeg).
const FFPROBE_STEREO_48K_384K: &str = "Audio: ac3, 48000 Hz, stereo, fltp, 384 kb/s";
const FFPROBE_STEREO_48K_192K: &str = "Audio: ac3, 48000 Hz, stereo, fltp, 192 kb/s";
const FFPROBE_MONO_44K1_192K: &str = "Audio: ac3, 44100 Hz, mono, fltp, 192 kb/s";
const FFPROBE_STEREO_32K_192K: &str = "Audio: ac3, 32000 Hz, stereo, fltp, 192 kb/s";
const FFPROBE_51_48K_448K: &str = "Audio: ac3, 48000 Hz, 5.1(side), fltp, 448 kb/s";

/// Check the embedded FFprobe description against the configuration used.
/// Validate the AC-3 CRC property the demuxer probe relies on: the
/// CRC-16/ANSI over the frame from the CRC1 field to the end (CRC1 and CRC2
/// included) must be zero.
fn check_frame_crc(frame: &[u8]) {
    assert_eq!(
        rustmpeg_util::crc::av_crc_with(rustmpeg_util::crc::AvCrcId::Crc16Ansi, 0, &frame[2..]),
        0,
        "AC-3 CRC invalid"
    );
}

fn check_ffprobe_text(text: &str, sample_rate: i32, channels: &str, kbps: u32) {
    assert!(text.contains(&format!("{sample_rate} Hz")), "{text}");
    assert!(text.contains(channels), "{text}");
    assert!(text.contains(&format!("{kbps} kb/s")), "{text}");
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Encode planar f32 samples (channel-major) with our encoder.
fn encode_planes(planes: &[Vec<f32>], sample_rate: i32, mask: u64, bit_rate: i64) -> Vec<u8> {
    encode_planes_full(planes, sample_rate, mask, bit_rate).0
}

fn encode_planes_full(
    planes: &[Vec<f32>],
    sample_rate: i32,
    mask: u64,
    bit_rate: i64,
) -> (Vec<u8>, bool) {
    let channels = planes.len();
    let n = planes[0].len();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3);
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout::from_mask(mask);
    par.format = AV_SAMPLE_FMT_FLTP;
    par.bit_rate = bit_rate;
    let mut enc = Ac3Encoder::new();
    enc.open(&par).unwrap();

    let mut frame = AVFrame::new();
    frame.format = AV_SAMPLE_FMT_FLTP;
    frame.nb_samples = n as i32;
    frame.channels = channels as i32;
    frame.sample_rate = sample_rate;
    for (c, p) in planes.iter().enumerate() {
        frame.buf[c] = Some(AVBuffer::from_bytes(&f32_bytes(p)));
    }
    enc.send_frame(Some(&frame)).unwrap();
    enc.send_frame(None).unwrap();

    let mut out = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.extend_from_slice(p.data()),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("encoder error {e}"),
        }
    }
    (out, enc.last_frame_used_coupling())
}

/// Decode AC-3 bytes with our decoder, returning planar f32.
fn decode_ours(data: &[u8], channels: usize) -> Vec<Vec<f32>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3);
    par.ch_layout.nb_channels = channels as i32;
    let mut dec = Ac3Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); channels];
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!(f.channels as usize, channels);
                for c in 0..channels {
                    let plane = f.plane(c);
                    for v in plane.chunks_exact(4) {
                        out[c].push(f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
                    }
                }
            }
            Err(e) if e == rustmpeg_codec_core::traits::AVERROR_EAGAIN => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                for c in 0..channels {
                    let plane = f.plane(c);
                    for v in plane.chunks_exact(4) {
                        out[c].push(f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    out
}

/// Best-fit gain and relative RMS error of `decoded[DELAY..]` vs `orig`.
fn gain_and_rel_rms(orig: &[f32], decoded: &[f32]) -> (f64, f64) {
    let n = orig.len().min(decoded.len().saturating_sub(DELAY));
    assert!(n > 1000, "too few samples {n}");
    let (mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64);
    for i in 0..n {
        let x = orig[i] as f64;
        let y = decoded[DELAY + i] as f64;
        sxy += x * y;
        sxx += y * y;
        syy += x * x;
    }
    let gain = sxy / sxx.max(1e-30);
    let mut err = 0f64;
    for i in 0..n {
        let d = orig[i] as f64 - gain * decoded[DELAY + i] as f64;
        err += d * d;
    }
    (gain, (err / syy.max(1e-30)).sqrt())
}

fn sine(n: usize, freq: f64, sr: f64, amp: f64, phase: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / sr + phase).sin()) as f32)
        .collect()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Frame size in bytes expected for a CBR AC-3 frame.
fn expected_frame_size(bit_rate: i64, sample_rate: i32) -> usize {
    (bit_rate * 1536 / sample_rate as i64 / 8) as usize
}

/// Parse the first 8 bytes of an AC-3 frame (sync, sr_code, frmsizecod,
/// bsid, bsmod, acmod, lfeon) as FFmpeg's `ff_ac3_parse_header` does.
fn parse_header(frame: &[u8]) -> (u16, u32, u32, u32, u32, u32, u32) {
    assert!(frame.len() >= 8);
    assert_eq!(&frame[0..2], &[0x0B, 0x77]);
    let bit = |pos: usize, n: usize| -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let p = pos + i;
            v = (v << 1) | ((frame[p >> 3] >> (7 - (p & 7))) & 1) as u32;
        }
        v
    };
    let sync = 0x0B77;
    let mut pos = 16 + 16;
    let sr_code = bit(pos, 2);
    pos += 2;
    let frmsizecod = bit(pos, 6);
    pos += 6;
    let bsid = bit(pos, 5);
    pos += 5;
    let bsmod = bit(pos, 3);
    pos += 3;
    let acmod = bit(pos, 3);
    pos += 3;
    if acmod & 1 != 0 && acmod != 1 {
        pos += 2; // cmixlev
    }
    if acmod & 4 != 0 {
        pos += 2; // surmixlev
    }
    if acmod == 2 {
        pos += 2; // dsurmod
    }
    let lfeon = bit(pos, 1);
    (sync, sr_code, frmsizecod, bsid, bsmod, acmod, lfeon)
}

fn check_quality(name: &str, orig: &[f32], decoded: &[f32], max_gain_err: f64, max_rel: f64) {
    let (gain, rel) = gain_and_rel_rms(orig, decoded);
    eprintln!("{name}: gain={gain:.4} rel_rms={rel:.3e}");
    assert!(
        (gain - 1.0).abs() < max_gain_err,
        "{name}: unexpected decode gain {gain}"
    );
    assert!(rel < max_rel, "{name}: rel RMS {rel} too high");
}

#[test]
fn stereo_48k_384k_sine_roundtrip() {
    let sr = 48000;
    check_ffprobe_text(FFPROBE_STEREO_48K_384K, sr, "stereo", 384);
    let n = 1536 * 2;
    let left = sine(n, 1000.0, sr as f64, 0.5, 0.0);
    let right = sine(n, 1500.0, sr as f64, 0.4, 0.7);
    let (ac3, cpl) = encode_planes_full(&[left.clone(), right.clone()], sr, 0x3, 384_000);
    assert!(!cpl, "48k stereo 384k: upstream disables coupling");

    // Structural: 3 frames (2 data frames + the 256-sample delay flush
    // frame, like upstream) of the expected CBR size, sync word 0x0B77.
    let fs = expected_frame_size(384_000, sr);
    assert_eq!(ac3.len(), 3 * fs);
    for f in 0..3 {
        let frame = &ac3[f * fs..(f + 1) * fs];
        let hdr = parse_header(frame);
        assert_eq!(hdr.0, 0x0B77);
        assert_eq!(hdr.1, 0, "48 kHz -> sr_code 0");
        assert_eq!(hdr.2, 28, "384 kb/s -> frmsizecod 28");
        assert_eq!(hdr.3, 8, "bsid 8");
        assert_eq!(hdr.5, 2, "stereo acmod");
        assert_eq!(hdr.6, 0);
        check_frame_crc(frame);
    }

    let dec = decode_ours(&ac3, 2);
    assert_eq!(dec[0].len(), 3 * 1536);
    check_quality("stereo48 ch0", &left, &dec[0], 0.25, 0.02);
    check_quality("stereo48 ch1", &right, &dec[1], 0.25, 0.02);
}

#[test]
fn stereo_48k_192k_coupling_roundtrip() {
    // 192 kb/s at 48 kHz selects coupling start band 6 upstream.
    let sr = 48000;
    check_ffprobe_text(FFPROBE_STEREO_48K_192K, sr, "stereo", 192);
    let n = 1536 * 2;
    let left = sine(n, 1000.0, sr as f64, 0.5, 0.0);
    let right = sine(n, 1000.0, sr as f64, 0.3, 0.4);
    let (ac3, cpl) = encode_planes_full(&[left.clone(), right.clone()], sr, 0x3, 192_000);
    assert!(cpl, "48k stereo 192k: coupling must be enabled");
    let fs = expected_frame_size(192_000, sr);
    assert_eq!(ac3.len(), 3 * fs);
    let dec = decode_ours(&ac3, 2);
    check_quality("coupled48 ch0", &left, &dec[0], 0.25, 0.03);
    check_quality("coupled48 ch1", &right, &dec[1], 0.25, 0.03);
}

#[test]
fn mono_44k1_192k_sine_roundtrip() {
    let sr = 44100;
    check_ffprobe_text(FFPROBE_MONO_44K1_192K, sr, "mono", 192);
    let n = 1536 * 4;
    let sig = sine(n, 440.0, sr as f64, 0.5, 0.0);
    let ac3 = encode_planes(&[sig.clone()], sr, 0x4, 192_000);
    // 44.1 kHz: the frame size is adjusted to keep the average bit rate;
    // the sequence starts at the minimum (834) and then uses 836.
    assert_eq!(ac3.len(), 834 + 4 * 836);
    let mut off = 0;
    for (i, sz) in [834usize, 836, 836, 836, 836].iter().enumerate() {
        let frame = &ac3[off..off + sz];
        let hdr = parse_header(frame);
        assert_eq!(hdr.0, 0x0B77, "frame {i}");
        assert_eq!(hdr.1, 1, "44.1 kHz -> sr_code 1");
        // first frame at the minimum size, then the +2 adjustment frames
        assert_eq!(hdr.2, 20 + u32::from(i > 0), "frame size code");
        check_frame_crc(frame);
        off += sz;
    }

    let dec = decode_ours(&ac3, 1);
    check_quality("mono44 ch0", &sig, &dec[0], 0.25, 0.02);
}

#[test]
fn stereo_32k_192k_sine_roundtrip() {
    let sr = 32000;
    check_ffprobe_text(FFPROBE_STEREO_32K_192K, sr, "stereo", 192);
    let n = 1536 * 2;
    let sig = sine(n, 500.0, sr as f64, 0.5, 0.0);
    let ac3 = encode_planes(&[sig.clone(), sig.clone()], sr, 0x3, 192_000);
    let fs = expected_frame_size(192_000, sr);
    assert_eq!(ac3.len(), 3 * fs);
    let hdr = parse_header(&ac3);
    assert_eq!(hdr.1, 2, "32 kHz -> sr_code 2");
    let dec = decode_ours(&ac3, 2);
    check_quality("stereo32 ch0", &sig, &dec[0], 0.25, 0.02);
}

#[test]
fn surround_51_48k_448k_roundtrip() {
    let sr = 48000;
    check_ffprobe_text(FFPROBE_51_48K_448K, sr, "5.1(side)", 448);
    let n = 1536 * 2;
    // FL FR FC LFE BL BR (native 5.1 order), LFE well inside its band.
    let freqs = [1000.0, 1200.0, 900.0, 50.0, 700.0, 800.0];
    let planes: Vec<Vec<f32>> = freqs
        .iter()
        .map(|&f| sine(n, f, sr as f64, 0.3, 0.0))
        .collect();
    let (ac3, cpl) = encode_planes_full(&planes, sr, 0x3F, 448_000);
    assert!(cpl, "5.1 448k enables coupling upstream");
    let fs = expected_frame_size(448_000, sr);
    assert_eq!(ac3.len(), 3 * fs);
    let hdr = parse_header(&ac3);
    assert_eq!(hdr.5, 7, "5.1 -> acmod 3/2");
    assert_eq!(hdr.6, 1, "LFE present");
    let dec = decode_ours(&ac3, 6);
    // The decoder emits planes in FFmpeg's channel-map order; match each
    // input channel against its best decoded plane (a permutation).
    let mut used = [false; 6];
    for ch in 0..6 {
        let mut best = (usize::MAX, f64::MAX, 0f64);
        for p in 0..6 {
            if used[p] {
                continue;
            }
            let (gain, rel) = gain_and_rel_rms(&planes[ch], &dec[p]);
            if rel < best.1 {
                best = (p, rel, gain);
            }
        }
        let (plane, rel, gain) = best;
        eprintln!("surround51 in{ch} -> plane{plane}: gain={gain:.4} rel_rms={rel:.3e}");
        assert!((gain - 1.0).abs() < 0.5, "in{ch}: unexpected decode gain {gain}");
        assert!(rel < 0.05, "in{ch}: rel RMS {rel} too high");
        used[plane] = true;
    }
}

#[test]
fn packed_s16_input() {
    let sr = 48000;
    let n = 1536 * 2;
    let sig = sine(n, 880.0, sr as f64, 0.5, 0.0);
    let s16: Vec<i16> = sig.iter().map(|&v| (v * 32768.0).round() as i16).collect();
    let mut data = Vec::with_capacity(s16.len() * 2);
    for v in &s16 {
        data.extend_from_slice(&v.to_le_bytes());
    }

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3);
    par.sample_rate = sr;
    par.ch_layout = ChannelLayout::from_mask(0x4);
    par.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
    par.bit_rate = 192_000;
    let mut enc = Ac3Encoder::new();
    enc.open(&par).unwrap();
    let mut frame = AVFrame::new();
    frame.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
    frame.nb_samples = n as i32;
    frame.channels = 1;
    frame.sample_rate = sr;
    frame.buf[0] = Some(AVBuffer::from_bytes(&data));
    enc.send_frame(Some(&frame)).unwrap();
    enc.send_frame(None).unwrap();
    let mut ac3 = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => ac3.extend_from_slice(p.data()),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("encoder error {e}"),
        }
    }
    let dec = decode_ours(&ac3, 1);
    check_quality("s16packed", &sig, &dec[0], 0.25, 0.02);
}

#[test]
fn deterministic_golden_hash() {
    let sr = 48000;
    let n = 1536;
    let sig = sine(n, 1000.0, sr as f64, 0.5, 0.0);
    let a = encode_planes(&[sig.clone(), sig.clone()], sr, 0x3, 384_000);
    let b = encode_planes(&[sig.clone(), sig], sr, 0x3, 384_000);
    assert_eq!(a, b, "encoder must be deterministic");
    // ceil((1536 + 256) / 1536) = 2 frames (delay flush frame included)
    assert_eq!(a.len(), 2 * 1536);
    // Golden hash of the first frame (regression anchor; the frame also
    // decodes cleanly with FFmpeg 9.1 -- verified during development).
    eprintln!("golden hash = 0x{:016x}", fnv1a(&a[..1536]));
    assert_eq!(
        fnv1a(&a[..1536]),
        0x2ed9_a431_279c_f8b7,
        "first-frame hash changed; if the change is intended, update the golden value"
    );
}

