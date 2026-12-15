//! ALAC oracle tests.
//!
//! Fixtures were produced with the system FFmpeg 9.1 (`-c:a alac`, ipod/m4a
//! container) and decoded by it to raw PCM (`-f s16le` / `-f s32le`); the
//! magic cookie and the demuxed packets were extracted with ffprobe
//! `-show_data`. Everything needed is embedded in `alac_*_{extradata,pkts,
//! ref}.hex`, so the tests run standalone without ffmpeg.
//!
//! Coverage:
//! * `alac_st16`   - stereo 16-bit, 44.1 kHz, two packets (full + short frame)
//! * `alac_mono16` - mono 16-bit, 44.1 kHz
//! * `alac_st24`   - stereo 24-bit (`s32p` input), 48 kHz, extra-bits path
//! * `alac_verb`   - stereo 16-bit verbatim (uncompressed elements)
//! * `alac_51`     - 5.1, 44.1 kHz (channel element order / layout offsets)
//!
//! The encoder tests are self-contained: encode a generated signal, decode
//! it with our own decoder and require a sample-exact roundtrip, plus
//! structural checks on the produced packets/cookie.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder as _, Encoder as _};
use rustmpeg_codecs_audio::alac::{AlacConfig, AlacDecoder, AlacEncoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P, AVBuffer, AVFrame, AVPacket, AVERROR_EOF,
};

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn packets(hex: &str) -> Vec<Vec<u8>> {
    hex.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(hex_bytes)
        .collect()
}

fn mask_for(channels: usize) -> u64 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x13F,
        8 => 0xFF,
        _ => 0,
    }
}

/// Decode packets with `AlacDecoder`; returns (sample_format, planar i32).
fn decode(
    extradata: &[u8],
    packets: &[Vec<u8>],
    channels: usize,
    sample_rate: i32,
) -> (i32, Vec<Vec<i32>>) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ALAC);
    par.extradata = extradata.to_vec();
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout::from_mask(mask_for(channels));
    let mut dec = AlacDecoder::new();
    dec.open(&par).expect("open alac decoder");

    let mut planes: Vec<Vec<i32>> = vec![Vec::new(); channels];
    let mut fmt = -1;
    for pkt in packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).expect("send packet");
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    fmt = f.format;
                    assert_eq!(f.channels as usize, channels);
                    assert_eq!(f.sample_rate, sample_rate);
                    assert_eq!(f.channel_layout, mask_for(channels));
                    for (ch, plane_out) in planes.iter_mut().enumerate() {
                        let plane = f.plane(ch);
                        match f.format {
                            AV_SAMPLE_FMT_S16P => plane_out.extend(
                                plane
                                    .chunks_exact(2)
                                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as i32),
                            ),
                            AV_SAMPLE_FMT_S32P => plane_out.extend(
                                plane
                                    .chunks_exact(4)
                                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                            ),
                            other => panic!("unexpected sample format {other}"),
                        }
                    }
                }
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("decoder error {e}"),
            }
        }
    }
    (fmt, planes)
}

/// Compare planar i32 against interleaved little-endian reference PCM.
fn assert_ref(planes: &[Vec<i32>], ref_bytes: &[u8], bytes_per_sample: usize) {
    let channels = planes.len();
    let n = planes[0].len();
    for p in planes {
        assert_eq!(p.len(), n, "plane length mismatch");
    }
    assert_eq!(
        ref_bytes.len(),
        n * channels * bytes_per_sample,
        "reference length mismatch (n={n} ch={channels})"
    );
    for i in 0..n {
        for ch in 0..channels {
            let o = (i * channels + ch) * bytes_per_sample;
            let want = if bytes_per_sample == 2 {
                i16::from_le_bytes([ref_bytes[o], ref_bytes[o + 1]]) as i32
            } else {
                i32::from_le_bytes([
                    ref_bytes[o],
                    ref_bytes[o + 1],
                    ref_bytes[o + 2],
                    ref_bytes[o + 3],
                ])
            };
            assert_eq!(planes[ch][i], want, "sample {i} channel {ch}");
        }
    }
}

#[test]
fn alac_decode_stereo16_oracle() {
    let extradata = hex_bytes(include_str!("alac_st16_extradata.hex"));
    let pkts = packets(include_str!("alac_st16_pkts.hex"));
    let (fmt, planes) = decode(&extradata, &pkts, 2, 44100);
    assert_eq!(fmt, AV_SAMPLE_FMT_S16P);
    assert_eq!(planes[0].len(), 4410);
    assert_ref(&planes, &hex_bytes(include_str!("alac_st16_ref.hex")), 2);
}

#[test]
fn alac_decode_mono16_oracle() {
    let extradata = hex_bytes(include_str!("alac_mono16_extradata.hex"));
    let pkts = packets(include_str!("alac_mono16_pkts.hex"));
    let (fmt, planes) = decode(&extradata, &pkts, 1, 44100);
    assert_eq!(fmt, AV_SAMPLE_FMT_S16P);
    assert_eq!(planes[0].len(), 3528);
    assert_ref(&planes, &hex_bytes(include_str!("alac_mono16_ref.hex")), 2);
}

#[test]
fn alac_decode_stereo24_oracle() {
    let extradata = hex_bytes(include_str!("alac_st24_extradata.hex"));
    let pkts = packets(include_str!("alac_st24_pkts.hex"));
    let (fmt, planes) = decode(&extradata, &pkts, 2, 48000);
    assert_eq!(fmt, AV_SAMPLE_FMT_S32P);
    assert_eq!(planes[0].len(), 2880);
    assert_ref(&planes, &hex_bytes(include_str!("alac_st24_ref.hex")), 4);
}

#[test]
fn alac_decode_verbatim_oracle() {
    let extradata = hex_bytes(include_str!("alac_verb_extradata.hex"));
    let pkts = packets(include_str!("alac_verb_pkts.hex"));
    let (fmt, planes) = decode(&extradata, &pkts, 2, 44100);
    assert_eq!(fmt, AV_SAMPLE_FMT_S16P);
    assert_eq!(planes[0].len(), 3528);
    assert_ref(&planes, &hex_bytes(include_str!("alac_verb_ref.hex")), 2);
}

#[test]
fn alac_decode_surround51_oracle() {
    let extradata = hex_bytes(include_str!("alac_51_extradata.hex"));
    let pkts = packets(include_str!("alac_51_pkts.hex"));
    let (fmt, planes) = decode(&extradata, &pkts, 6, 44100);
    assert_eq!(fmt, AV_SAMPLE_FMT_S16P);
    assert_eq!(planes[0].len(), 2205);
    assert_ref(&planes, &hex_bytes(include_str!("alac_51_ref.hex")), 2);
}

// ---------------------------------------------------------------------------
// Encoder tests
// ---------------------------------------------------------------------------

fn sine16(n: usize, freq: f64, sample_rate: i32, amp: f64, phase: f64) -> Vec<i16> {
    (0..n)
        .map(|i| {
            let t = (i as f64) * 2.0 * std::f64::consts::PI * freq / sample_rate as f64 + phase;
            (amp * t.sin()).round().clamp(-32768.0, 32767.0) as i16
        })
        .collect()
}

fn frame_from_s16p(planar: &[Vec<i16>], sample_rate: i32) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.format = AV_SAMPLE_FMT_S16P;
    frame.channels = planar.len() as i32;
    frame.sample_rate = sample_rate;
    frame.nb_samples = planar.first().map_or(0, Vec::len) as i32;
    for (ch, p) in planar.iter().enumerate() {
        let bytes: Vec<u8> = p.iter().flat_map(|s| s.to_le_bytes()).collect();
        frame.linesize[ch] = bytes.len() as i32;
        frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
    }
    frame
}

fn frame_from_s32p(planar: &[Vec<i32>], sample_rate: i32) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.format = AV_SAMPLE_FMT_S32P;
    frame.channels = planar.len() as i32;
    frame.sample_rate = sample_rate;
    frame.nb_samples = planar.first().map_or(0, Vec::len) as i32;
    for (ch, p) in planar.iter().enumerate() {
        let bytes: Vec<u8> = p.iter().flat_map(|s| s.to_le_bytes()).collect();
        frame.linesize[ch] = bytes.len() as i32;
        frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
    }
    frame
}

/// Encode a frame with `AlacEncoder` and return (extradata, packets).
fn encode(frame: &AVFrame, channels: usize, sample_rate: i32, level: i32) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ALAC);
    par.format = frame.format;
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout::from_mask(mask_for(channels));
    let mut enc = AlacEncoder::new();
    enc.set_compression_level(level);
    enc.open(&par).expect("open alac encoder");
    enc.send_frame(Some(frame)).expect("send frame");
    enc.send_frame(None).expect("flush");
    let mut out = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.push(p.data().to_vec()),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("encoder error {e}"),
        }
    }
    (enc.extradata().to_vec(), out)
}

/// Encode planar 16-bit input, decode with our decoder, require exactness.
fn roundtrip_s16(planar: &[Vec<i16>], sample_rate: i32, level: i32) {
    let channels = planar.len();
    let n = planar[0].len();
    let frame = frame_from_s16p(planar, sample_rate);
    let (extradata, pkts) = encode(&frame, channels, sample_rate, level);

    let cfg = AlacConfig::parse(&extradata).expect("cookie parses");
    assert_eq!(cfg.frame_length, 4096);
    assert_eq!(cfg.bit_depth, 16);
    assert_eq!(cfg.channels as usize, channels);
    assert_eq!(cfg.sample_rate as i32, sample_rate);
    assert_eq!(pkts.len(), n.div_ceil(4096), "packet per 4096-sample chunk");

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ALAC);
    par.extradata = extradata;
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout::from_mask(mask_for(channels));
    let mut dec = AlacDecoder::new();
    dec.open(&par).expect("open decoder on our cookie");
    let mut got: Vec<Vec<i32>> = vec![Vec::new(); channels];
    for pkt in &pkts {
        dec.send_packet(Some(&AVPacket::new(pkt))).expect("send our packet");
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    assert_eq!(f.format, AV_SAMPLE_FMT_S16P);
                    for (ch, g) in got.iter_mut().enumerate() {
                        g.extend(
                            f.plane(ch)
                                .chunks_exact(2)
                                .map(|c| i16::from_le_bytes([c[0], c[1]]) as i32),
                        );
                    }
                }
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("decode of our stream failed: {e}"),
            }
        }
    }
    for ch in 0..channels {
        assert_eq!(got[ch].len(), n);
        let want: Vec<i32> = planar[ch].iter().map(|&v| v as i32).collect();
        assert_eq!(got[ch], want, "roundtrip mismatch channel {ch} level {level}");
    }
}

#[test]
fn alac_encoder_roundtrip_16bit() {
    let sr = 44100;
    let mono = sine16(9000, 440.0, sr, 12000.0, 0.0);
    let left = sine16(9000, 440.0, sr, 10000.0, 0.0);
    let right = sine16(9000, 659.25, sr, 8000.0, 0.7);
    // A short input also exercises the explicit-frame-size header path.
    let short = sine16(100, 330.0, sr, 5000.0, 0.0);
    for level in [0, 1, 2] {
        roundtrip_s16(&[mono.clone()], sr, level);
        roundtrip_s16(&[left.clone(), right.clone()], sr, level);
        roundtrip_s16(&[short.clone()], sr, level);
    }
    // Repetitive full-range content (rice escape / zero-run paths).
    let mut noise = Vec::new();
    let mut state: u32 = 0x1234_5678;
    for _ in 0..9000 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        noise.push((state >> 16) as u16 as i16);
    }
    roundtrip_s16(&[noise], sr, 2);
}

#[test]
fn alac_encoder_roundtrip_24bit() {
    let sr = 48000;
    let n = 5000;
    let make = |freq: f64, amp: f64, phase: f64| -> Vec<i32> {
        (0..n)
            .map(|i| {
                let t = (i as f64) * 2.0 * std::f64::consts::PI * freq / sr as f64 + phase;
                (((amp * t.sin()) as i32) << 8) & !0xFF
            })
            .collect()
    };
    let planar = [make(440.0, 2_000_000.0, 0.0), make(330.0, 1_500_000.0, 0.5)];
    let frame = frame_from_s32p(&planar, sr);
    let (extradata, pkts) = encode(&frame, 2, sr, 2);
    let cfg = AlacConfig::parse(&extradata).unwrap();
    assert_eq!(cfg.bit_depth, 24);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ALAC);
    par.extradata = extradata;
    par.sample_rate = sr;
    par.ch_layout = ChannelLayout::from_mask(0x3);
    let mut dec = AlacDecoder::new();
    dec.open(&par).unwrap();
    let mut got: Vec<Vec<i32>> = vec![Vec::new(); 2];
    for pkt in &pkts {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    assert_eq!(f.format, AV_SAMPLE_FMT_S32P);
                    for (ch, g) in got.iter_mut().enumerate() {
                        g.extend(
                            f.plane(ch)
                                .chunks_exact(4)
                                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                        );
                    }
                }
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("decode of our 24-bit stream failed: {e}"),
            }
        }
    }
    for ch in 0..2 {
        assert_eq!(got[ch], planar[ch], "24-bit roundtrip mismatch channel {ch}");
    }
}

#[test]
fn alac_encoder_structural_checks() {
    let sr = 44100;
    let signal = sine16(4096, 440.0, sr, 12000.0, 0.0);
    let frame = frame_from_s16p(&[signal.clone()], sr);
    let (extradata, pkts) = encode(&frame, 1, sr, 2);
    assert_eq!(extradata.len(), 36);
    assert_eq!(&extradata[0..4], &36u32.to_be_bytes());
    assert_eq!(&extradata[4..8], b"alac");
    assert_eq!(&extradata[12..16], &4096u32.to_be_bytes());
    assert_eq!(extradata[17], 16);
    assert_eq!(extradata[21], 1);
    // 23 header bits + 16 bits/sample + END for a full frame of mono 16-bit.
    let max_frame = (23 + 16 * 4096 + 3 + 7) / 8;
    assert_eq!(&extradata[24..28], &(max_frame as u32).to_be_bytes());
    assert_eq!(&extradata[32..36], &(sr as u32).to_be_bytes());

    assert_eq!(pkts.len(), 1);
    // first element of a mono stream is SCE (000), then 4-bit instance 0.
    assert_eq!(pkts[0][0] >> 5, 0);
    // A 440 Hz sine must compress below raw PCM.
    assert!(
        pkts[0].len() < 4096 * 2,
        "not compressed: {} bytes",
        pkts[0].len()
    );
}
