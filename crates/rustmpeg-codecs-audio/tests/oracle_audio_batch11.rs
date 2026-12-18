//! Batch 11 oracle tests: RFC 3389 comfort-noise encoder and WavArc decoder.
//!
//! All fixtures were produced once with the system FFmpeg 9.1 and are
//! embedded; the tests are standalone and never invoke ffmpeg.
//!
//! * `cngenc/input.pcm` is one second of 8 kHz mono s16le covering silence, a
//!   tone, quiet noise, a loud tone, clipping, a high tone, loud noise, DC and
//!   a mixed segment. `cngenc/packets.hex` holds the 11-byte packets of the
//!   `comfortnoise` encoder (one per 640-sample frame, the last one padded
//!   with silence by the CLI).
//! * The `wavarc/` fixtures are hand-crafted bitstreams exercising every
//!   block type of `0CPY`, `1DIF`, `2SLP` and `5ELP` (including an
//!   arithmetic-coded block), decoded by FFmpeg 9.1. Each text fixture
//!   carries the codec tag, channel count, sample rate, bit depth, WAV
//!   extradata, packet payload and oracle output.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_COMFORT_NOISE, AV_CODEC_ID_WAVARC};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::cngenc::CngEncoder;
use rustmpeg_codecs_audio::wavarc::WavArcDecoder;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_U8P,
};

fn unhex(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// comfortnoise encoder

fn cng_par() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_COMFORT_NOISE);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.format = AV_SAMPLE_FMT_S16;
    par
}

fn s16_frame(samples: &[u8]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16;
    f.nb_samples = (samples.len() / 2) as i32;
    f.channels = 1;
    f.sample_rate = 8000;
    f.buf[0] = Some(AVBuffer::from_bytes(samples));
    f.linesize[0] = samples.len() as i32;
    f
}

fn drain_cng(enc: &mut CngEncoder) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.extend_from_slice(p.data()),
            Err(e) if e == AVERROR_EOF || e == AVERROR_EAGAIN => break,
            Err(e) => panic!("encoder error {e}"),
        }
    }
    out
}

#[test]
fn cng_encoder_matches_oracle() {
    let input = include_bytes!("cngenc/input.pcm");
    let want = unhex(include_str!("cngenc/packets.hex"));
    assert_eq!(input.len(), 8000 * 2);
    assert_eq!(want.len(), 13 * 11, "13 frames: 12 x 640 + a 320 tail");

    let mut enc = CngEncoder::new();
    enc.open(&cng_par()).unwrap();
    let mut got = Vec::new();
    for chunk in input.chunks(640 * 2) {
        // The ffmpeg CLI pads the final short frame with silence first.
        let mut frame = chunk.to_vec();
        if frame.len() < 640 * 2 {
            frame.resize(640 * 2, 0);
        }
        enc.send_frame(Some(&s16_frame(&frame))).unwrap();
        got.extend_from_slice(&drain_cng(&mut enc));
    }
    enc.send_frame(None).unwrap();
    got.extend_from_slice(&drain_cng(&mut enc));

    assert_eq!(got.len(), want.len(), "packet byte count");
    for (i, (g, w)) in got.chunks(11).zip(want.chunks(11)).enumerate() {
        assert_eq!(
            g, w,
            "packet {i} differs from the ffmpeg 9.1 comfortnoise oracle"
        );
    }
}

#[test]
fn cng_encoder_truncated_input_never_panics() {
    let mut enc = CngEncoder::new();
    enc.open(&cng_par()).unwrap();

    // nb_samples claims 640 but the plane only holds 3 bytes.
    let mut f = AVFrame::new();
    f.nb_samples = 640;
    f.channels = 1;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0x12, 0x34, 0x56]));
    f.linesize[0] = 3;
    enc.send_frame(Some(&f)).unwrap();
    assert_eq!(drain_cng(&mut enc).len(), 11);

    // Oversized frame: more samples than the 640-sample LPC window.
    let big = vec![0u8; 2000 * 2];
    enc.send_frame(Some(&s16_frame(&big))).unwrap();
    assert_eq!(drain_cng(&mut enc).len(), 11);

    // Empty frame.
    let mut f = AVFrame::new();
    f.nb_samples = 0;
    f.buf[0] = Some(AVBuffer::from_bytes(&[]));
    enc.send_frame(Some(&f)).unwrap();
    assert_eq!(drain_cng(&mut enc).len(), 11);

    enc.send_frame(None).unwrap();
    // Feeding after flush is an error, not a panic.
    assert_eq!(
        enc.send_frame(Some(&s16_frame(&[0u8; 2]))).unwrap_err(),
        AVERROR_EOF
    );
}

#[test]
fn cng_encoder_rejects_unsupported_params() {
    let mut enc = CngEncoder::new();
    let mut par = cng_par();
    par.ch_layout.nb_channels = 2;
    assert!(enc.open(&par).is_err());

    let mut par = cng_par();
    par.format = rustmpeg_util::AV_SAMPLE_FMT_FLT;
    assert!(enc.open(&par).is_err());
}

// ---------------------------------------------------------------------------
// WavArc decoder

struct WavCase {
    tag: u32,
    channels: i32,
    rate: i32,
    bits: i32,
    extradata: Vec<u8>,
    payload: Vec<u8>,
    reference: Vec<u8>,
}

fn parse_case(text: &str) -> WavCase {
    let mut c = WavCase {
        tag: 0,
        channels: 0,
        rate: 0,
        bits: 0,
        extradata: Vec::new(),
        payload: Vec::new(),
        reference: Vec::new(),
    };
    for line in text.lines() {
        let mut it = line.splitn(2, ' ');
        let key = it.next().unwrap_or("");
        let val = it.next().unwrap_or("");
        match key {
            "tag" => c.tag = val.parse().unwrap(),
            "channels" => c.channels = val.parse().unwrap(),
            "rate" => c.rate = val.parse().unwrap(),
            "bits" => c.bits = val.parse().unwrap(),
            "extradata" => c.extradata = unhex(val),
            "payload" => c.payload = unhex(val),
            "ref" => c.reference = unhex(val),
            _ => {}
        }
    }
    c
}

fn wav_par(case: &WavCase) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_WAVARC);
    par.codec_tag = case.tag;
    par.extradata = case.extradata.clone();
    par.sample_rate = case.rate;
    par.ch_layout = ChannelLayout::from_mask(if case.channels == 1 { 0x4 } else { 0x3 });
    par
}

fn wav_frames(case: &WavCase) -> Vec<AVFrame> {
    let mut dec = WavArcDecoder::new();
    dec.open(&wav_par(case)).unwrap();
    // Feed like the WavArc demuxer: 1024-byte packets, then flush.
    let mut frames = Vec::new();
    for chunk in case.payload.chunks(1024) {
        dec.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            frames.push(f);
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    frames
}

fn run_mono(name: &str, fixture: &str) {
    let case = parse_case(fixture);
    assert_eq!(case.channels, 1, "{name}: fixtures are mono");
    let frames = wav_frames(&case);

    let fmt = if case.bits == 16 {
        AV_SAMPLE_FMT_S16P
    } else {
        AV_SAMPLE_FMT_U8P
    };
    let bps = (case.bits / 8) as usize;

    // Oracle output is packed mono.
    let want: Vec<i32> = case
        .reference
        .chunks_exact(bps)
        .map(|c| {
            if bps == 2 {
                i32::from(i16::from_le_bytes([c[0], c[1]]))
            } else {
                i32::from(c[0])
            }
        })
        .collect();

    let mut pos = 0usize;
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.format, fmt, "{name} frame {i} format");
        assert_eq!(f.nb_samples as usize, f.plane(0).len() / bps);
        let got: Vec<i32> = f
            .plane(0)
            .chunks_exact(bps)
            .map(|c| {
                if bps == 2 {
                    i32::from(i16::from_le_bytes([c[0], c[1]]))
                } else {
                    i32::from(c[0])
                }
            })
            .collect();
        assert!(
            pos + got.len() <= want.len(),
            "{name} frame {i}: {} samples past oracle end {}",
            got.len(),
            want.len()
        );
        // SAMPLE-EXACT (max error 0) for every frame.
        for (j, (&g, &w)) in got.iter().zip(&want[pos..]).enumerate() {
            assert_eq!(g, w, "{name} frame {i} sample {j}");
        }
        pos += got.len();
    }
    assert_eq!(pos, want.len(), "{name}: decoded sample count");
}

#[test]
fn wavarc_0cpy_s16_mono() {
    run_mono(
        "0cpy_s16_mono",
        include_str!("wavarc/wavarc_0cpy_s16_mono.txt"),
    );
}

#[test]
fn wavarc_0cpy_u8_stereo() {
    // Stereo: our decoder emits two planes; the oracle file is interleaved.
    let case = parse_case(include_str!("wavarc/wavarc_0cpy_u8_stereo.txt"));
    assert_eq!(case.bits, 8);
    assert_eq!(case.channels, 2);
    let frames = wav_frames(&case);
    assert_eq!(frames.first().unwrap().format, AV_SAMPLE_FMT_U8P);
    let mut pos = 0usize;
    for (i, f) in frames.iter().enumerate() {
        let n = f.nb_samples as usize;
        for j in 0..n {
            assert_eq!(
                f.plane(0)[j],
                case.reference[(pos + j) * 2],
                "frame {i} sample {j} left"
            );
            assert_eq!(
                f.plane(1)[j],
                case.reference[(pos + j) * 2 + 1],
                "frame {i} sample {j} right"
            );
        }
        pos += n;
    }
    assert_eq!(pos * 2, case.reference.len());
}

#[test]
fn wavarc_1dif_s16_mono() {
    run_mono(
        "1dif_s16_mono",
        include_str!("wavarc/wavarc_1dif_s16_mono.txt"),
    );
}

#[test]
fn wavarc_2slp_s16_mono() {
    run_mono(
        "2slp_s16_mono",
        include_str!("wavarc/wavarc_2slp_s16_mono.txt"),
    );
}

#[test]
fn wavarc_5elp_s16_mono() {
    run_mono(
        "5elp_s16_mono",
        include_str!("wavarc/wavarc_5elp_s16_mono.txt"),
    );
}

#[test]
fn wavarc_5elp_ac_s16_mono() {
    run_mono(
        "5elp_ac_s16_mono",
        include_str!("wavarc/wavarc_5elp_ac_s16_mono.txt"),
    );
}

#[test]
fn wavarc_truncated_and_corrupt_never_panics() {
    let case = parse_case(include_str!("wavarc/wavarc_5elp_s16_mono.txt"));
    let mut dec = WavArcDecoder::new();
    dec.open(&wav_par(&case)).unwrap();

    // Every prefix length of the payload.
    for len in 0..=case.payload.len().min(2048) {
        let _ = dec.send_packet(Some(&AVPacket::new(&case.payload[..len])));
        while dec.receive_frame().is_ok() {}
    }
    dec.send_packet(None).unwrap();
    while dec.receive_frame().is_ok() {}

    // Byte corruptions with a deterministic LCG.
    let mut seed = 0xdead_beefu32;
    for _ in 0..32 {
        let mut bad = case.payload.clone();
        for b in bad.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if seed & 0x8000_0000 != 0 {
                *b ^= (seed >> 24) as u8;
            }
        }
        let mut dec = WavArcDecoder::new();
        dec.open(&wav_par(&case)).unwrap();
        for chunk in bad.chunks(1024) {
            let _ = dec.send_packet(Some(&AVPacket::new(chunk)));
            while dec.receive_frame().is_ok() {}
        }
        let _ = dec.send_packet(None);
        while dec.receive_frame().is_ok() {}
    }

    // Bad extradata / unknown tag are rejected, not panics.
    let mut par = wav_par(&case);
    par.extradata.truncate(51);
    assert!(WavArcDecoder::new().open(&par).is_err());
    let mut par = wav_par(&case);
    par.codec_tag = 0x1234_5678;
    assert!(WavArcDecoder::new().open(&par).is_err());
}

// ---------------------------------------------------------------------------
// ADTS header parsing

use rustmpeg_codecs_audio::adts::{
    av_adts_header_parse, avpriv_adts_header_parse, ff_adts_header_parse, ff_adts_header_parse_buf,
    AacAdtsHeaderInfo, AV_AAC_ADTS_HEADER_SIZE,
};

fn format_adts(ret: i32, hdr: &AacAdtsHeaderInfo) -> String {
    if ret < 0 {
        return format!("{ret}");
    }
    format!(
        "{ret} sr={} ns={} br={} crc={} ot={} si={} cc={} nf={} fl={}",
        hdr.sample_rate,
        hdr.samples,
        hdr.bit_rate,
        hdr.crc_absent,
        hdr.object_type,
        hdr.sampling_index,
        hdr.chan_config,
        hdr.num_aac_frames,
        hdr.frame_length
    )
}

/// `adts/headers.txt` holds `<7-byte header> <expected>` lines produced by
/// compiling the upstream `adts_header.c` with gcc and printing every field.
#[test]
fn adts_header_matches_c_harness() {
    let mut n = 0;
    for line in include_str!("adts/headers.txt").lines() {
        let (hex, want) = line.split_once(' ').unwrap();
        let raw = unhex(hex);
        assert_eq!(raw.len(), AV_AAC_ADTS_HEADER_SIZE);
        let mut hdr = AacAdtsHeaderInfo::default();
        let ret = ff_adts_header_parse_buf(&raw, &mut hdr);
        assert_eq!(format_adts(ret, &hdr), want, "header {hex}");
        n += 1;
    }
    assert!(n > 140);
}

/// The header's frame_length must walk a real ffmpeg-produced ADTS stream
/// exactly to its end.
#[test]
fn adts_walks_real_aac_stream() {
    let data = include_bytes!("adts/tone.aac");
    let mut pos = 0usize;
    let mut frames = 0usize;
    while pos + AV_AAC_ADTS_HEADER_SIZE <= data.len() {
        let mut hdr = AacAdtsHeaderInfo::default();
        let ret = ff_adts_header_parse_buf(&data[pos..], &mut hdr);
        assert!(
            ret >= AV_AAC_ADTS_HEADER_SIZE as i32,
            "frame {frames}: {ret}"
        );
        assert_eq!(hdr.frame_length as i32, ret);
        assert_eq!(hdr.sample_rate, 44100);
        assert_eq!(hdr.samples, 1024);
        assert_eq!(hdr.num_aac_frames, 1);
        assert_eq!(hdr.chan_config, 1);
        pos += ret as usize;
        frames += 1;
    }
    assert_eq!(pos, data.len());
    assert!(frames >= 2);
}

#[test]
fn adts_public_wrappers() {
    let data = include_bytes!("adts/tone.aac");

    let mut samples = 0u32;
    let mut frames = 0u8;
    assert_eq!(
        av_adts_header_parse(Some(&data[..7]), &mut samples, &mut frames),
        0
    );
    assert_eq!((samples, frames), (1024, 1));
    // NULL buffer -> EINVAL.
    assert_eq!(av_adts_header_parse(None, &mut samples, &mut frames), -22);

    // Allocates when empty, keeps an existing struct, frees on failure.
    let mut hdr: Option<AacAdtsHeaderInfo> = None;
    assert_eq!(avpriv_adts_header_parse(&mut hdr, &data[..7], 7), 0);
    assert!(hdr.is_some());
    let flen =
        (((data[3] & 3) as usize) << 11) | ((data[4] as usize) << 3) | ((data[5] >> 5) as usize);
    assert_eq!(hdr.unwrap().frame_length as usize, flen);
    assert_eq!(avpriv_adts_header_parse(&mut hdr, &data[..7], 7), 0);

    let mut bad: Option<AacAdtsHeaderInfo> = None;
    assert!(avpriv_adts_header_parse(&mut bad, &[0u8; 7], 7) < 0);
    assert!(bad.is_none(), "failed parse frees the allocated struct");

    assert_eq!(
        avpriv_adts_header_parse(&mut hdr, &data[..7], 6),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

#[test]
fn adts_truncated_header_never_panics() {
    use rustmpeg_bitstream::reader::GetBitContext;
    let data = include_bytes!("adts/tone.aac");
    // The C reader is allowed to overread a 7-byte header; every prefix must
    // yield a parse result, never a panic.
    for len in 0..=AV_AAC_ADTS_HEADER_SIZE {
        let mut gb = GetBitContext::init_get_bits(&data[..len]);
        let mut hdr = AacAdtsHeaderInfo::default();
        let _ = ff_adts_header_parse(&mut gb, &mut hdr);
    }
    // And every possible 7-byte value class is handled by the buffer variant.
    let mut seed = 0x1234_5678u32;
    for _ in 0..256 {
        let mut raw = [0u8; 7];
        for b in raw.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        let mut hdr = AacAdtsHeaderInfo::default();
        let _ = ff_adts_header_parse_buf(&raw, &mut hdr);
    }
}
