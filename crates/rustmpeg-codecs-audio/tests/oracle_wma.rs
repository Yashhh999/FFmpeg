//! WMA v2 oracle test: fixtures generated with the system FFmpeg 9.1
//! (`wmav2` encoder) - extradata + one block_align packet per line and the
//! oracle's own f32le decode. The decoder emits the untrimmed stream; the
//! oracle output has the decoder priming (2 * frame_len samples) removed,
//! so that prefix is dropped before comparing.
//!
//! WMA is a float codec (FLTP): our IMDCT is an independent (exact-math)
//! implementation, so samples are compared with a tight absolute
//! tolerance instead of bit-exactness.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_WMAV1, AV_CODEC_ID_WMAV2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::wma::WmaDecoder;
use rustmpeg_util::{AVERROR_EOF, AVPacket};

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn decode_ours(
    codec_id: i32,
    extradata: &[u8],
    sample_rate: i32,
    channels: i32,
    bit_rate: i64,
    block_align: i32,
    packets: &[Vec<u8>],
) -> Vec<Vec<f32>> {
    let mut par = AVCodecParameters::new(1, codec_id);
    par.extradata = extradata.to_vec();
    par.sample_rate = sample_rate;
    par.ch_layout.nb_channels = channels;
    par.ch_layout.mask = match channels {
        1 => 0x4,
        _ => 0x3,
    };
    par.bit_rate = bit_rate;
    par.block_align = block_align;
    let mut d = WmaDecoder::new();
    d.open(&par).unwrap();
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); channels as usize];
    let drain = |d: &mut WmaDecoder, out: &mut Vec<Vec<f32>>| loop {
        match d.receive_frame() {
            Ok(f) => {
                assert_eq!(f.format, rustmpeg_util::AV_SAMPLE_FMT_FLTP);
                assert_eq!(f.channels, channels);
                assert_eq!(f.sample_rate, sample_rate);
                assert_eq!(f.channel_layout, if channels == 1 { 0x4 } else { 0x3 });
                for c in 0..channels as usize {
                    let plane = f.plane(c);
                    for s in plane.chunks_exact(4) {
                        out[c].push(f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
                    }
                }
            }
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => break,
            Err(e) => panic!("decode error {e}"),
        }
    };
    for p in packets {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        drain(&mut d, &mut out);
    }
    d.send_packet(None).unwrap();
    drain(&mut d, &mut out);
    out
}

struct Fixture {
    name: &'static str,
    codec_id: i32,
    extradata: &'static str,
    pkts: &'static str,
    reference: &'static str,
    sample_rate: i32,
    channels: i32,
    bit_rate: i64,
    block_align: i32,
}

fn check(f: &Fixture) {
    let extradata = hex_bytes(f.extradata);
    let packets: Vec<Vec<u8>> = f
        .pkts
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(hex_bytes)
        .collect();
    let ours = decode_ours(
        f.codec_id,
        &extradata,
        f.sample_rate,
        f.channels,
        f.bit_rate,
        f.block_align,
        &packets,
    );
    let ref_interleaved: Vec<f32> = hex_bytes(f.reference)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let frame_len = 1usize
        << (if f.sample_rate > 32000 {
            11
        } else if f.sample_rate <= 16000 {
            9
        } else {
            10
        });
    let skip = 2 * frame_len;
    let nch = f.channels as usize;
    let mut max_err = 0f32;
    let mut sum_sq = 0f64;
    let mut sum_ref = 0f64;
    let mut count = 0usize;
    for ch in 0..nch {
        let oracle: Vec<f32> = ref_interleaved
            .iter()
            .skip(ch)
            .step_by(nch)
            .copied()
            .collect();
        assert_eq!(
            ours[ch].len(),
            skip + oracle.len(),
            "{} ch{ch}: sample count ours={} oracle={} skip={}",
            f.name,
            ours[ch].len(),
            oracle.len(),
            skip
        );
        for (i, &want) in oracle.iter().enumerate() {
            let got = ours[ch][skip + i];
            let err = (got - want).abs();
            max_err = max_err.max(err);
            sum_sq += (err as f64) * (err as f64);
            sum_ref += (want as f64) * (want as f64);
            count += 1;
        }
    }
    let rms = (sum_sq / count as f64).sqrt();
    let rel = (sum_sq / sum_ref.max(1e-30)).sqrt();
    eprintln!(
        "{}: n={count} maxerr={max_err:.3e} rms={rms:.3e} rel={rel:.3e}",
        f.name
    );
    // Float IMDCT rounding only: our independent exact-math transform vs
    // the oracle's FFT codelet differs by ~1 ulp of the output scale.
    assert!(max_err < 1e-6, "{}: maxerr {max_err} too high", f.name);
    assert!(rel < 1e-5, "{}: relative RMS {rel} too high", f.name);
}

#[test]
fn wma2_mono_44100() {
    check(&Fixture {
        name: "mono44100",
        codec_id: AV_CODEC_ID_WMAV2,
        extradata: "00000000010000000000",
        pkts: include_str!("wma_mono_pkts.hex"),
        reference: include_str!("wma_mono_ref.hex"),
        sample_rate: 44100,
        channels: 1,
        bit_rate: 128000,
        block_align: 743,
    });
}

#[test]
fn wma2_stereo_16000() {
    check(&Fixture {
        name: "stereo16000",
        codec_id: AV_CODEC_ID_WMAV2,
        extradata: "00000000010000000000",
        pkts: include_str!("wma_st_pkts.hex"),
        reference: include_str!("wma_st_ref.hex"),
        sample_rate: 16000,
        channels: 2,
        bit_rate: 24000,
        block_align: 96,
    });
}

#[test]
fn wma1_mono_44100() {
    check(&Fixture {
        name: "v1mono44100",
        codec_id: AV_CODEC_ID_WMAV1,
        extradata: "00000100",
        pkts: include_str!("wma_v1_pkts.hex"),
        reference: include_str!("wma_v1_ref.hex"),
        sample_rate: 44100,
        channels: 1,
        bit_rate: 64000,
        block_align: 371,
    });
}
