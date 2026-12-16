//! WMA Pro oracle test.
//!
//! Fixtures are cut from the FFmpeg FATE samples
//! (`wmapro/Beethovens_9th-1_small.wma` = 2ch, `wmapro/latin_192_mulitchannel_cut.wma`
//! = 5.1) and the system FFmpeg 9.1 is the oracle:
//! - `*_pkts.bin`: the first full demuxer packets, raw (`block_align` bytes each),
//!   exactly what `avcodec_send_packet` receives.
//! - `*_ref.f32`: the first frames of the CLI decode (`-f f32le`, interleaved,
//!   native channel order).
//!
//! Extradata is the 18-byte WMA Pro extra data ffprobe reports for each file.
//! WMA Pro is a float codec: our IMDCT is an independent exact-math
//! implementation, so samples are compared with a tight absolute tolerance
//! instead of bit-exactness.
//!
//! Regenerating (needs the FATE samples + system ffmpeg/ffprobe 9.1):
//! 1. packets = `ffprobe -show_packets -show_data` payloads of the first K full
//!    packets (`block_align` = ASF packet size: 16384 / 8192 here);
//! 2. reference = first X interleaved samples of
//!    `ffmpeg -i <file> -f f32le -acodec pcm_f32le -`.
//! The embedded prefix was cross-checked against the complete samples during
//! development (all frames of both files, maxerr < 6e-8).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMAPRO;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::wmapro::WmaProDecoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

const PKTS_2CH: &[u8] = include_bytes!("wmapro_2ch_pkts.bin");
const REF_2CH: &[u8] = include_bytes!("wmapro_2ch_ref.f32");
const PKTS_51: &[u8] = include_bytes!("wmapro_51_pkts.bin");
const REF_51: &[u8] = include_bytes!("wmapro_51_ref.f32");

fn decode_ours(
    extradata: &[u8],
    sample_rate: i32,
    channels: i32,
    channel_mask: u32,
    bit_rate: i64,
    block_align: i32,
    packets: &[u8],
) -> Vec<Vec<f32>> {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_WMAPRO);
    par.extradata = extradata.to_vec();
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout::from_mask(channel_mask as u64);
    par.bit_rate = bit_rate;
    par.block_align = block_align;

    let mut d = WmaProDecoder::new();
    d.open(&par).unwrap();
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); channels as usize];
    let drain = |d: &mut WmaProDecoder, out: &mut Vec<Vec<f32>>| loop {
        match d.receive_frame() {
            Ok(f) => {
                assert_eq!(f.format, rustmpeg_util::AV_SAMPLE_FMT_FLTP);
                assert_eq!(f.channels, channels);
                assert_eq!(f.sample_rate, sample_rate);
                assert_eq!(f.channel_layout, channel_mask as u64);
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

    for chunk in packets.chunks_exact(block_align as usize) {
        d.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        drain(&mut d, &mut out);
    }
    d.send_packet(None).unwrap();
    drain(&mut d, &mut out);
    out
}

fn check(
    name: &str,
    extradata: &[u8],
    sample_rate: i32,
    channels: i32,
    channel_mask: u32,
    bit_rate: i64,
    block_align: i32,
    packets: &[u8],
    reference: &[u8],
) {
    let ours = decode_ours(
        extradata,
        sample_rate,
        channels,
        channel_mask,
        bit_rate,
        block_align,
        packets,
    );
    let reference: Vec<f32> = reference
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let nch = channels as usize;
    assert_eq!(reference.len() % nch, 0);

    let mut max_err = 0f32;
    let mut sum_sq = 0f64;
    let mut sum_ref = 0f64;
    let mut count = 0usize;
    for ch in 0..nch {
        let oracle: Vec<f32> = reference.iter().skip(ch).step_by(nch).copied().collect();
        assert!(
            ours[ch].len() >= oracle.len(),
            "{name} ch{ch}: only {} decoded samples, oracle has {}",
            ours[ch].len(),
            oracle.len()
        );
        for (i, &want) in oracle.iter().enumerate() {
            let got = ours[ch][i];
            let err = (got - want).abs();
            max_err = max_err.max(err);
            sum_sq += (err as f64) * (err as f64);
            sum_ref += (want as f64) * (want as f64);
            count += 1;
        }
    }
    let rms = (sum_sq / count as f64).sqrt();
    let rel = (sum_sq / sum_ref.max(1e-30)).sqrt();
    eprintln!("{name}: n={count} maxerr={max_err:.3e} rms={rms:.3e} rel={rel:.3e}");
    assert!(max_err < 1e-5, "{name}: maxerr {max_err} too high");
    assert!(rel < 1e-4, "{name}: relative RMS {rel} too high");
}

#[test]
fn wmapro_2ch() {
    check(
        "2ch",
        &[
            0x18, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0xe0, 0x00, 0x00, 0x00,
        ],
        48000,
        2,
        0x3,
        287456,
        16384,
        PKTS_2CH,
        REF_2CH,
    );
}

#[test]
fn wmapro_51() {
    check(
        "5.1",
        &[
            0x18, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0xe0, 0x00, 0x00, 0x00,
        ],
        48000,
        6,
        0x3f,
        196272,
        8192,
        PKTS_51,
        REF_51,
    );
}
