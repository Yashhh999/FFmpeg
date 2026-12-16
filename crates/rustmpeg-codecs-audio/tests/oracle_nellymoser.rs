//! Nellymoser oracle test.
//!
//! Fixture provenance: the system ffmpeg 9.1 build has no nellymoser encoder,
//! so `nelly_all.hex` holds four raw 64-byte Nellymoser blocks (every block is
//! self-contained; the container only delimits packets). They were muxed as
//! FLV audio tags (sound format 6, mono) and decoded with the system ffmpeg:
//!
//!   ffmpeg -i nelly.flv -f f32le nelly.f32
//!
//! `nelly_ref.hex` is that f32le output, hex-encoded. Upstream sets
//! `avctx->sample_fmt = AV_SAMPLE_FMT_FLT`, so the reference is compared as f32.
//!
//! The system ffmpeg picks the AVX2 av_tx codelets (`mdct_inv_float_avx2` +
//! `fft_sr_asm_float_avx2`, printed by `-loglevel trace`), which use FMA and a
//! different summation order than the C path. This crate ports the exact C
//! av_tx MDCT (`mdct_inv_float_c` + `fft64_ns_float_c`) bit-exactly, so the
//! residual difference against the AVX2 oracle is the oracle's own f32
//! rounding. Exact equality would require porting the AVX2 assembly itself.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NELLYMOSER;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::nellymoser::NellymoserDecoder;
use rustmpeg_util::AVPacket;

fn unhex(hex: &str) -> Vec<u8> {
    hex.trim()
        .as_bytes()
        .chunks_exact(2)
        .map(|p| {
            let s = std::str::from_utf8(p).unwrap();
            u8::from_str_radix(s, 16).unwrap()
        })
        .collect()
}

fn reference() -> Vec<f32> {
    unhex(include_str!("nelly_ref.hex"))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn open_decoder() -> NellymoserDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_NELLYMOSER);
    par.sample_rate = 44100;
    let mut d = NellymoserDecoder::new();
    d.open(&par).unwrap();
    d
}

fn decode(packets: &[&[u8]]) -> Vec<f32> {
    let mut d = open_decoder();
    let mut got = Vec::new();
    for p in packets {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 256 * (p.len() / 64) as i32);
        got.extend(
            f.plane(0)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
    }
    got
}

fn max_error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
}

#[test]
fn nellymoser_matches_oracle() {
    let data = unhex(include_str!("nelly_all.hex"));
    let want = reference();

    // One packet per 64-byte block.
    let blocks: Vec<&[u8]> = data.chunks(64).collect();
    let got = decode(&blocks);
    let maxerr = max_error(&got, &want);
    assert!(
        maxerr < 1e-6,
        "block packets: maxerr {maxerr} (oracle AVX2 rounding is ~2e-8)"
    );

    // Two blocks per packet must produce the same samples (state carries over
    // blocks exactly as upstream).
    let pairs: Vec<&[u8]> = data.chunks(128).collect();
    let got = decode(&pairs);
    let maxerr = max_error(&got, &want);
    assert!(
        maxerr < 1e-6,
        "multi-block packets: maxerr {maxerr} (oracle AVX2 rounding is ~2e-8)"
    );
}
