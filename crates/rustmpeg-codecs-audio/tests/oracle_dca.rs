//! DTS core oracle tests. Fixtures are generated with the native DCA encoder
//! (`ffmpeg -c:a dca -strict -2`) and decoded by the oracle ffmpeg 9.1 to
//! f32le; the DCA decoder's default output is fltp (confirmed with ffprobe),
//! so the packed reference is just the interleaved planes in WAV channel
//! order. Tolerance covers float QMF/IMDCT rounding (naive f64 IMDCT here
//! vs. FFmpeg's SIMD float FFT).
//!
//! - stereo: 440 Hz sine, 48 kHz, 10 x 512-sample frames
//! - 5.1(side): 440 Hz sine panned to all channels, 48 kHz, 2 frames
//!   (exercises LFE FIR interpolation and the 6-channel layout)

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::dca::DcaDecoder;
use rustmpeg_util::{AVPacket, AV_SAMPLE_FMT_FLTP};

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn run_fixture(pkts_hex: &str, ref_hex: &str, nch: usize, mask: u64) -> f32 {
    let ref_b = hex_bytes(ref_hex.trim());
    let want: Vec<f32> = ref_b
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DTS);
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(mask);

    let mut d = DcaDecoder::new();
    d.open(&par).unwrap();

    let mut got: Vec<Vec<f32>> = vec![Vec::new(); nch];
    for line in pkts_hex.lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 512);
        assert_eq!(f.sample_rate, 48000);
        assert_eq!(f.channels as usize, nch);
        assert_eq!(f.channel_layout, mask);
        assert_eq!(f.format, AV_SAMPLE_FMT_FLTP);
        for ch in 0..nch {
            got[ch].extend(
                f.plane(ch)
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            );
        }
    }

    let n = got[0].len().min(want.len() / nch);
    assert_eq!(n * nch, want.len(), "reference/decoded length mismatch");
    let mut maxerr = 0f32;
    let mut se = 0f64;
    let mut wse = 0f64;
    for i in 0..n {
        for ch in 0..nch {
            let g = got[ch][i];
            let w = want[nch * i + ch];
            let diff = (g - w) as f64;
            maxerr = maxerr.max(diff.abs() as f32);
            se += diff * diff;
            wse += (w as f64) * (w as f64);
        }
    }
    let rel = (se / wse.max(1e-30)).sqrt();
    eprintln!("dca nch={nch} n={n} maxerr={maxerr:e} rel_rms={rel:e}");
    maxerr
}

#[test]
fn dca_oracle_stereo() {
    let maxerr = run_fixture(
        include_str!("dca_pkts.hex"),
        include_str!("dca_ref.hex"),
        2,
        0x3,
    );
    assert!(maxerr <= 1e-5, "stereo maxerr too high: {maxerr:e}");
}

#[test]
fn dca_oracle_51() {
    let maxerr = run_fixture(
        include_str!("dca51_pkts.hex"),
        include_str!("dca51_ref.hex"),
        6,
        0x60F, // 5.1(side)
    );
    assert!(maxerr <= 1e-5, "5.1 maxerr too high: {maxerr:e}");
}
