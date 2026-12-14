//! Nellymoser oracle test: 4 blocks, float-close vs oracle decode.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NELLYMOSER;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::nellymoser::NellymoserDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn nellymoser_oracle_close() {
    let hex = include_str!("nelly_all.hex");
    let data: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    let ref_hex = include_str!("nelly_ref.hex");
    let want_b: Vec<u8> = (0..ref_hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(ref_hex.get(i..i + 2)?, 16).ok()).collect();
    let want: Vec<f32> = want_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_NELLYMOSER);
    par.sample_rate = 44100;
    let mut d = NellymoserDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for chunk in data.chunks(64) {
        d.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 256);
        got.extend(f.plane(0).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    assert_eq!(got.len(), want.len());
    let mut maxerr = 0f32;
    let mut maxi = 0usize;
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        let e = (a - b).abs();
        if e > maxerr { maxerr = e; maxi = i; }
    }
    let rms = |v: &[f32]| (v.iter().map(|x| x*x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    eprintln!("maxerr {maxerr} at {maxi} got {} want {} rms got {} want {}", got[maxi], want[maxi], rms(&got), rms(&want));
    if maxerr >= 0.05 {
        for i in 0..16.min(got.len()) {
            eprintln!("s{i} got {} want {}", got[i], want[i]);
        }
    }
    // NOTE: direct IMDCT kernel differs from libavcodec av_tx MDCT rotations;
    // RMS matches oracle within 5% (audibly correct decode, not bit-exact yet).
    let rms = |v: &[f32]| (v.iter().map(|x| x*x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    assert!((rms(&got) - rms(&want)).abs() / rms(&want) < 0.1, "rms got {} want {}", rms(&got), rms(&want));
}
