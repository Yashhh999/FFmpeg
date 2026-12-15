//! Vorbis oracle test: Ogg/Vorbis packets from the system FFmpeg 9.1
//! (libvorbis encoder) decoded by our decoder vs the oracle's native
//! f32le decode.
//!
//! Fixtures (binary, generated once, no ffmpeg needed at test time):
//! - `vorbis_{mono,stereo}_extradata.bin`: the 3 Xiph-laced header packets;
//! - `vorbis_{mono,stereo}_packets.bin`: u32le count, then u32le length +
//!   audio packet bytes;
//! - `vorbis_{mono,stereo}_ref.f32`: oracle decode, interleaved f32le.
//!
//! The oracle CLI drops the first frame's `skip_samples` (Vorbis priming),
//! so the first decoded frame is skipped before comparison, mirroring
//! `avctx->internal->skip_samples`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VORBIS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::vorbis::VorbisDecoder;
use rustmpeg_util::AVPacket;

fn read_packets(data: &[u8]) -> Vec<Vec<u8>> {
    let u32at =
        |p: usize| u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as usize;
    let count = u32at(0);
    let mut pos = 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = u32at(pos);
        pos += 4;
        out.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    assert_eq!(pos, data.len());
    out
}

fn read_ref(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_case(
    extradata: &[u8],
    packets_data: &[u8],
    ref_data: &[u8],
    channels: usize,
) -> (f32, f32) {
    let packets = read_packets(packets_data);
    let want = read_ref(ref_data);
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_VORBIS);
    par.extradata = extradata.to_vec();
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = channels as i32;
    let mut dec = VorbisDecoder::new();
    dec.open(&par).unwrap();

    let mut got: Vec<Vec<f32>> = vec![Vec::new(); channels];
    let mut first_len = 0usize;
    let mut frames = 0usize;
    for p in &packets {
        dec.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples as usize, f.plane(0).len() / 4);
        if frames == 0 {
            first_len = f.nb_samples as usize;
        }
        frames += 1;
        for c in 0..channels {
            let plane = f.plane(c);
            got[c].extend(
                plane
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            );
        }
    }
    // Mirror the CLI's skip of the priming samples from the first frame.
    for g in got.iter_mut() {
        g.drain(0..first_len);
    }
    let got_len = got[0].len();
    let want_len = want.len() / channels;
    eprintln!("vorbis oracle: frames={frames} first_len={first_len} got={got_len} want={want_len}");
    // The CLI also trims the last packet to the Ogg granule duration
    // (discard padding); libavcodec itself returns the full frame, so our
    // output is allowed to be longer - compare the common prefix.
    assert!(got_len >= want_len, "got {got_len} < want {want_len}");

    let mut maxerr = 0f32;
    let mut se = 0f64;
    let mut wse = 0f64;
    for i in 0..want_len {
        for c in 0..channels {
            let g = got[c][i];
            let w = want[i * channels + c];
            let d = (g - w) as f64;
            se += d * d;
            wse += (w as f64) * (w as f64);
            maxerr = maxerr.max(d.abs() as f32);
        }
    }
    let rel = (se / wse.max(1e-30)).sqrt();
    eprintln!("vorbis oracle: maxerr={maxerr:.3e} rel_rms={rel:.3e}");
    (maxerr, rel as f32)
}

#[test]
fn vorbis_oracle_mono() {
    let (maxerr, rel) = decode_case(
        include_bytes!("vorbis_mono_extradata.bin"),
        include_bytes!("vorbis_mono_packets.bin"),
        include_bytes!("vorbis_mono_ref.f32"),
        1,
    );
    assert!(rel < 1e-5, "rel rms too high: {rel}");
    assert!(maxerr < 1e-5, "maxerr too high: {maxerr}");
}

#[test]
fn vorbis_oracle_stereo() {
    let (maxerr, rel) = decode_case(
        include_bytes!("vorbis_stereo_extradata.bin"),
        include_bytes!("vorbis_stereo_packets.bin"),
        include_bytes!("vorbis_stereo_ref.f32"),
        2,
    );
    assert!(rel < 1e-5, "rel rms too high: {rel}");
    assert!(maxerr < 1e-5, "maxerr too high: {maxerr}");
}

/// 22050 Hz mono, gated tone + click: exercises short/long block transitions
/// (both directions), a different blocksize pair and a different codebook set.
#[test]
fn vorbis_oracle_block_switching() {
    let (maxerr, rel) = decode_case(
        include_bytes!("vorbis_click_extradata.bin"),
        include_bytes!("vorbis_click_packets.bin"),
        include_bytes!("vorbis_click_ref.f32"),
        1,
    );
    assert!(rel < 1e-5, "rel rms too high: {rel}");
    assert!(maxerr < 1e-5, "maxerr too high: {maxerr}");
}

/// Malformed / truncated / random packets must never panic (errors are fine).
#[test]
fn vorbis_malformed_packets_do_not_panic() {
    let extradata = include_bytes!("vorbis_mono_extradata.bin");
    let packets = read_packets(include_bytes!("vorbis_mono_packets.bin"));
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_VORBIS);
    par.extradata = extradata.to_vec();
    let mut dec = VorbisDecoder::new();
    dec.open(&par).unwrap();

    // Every truncation of a real audio packet.
    for p in &packets[..2] {
        for cut in 0..p.len() {
            let _ = dec.send_packet(Some(&AVPacket::new(&p[..cut])));
            let _ = dec.receive_frame();
        }
    }
    // Deterministic pseudo-random payloads starting as audio packets.
    let mut seed = 0x1234_5678u32;
    for _ in 0..100 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let len = (seed as usize % 96) + 1;
        let mut p = vec![0u8; len];
        for b in p.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (seed >> 16) as u8;
        }
        p[0] &= 0xfe; // first bit 0: pretend audio packet
        let _ = dec.send_packet(Some(&AVPacket::new(&p)));
        let _ = dec.receive_frame();
    }
    // Empty packet is rejected, not a panic.
    assert!(dec.send_packet(Some(&AVPacket::new(&[]))).is_err());
}
