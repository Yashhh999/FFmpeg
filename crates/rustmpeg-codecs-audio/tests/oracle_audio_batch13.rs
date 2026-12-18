//! Batch 13 oracle tests: Microsoft GSM decoder, CELP math and Kaiser-Bessel
//! windows.
//!
//! All fixtures are embedded; the tests are standalone and never invoke
//! ffmpeg. Provenance is documented per test below.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_GSM_MS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::msgsmdec::MsGsmDecoder;
use rustmpeg_util::AVPacket;

// ---------------------------------------------------------------------------
// Microsoft GSM decoder
// ---------------------------------------------------------------------------

/// The packet stream is the payload of a WAV muxed by the system FFmpeg 9.1
/// `libgsm_ms` encoder (`ffmpeg -f s16le -ar 8000 -ac 1 -i in.pcm -c:a
/// libgsm_ms ms.wav`, then `-map 0:a -c copy -f data`), and `ref.s16` is the
/// system FFmpeg 9.1 decode of that WAV (`ffmpeg -i ms.wav -f s16le`).
/// 25 blocks of 65 bytes decode to 8000 samples. Every sample must match.
#[test]
fn gsm_ms_matches_oracle() {
    let pkts = include_bytes!("msgsm/pkts.bin");
    let want = include_bytes!("msgsm/ref.s16");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_GSM_MS);
    par.sample_rate = 8000;
    par.block_align = 65;
    par.ch_layout.nb_channels = 1;

    let mut d = MsGsmDecoder::new();
    d.open(&par).unwrap();
    assert_eq!(d.mode(), 0);

    let mut got = Vec::new();
    for chunk in pkts.chunks(65) {
        d.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 320);
        got.extend_from_slice(f.plane(0));
    }
    assert_eq!(got.len(), want.len());
    if got != want {
        let g16: Vec<i16> = got
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        let w16: Vec<i16> = want
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        for (i, (g, w)) in g16.iter().zip(w16.iter()).enumerate() {
            assert_eq!(g, w, "sample {i}");
        }
    }
}

/// Non-zero APCM mode: the same packet stream in a WAV whose `nBlockAlign` is
/// patched to 41 (mode 8, `MSN_8200`). The system FFmpeg 9.1 demuxer then hands
/// the decoder 41-byte packets and zero padding, exactly like a real
/// low-bitrate MS-GSM stream. 39 packets decode to 12480 samples.
#[test]
fn gsm_ms_matches_oracle_mode8() {
    let pkts = include_bytes!("msgsm/pkts.bin");
    let want = include_bytes!("msgsm/ref41.s16");

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_GSM_MS);
    par.sample_rate = 8000;
    par.block_align = 41;
    par.ch_layout.nb_channels = 1;

    let mut d = MsGsmDecoder::new();
    d.open(&par).unwrap();
    assert_eq!(d.mode(), 8);

    let mut got = Vec::new();
    for chunk in pkts.chunks(41).take(39) {
        d.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        let f = d.receive_frame().unwrap();
        got.extend_from_slice(f.plane(0));
    }
    assert_eq!(got, want);
}

/// Truncated, garbage and padded packets must never panic; a packet shorter
/// than block_align is rejected like upstream.
#[test]
fn gsm_ms_truncated_input_never_panics() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_GSM_MS);
    par.block_align = 65;
    let mut d = MsGsmDecoder::new();
    d.open(&par).unwrap();

    assert!(d.send_packet(Some(&AVPacket::new(&[0u8; 64]))).is_err());

    for ba in [41usize, 44, 65] {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_GSM_MS);
        par.block_align = ba as i32;
        let mut d = MsGsmDecoder::new();
        d.open(&par).unwrap();
        let mut s = 0x1234_5678u32;
        for len in 0..=70usize {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect();
            if len < ba {
                assert!(
                    d.send_packet(Some(&AVPacket::new(&data))).is_err(),
                    "ba={ba} len={len}"
                );
            } else {
                d.send_packet(Some(&AVPacket::new(&data))).unwrap();
                let f = d.receive_frame().unwrap();
                assert_eq!(f.nb_samples, 320);
            }
        }
    }

    // Invalid block alignment is rejected on open (upstream gsm_init()).
    for ba in [40, 42, 66, 0] {
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_GSM_MS);
        par.block_align = ba;
        let mut d = MsGsmDecoder::new();
        if ba == 0 {
            assert!(d.open(&par).is_ok(), "0 means the default 65");
        } else {
            assert!(d.open(&par).is_err(), "block_align {ba} must be rejected");
        }
    }

    d.send_packet(None).unwrap();
    assert!(d.receive_frame().is_err());
}

// ---------------------------------------------------------------------------
// CELP math (libavcodec/celp_math.c)
// ---------------------------------------------------------------------------

/// Reproduces `tests/celp_math/harness.c` (which compiles the upstream
/// `celp_math.c` from `.tools/upstream/w50/` with gcc, twice: with and without
/// `-DG729_BITEXACT`). The expected files are that harness's stdout.
fn celp_probe_lines(bitexact: bool) -> Vec<String> {
    use rustmpeg_codecs_audio::celp_math::{
        ff_dot_product, ff_exp2, ff_log2_q15, ff_log2_q15_default,
    };

    let mut lines = Vec::new();
    let log = |v: u32| {
        if bitexact {
            ff_log2_q15(v)
        } else {
            ff_log2_q15_default(v)
        }
    };
    const LOG_VALS: [u32; 21] = [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        15,
        16,
        31,
        32,
        33,
        255,
        256,
        257,
        1000,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        123456789,
    ];
    let mut s = 0x1234_5678u32;
    let mut xs = |s: &mut u32| {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    };
    for v in LOG_VALS {
        lines.push(format!("LOG2 {v} {}", log(v)));
    }
    for _ in 0..200 {
        let v = xs(&mut s);
        lines.push(format!("LOG2 {v} {}", log(v)));
    }

    if bitexact {
        for p in (0..=0x7fffu32).step_by(257) {
            lines.push(format!("EXP2 {p} {}", ff_exp2(p as u16)));
        }
        lines.push(format!("EXP2 {} {}", 0x7fff, ff_exp2(0x7fff)));
        s = 0x9e37_79b9;
        for _ in 0..100 {
            let p = (xs(&mut s) & 0x7fff) as u16;
            lines.push(format!("EXP2 {p} {}", ff_exp2(p)));
        }
    }

    s = 0xcafe_babe;
    for t in 0..40 {
        let len = t % 65;
        let mut a = [0i16; 64];
        let mut b = [0i16; 64];
        for i in 0..len {
            a[i] = xs(&mut s) as i16;
            b[i] = xs(&mut s) as i16;
        }
        lines.push(format!(
            "DOT {len} {}",
            ff_dot_product(&a[..len], &b[..len])
        ));
    }
    lines
}

#[test]
fn celp_math_matches_upstream_c() {
    for (bitexact, want) in [
        (false, include_str!("celp_math/expected_default.txt")),
        (true, include_str!("celp_math/expected_bitexact.txt")),
    ] {
        let want: Vec<&str> = want.lines().collect();
        let got = celp_probe_lines(bitexact);
        assert_eq!(got.len(), want.len(), "bitexact={bitexact}: line count");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g, w, "bitexact={bitexact} line {i}");
        }
    }
}

// ---------------------------------------------------------------------------
// Kaiser-Bessel window (libavcodec/kbdwin.c)
// ---------------------------------------------------------------------------

/// Reproduces `tests/kbdwin/harness.c`, which compiles the upstream
/// `kbdwin.c` with gcc together with the verbatim `av_bessel_i0()` from
/// `libavutil/mathematics.c`. Floats are compared as raw bit patterns and the
/// fixed-point window as integers.
fn kbd_probe_lines() -> Vec<String> {
    use rustmpeg_codecs_audio::kbdwin::{ff_kbd_window_init, ff_kbd_window_init_fixed};

    const CASES: [(usize, f32); 8] = [
        (16, 2.0),
        (64, 3.0),
        (128, 3.5),
        (256, 4.0),
        (640, 5.0),
        (1024, 5.5),
        (1024, 2.0),
        (512, 1.0),
    ];
    let mut lines = Vec::new();
    for (n, alpha) in CASES {
        let mut w = vec![0f32; n];
        let mut wi = vec![0i32; n];
        ff_kbd_window_init(&mut w, alpha, n);
        ff_kbd_window_init_fixed(&mut wi, alpha, n);
        lines.push(format!("CASE {n} {:08x}", alpha.to_bits()));
        for i in 0..n {
            lines.push(format!("K {i} {:08x} {}", w[i].to_bits(), wi[i]));
        }
    }
    lines
}

#[test]
fn kbdwin_matches_upstream_c() {
    let want: Vec<&str> = include_str!("kbdwin/expected_c_harness.txt")
        .lines()
        .collect();
    let got = kbd_probe_lines();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "line {i}");
    }
}
