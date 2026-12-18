//! Batch 10 oracle tests: RA-144 encoder and LPC utility code.
//!
//! * `ra144_encoder_matches_oracle` feeds the embedded PCM through
//!   [`Ra144Encoder`] and requires every 20-byte packet to be byte-identical
//!   to the packets produced by the system FFmpeg 9.1 `real_144` encoder
//!   (`ffmpeg -cpuflags 0 ... -c:a real_144 -f rm`). The fixtures were
//!   produced once from the oracle and are embedded under `tests/ra144enc/`.
//! * `lpc_matches_upstream_c` re-runs the vectors printed by a harness that
//!   compiles the upstream `libavcodec/lpc.c` (plus `libavutil/lls.c`) with
//!   gcc and compares every output line bit-exactly (doubles as hex bit
//!   patterns). The expected lines are embedded under `tests/lpc/`.
//!
//! Both tests are standalone and never invoke ffmpeg.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RA_144;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder as _};
use rustmpeg_codecs_audio::lpc::{
    FfLpcType, LpcContext, ORDER_METHOD_EST, ff_lpc_calc_coefs, ff_lpc_calc_ref_coefs,
    ff_lpc_calc_ref_coefs_f, ff_lpc_end, ff_lpc_init,
};
use rustmpeg_codecs_audio::ra144enc::Ra144Encoder;
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AVBuffer, AVERROR_EOF, AVFrame};

fn unhex(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn enc_par() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RA_144);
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

fn drain(enc: &mut Ra144Encoder) -> Vec<u8> {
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

fn encode_all(input: &[u8]) -> Vec<u8> {
    let mut enc = Ra144Encoder::new();
    enc.open(&enc_par()).unwrap();
    let mut got = Vec::new();
    for chunk in input.chunks(320) {
        enc.send_frame(Some(&s16_frame(chunk))).unwrap();
        got.extend_from_slice(&drain(&mut enc));
    }
    enc.send_frame(None).unwrap();
    got.extend_from_slice(&drain(&mut enc));
    got
}

#[test]
fn ra144_encoder_matches_oracle() {
    let input = unhex(include_str!("ra144enc/input.hex"));
    let want = unhex(include_str!("ra144enc/packets.hex"));
    assert_eq!(input.len(), 8000);
    assert_eq!(want.len(), 26 * 20);

    let got = encode_all(&input);

    assert_eq!(got.len(), want.len(), "packet byte count");
    for (i, (g, w)) in got.chunks(20).zip(want.chunks(20)).enumerate() {
        assert_eq!(
            g, w,
            "packet {i} differs from the ffmpeg 9.1 real_144 oracle"
        );
    }
}

#[test]
fn ra144_encoder_matches_oracle_noise() {
    let input = unhex(include_str!("ra144enc/input2.hex"));
    let want = unhex(include_str!("ra144enc/packets2.hex"));
    assert_eq!(input.len(), 8000);
    assert_eq!(want.len(), 26 * 20);

    let got = encode_all(&input);

    assert_eq!(got.len(), want.len(), "packet byte count");
    for (i, (g, w)) in got.chunks(20).zip(want.chunks(20)).enumerate() {
        assert_eq!(
            g, w,
            "noise packet {i} differs from the ffmpeg 9.1 real_144 oracle"
        );
    }
}

#[test]
fn ra144_encoder_roundtrips_through_our_decoder() {
    use rustmpeg_codec_core::traits::Decoder as _;
    use rustmpeg_codecs_audio::ra144::Ra144Decoder;
    use rustmpeg_util::AVPacket;

    let input = unhex(include_str!("ra144enc/input.hex"));
    let mut enc = Ra144Encoder::new();
    enc.open(&enc_par()).unwrap();
    let mut pkts = Vec::new();
    for chunk in input.chunks(320) {
        enc.send_frame(Some(&s16_frame(chunk))).unwrap();
        pkts.extend(drain(&mut enc).chunks(20).map(<[u8]>::to_vec));
    }
    enc.send_frame(None).unwrap();
    pkts.extend(drain(&mut enc).chunks(20).map(<[u8]>::to_vec));

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RA_144);
    par.sample_rate = 8000;
    let mut dec = Ra144Decoder::new();
    dec.open(&par).unwrap();
    let mut samples = 0usize;
    for p in &pkts {
        dec.send_packet(Some(&AVPacket::new(p))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            samples += f.nb_samples as usize;
        }
    }
    dec.send_packet(None).unwrap();
    while let Ok(f) = dec.receive_frame() {
        samples += f.nb_samples as usize;
    }
    assert_eq!(
        samples, 4160,
        "26 packets x 160 samples (the first frame is priming)"
    );
}

#[test]
fn ra144_encoder_truncated_input_never_panics() {
    let mut enc = Ra144Encoder::new();
    enc.open(&enc_par()).unwrap();

    // nb_samples claims 160 but the plane only holds 3 bytes.
    let mut f = AVFrame::new();
    f.nb_samples = 160;
    f.channels = 1;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0x12, 0x34, 0x56]));
    f.linesize[0] = 3;
    enc.send_frame(Some(&f)).unwrap();

    // Empty frame.
    let mut f = AVFrame::new();
    f.nb_samples = 0;
    f.buf[0] = Some(AVBuffer::from_bytes(&[]));
    enc.send_frame(Some(&f)).unwrap();

    // A normal frame still works and flush produces packets.
    enc.send_frame(Some(&s16_frame(&vec![0u8; 320]))).unwrap();
    enc.send_frame(None).unwrap();
    let out = drain(&mut enc);
    assert!(!out.is_empty());
    assert_eq!(out.len() % 20, 0);

    // Feeding after flush is an error, not a panic.
    assert_eq!(
        enc.send_frame(Some(&s16_frame(&[0u8; 2]))).unwrap_err(),
        AVERROR_EOF
    );
}

#[test]
fn ra144_encoder_rejects_unsupported_params() {
    let mut enc = Ra144Encoder::new();
    let mut par = enc_par();
    par.sample_rate = 16000;
    assert!(enc.open(&par).is_err());

    let mut par = enc_par();
    par.ch_layout.nb_channels = 2;
    assert!(enc.open(&par).is_err());

    let mut par = enc_par();
    par.format = rustmpeg_util::AV_SAMPLE_FMT_FLT;
    assert!(enc.open(&par).is_err());
}

// ---------------------------------------------------------------------------
// LPC utility code

fn lpc_probe_lines() -> Vec<String> {
    let mut lines = Vec::new();
    let mut seed = 12345u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut ctx = LpcContext::new();
    for t in 0..4 {
        let mut samples = [0i32; 160];
        for (i, s) in samples.iter_mut().enumerate() {
            let mut v = (rnd() >> 16) as i32 - 32768;
            if t == 1 {
                v = ((i * 977) % 20000) as i32 - 10000;
            }
            if t == 2 {
                v = if i & 1 != 0 { 7000 } else { -7000 };
            }
            if t == 3 {
                v = 0;
            }
            *s = v;
        }
        ff_lpc_init(&mut ctx, 160, 10, FfLpcType::Levinson);
        let mut coefs = [[0i32; 32]; 10];
        let mut shift = [0i32; 10];
        let opt = ff_lpc_calc_coefs(
            &mut ctx,
            &samples,
            160,
            10,
            10,
            16,
            &mut coefs,
            &mut shift,
            FfLpcType::Levinson,
            0,
            ORDER_METHOD_EST,
            0,
            12,
            0,
        );
        lines.push(format!("T{t} opt={opt} shift9={}", shift[9]));
        for i in 0..10 {
            lines.push(format!("T{t} c[{i}]={}", coefs[9][i]));
        }

        let mut refc = [0.0f64; 10];
        ff_lpc_calc_ref_coefs(&mut ctx, &samples, 10, &mut refc);
        for i in 0..10 {
            lines.push(format!("T{t} ref[{i}]={:016x}", refc[i].to_bits()));
        }

        let mut fs = [0f32; 160];
        for i in 0..160 {
            fs[i] = samples[i] as f32 * (1.0 / 4096.0);
        }
        let mut ref2 = [0.0f64; 10];
        let r = ff_lpc_calc_ref_coefs_f(&mut ctx, &fs, 160, 10, &mut ref2, true);
        lines.push(format!("T{t} reff={:016x}", r.to_bits()));
        for i in 0..10 {
            lines.push(format!("T{t} ref2[{i}]={:016x}", ref2[i].to_bits()));
        }

        let mut coefs = [[0i32; 32]; 10];
        let mut shift = [0i32; 10];
        let opt = ff_lpc_calc_coefs(
            &mut ctx,
            &samples,
            160,
            10,
            10,
            16,
            &mut coefs,
            &mut shift,
            FfLpcType::Cholesky,
            2,
            ORDER_METHOD_EST,
            0,
            12,
            0,
        );
        lines.push(format!("T{t} ch_opt={opt} shift9={}", shift[9]));
        for i in 0..10 {
            lines.push(format!("T{t} ch_c[{i}]={}", coefs[9][i]));
        }
        ff_lpc_end(&mut ctx);
    }
    lines
}

#[test]
fn lpc_matches_upstream_c() {
    let want: Vec<String> = include_str!("lpc/expected_c_harness.txt")
        .lines()
        .map(str::to_string)
        .collect();
    let got = lpc_probe_lines();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "line {i}");
    }
}

// ---------------------------------------------------------------------------
// LSP routines

fn lsp_probe_lines() -> Vec<String> {
    use rustmpeg_codecs_audio::lsp::*;

    let mut lines = Vec::new();
    let mut s = 987654321u32;
    let mut next = || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        s
    };
    let rndd = |next: &mut dyn FnMut() -> u32| (next() as i32) as f64 / 2147483648.0;
    let rndf = |next: &mut dyn FnMut() -> u32| rndd(next) as f32;

    for t in 0..2 {
        let mut lsfq = [0i16; 10];
        for v in lsfq.iter_mut() {
            *v = (next() % 8192) as i16;
        }
        ff_acelp_reorder_lsf(&mut lsfq, 10, 0, 0x2000, 10);
        for (i, v) in lsfq.iter().enumerate() {
            lines.push(format!("RL {t} {i} {v}"));
        }
    }

    for t in 0..2 {
        let mut lsf = [0f32; 16];
        for v in lsf.iter_mut() {
            *v = (rndf(&mut next) * 0.25f32) + 0.5f32;
        }
        ff_set_min_dist_lsf(&mut lsf, 0.05, 16);
        for (i, v) in lsf.iter().enumerate() {
            lines.push(format!("MD {t} {i} {:08x}", v.to_bits()));
        }
    }

    {
        let mut lsf = [0i16; 10];
        let mut lsp = [0i16; 10];
        for v in lsf.iter_mut() {
            *v = (next() % 0x2000) as i16;
        }
        ff_acelp_lsf2lsp(&mut lsp, &lsf, 10);
        for (i, v) in lsp.iter().enumerate() {
            lines.push(format!("L2 {i} {v}"));
        }
    }

    {
        let mut lsf = [0f32; 10];
        let mut lsp = [0f64; 10];
        for v in lsf.iter_mut() {
            *v = rndf(&mut next) * 0.5f32;
        }
        ff_acelp_lsf2lspd(&mut lsp, &lsf, 10);
        for (i, v) in lsp.iter().enumerate() {
            lines.push(format!("LD {i} {:016x}", v.to_bits()));
        }
    }

    {
        let mut lp1 = [0i16; 24];
        let mut lp2 = [0i16; 24];
        let mut lsp2 = [0i16; 10];
        let mut lspp = [0i16; 10];
        for i in 0..10 {
            lsp2[i] = ((next() % 16001) as i32 - 8000) as i16;
            lspp[i] = ((next() % 16001) as i32 - 8000) as i16;
        }
        ff_acelp_lp_decode(&mut lp1, &mut lp2, &lsp2, &lspp, 10);
        for i in 0..24 {
            lines.push(format!("PD {i} {} {}", lp1[i], lp2[i]));
        }
    }

    {
        let mut lsp = [0f64; 20];
        let mut lpc = [0f32; 20];
        let mut acc = -0.9f64;
        for v in lsp.iter_mut() {
            acc += rndd(&mut next).abs() * 0.15 + 0.02;
            *v = acc;
        }
        ff_acelp_lspd2lpc(&lsp, &mut lpc, 10);
        for (i, v) in lpc.iter().enumerate() {
            lines.push(format!("LPD {i} {:08x}", v.to_bits()));
        }
    }

    {
        let mut lsp = [0f64; 16];
        let mut lp = [0f32; 16];
        let mut acc = -0.9f64;
        for v in lsp.iter_mut() {
            acc += rndd(&mut next).abs() * 0.1 + 0.01;
            *v = acc;
        }
        ff_amrwb_lsp2lpc(&lsp, &mut lp, 16);
        for (i, v) in lp.iter().enumerate() {
            lines.push(format!("WB {i} {:08x}", v.to_bits()));
        }
    }

    {
        let mut vals = [0f32; 16];
        for v in vals.iter_mut() {
            *v = rndf(&mut next) * 4.0f32;
        }
        ff_sort_nearly_sorted_floats(&mut vals, 16);
        for (i, v) in vals.iter().enumerate() {
            lines.push(format!("SN {i} {:08x}", v.to_bits()));
        }
    }

    lines
}

#[test]
fn lsp_matches_upstream_c() {
    let want: Vec<String> = include_str!("lsp/expected_c_harness.txt")
        .lines()
        .map(str::to_string)
        .collect();
    let got = lsp_probe_lines();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "line {i}");
    }
}

#[test]
fn lpc_single_sample_special_case() {
    let mut ctx = LpcContext::new();
    ff_lpc_init(&mut ctx, 1, 1, FfLpcType::Levinson);
    let mut refc = [0.0f64; 1];
    ff_lpc_calc_ref_coefs(&mut ctx, &[1234], 1, &mut refc);
    // len == 1 writes a zero window, so autoc = {1, 1} and ref = -1.
    assert_eq!(refc[0], -1.0);

    ff_lpc_init(&mut ctx, 16, 4, FfLpcType::Levinson);
    let zeros = [0i32; 16];
    let mut refc = [0.0f64; 4];
    ff_lpc_calc_ref_coefs(&mut ctx, &zeros, 4, &mut refc);
    for r in refc {
        assert!(r.is_finite());
    }
}
