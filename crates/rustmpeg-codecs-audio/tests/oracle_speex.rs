//! Speex oracle tests: fixtures generated once with the system FFmpeg 9.1
//! (native `speex` decoder) and embedded as binary files. No FFmpeg is needed
//! at test time.
//!
//! For every fixture the decoder output must be bit-identical to the oracle
//! in the float domain, and sample-exact after the libswresample FLT->S16
//! conversion (`av_clip_int16(lrintf(x * 32768))`) used by `-f s16le`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SPEEX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::speex::{flt_to_s16, SpeexDecoder};
use rustmpeg_util::{AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

struct Fixture {
    name: &'static str,
    extra: &'static [u8],
    pkts: &'static [u8],
    ref_s16: &'static [u8],
    ref_f32: &'static [u8],
    /// Packets the oracle decoder rejects (FFmpeg logs "Decoding error" and
    /// drops the partially decoded frame).
    errored_packets: usize,
}

static FIXTURES: &[Fixture] = &[
    Fixture {
        name: "nb8_mono",
        extra: include_bytes!("speex/nb8_mono_extra.bin"),
        pkts: include_bytes!("speex/nb8_mono_pkts.bin"),
        ref_s16: include_bytes!("speex/nb8_mono_ref.s16"),
        ref_f32: include_bytes!("speex/nb8_mono_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "nb8_q3",
        extra: include_bytes!("speex/nb8_q3_extra.bin"),
        pkts: include_bytes!("speex/nb8_q3_pkts.bin"),
        ref_s16: include_bytes!("speex/nb8_q3_ref.s16"),
        ref_f32: include_bytes!("speex/nb8_q3_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "wb16_mono",
        extra: include_bytes!("speex/wb16_mono_extra.bin"),
        pkts: include_bytes!("speex/wb16_mono_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_mono_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_mono_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "wb16_stereo",
        extra: include_bytes!("speex/wb16_stereo_extra.bin"),
        pkts: include_bytes!("speex/wb16_stereo_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_stereo_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_stereo_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "wb16_vbrq1",
        extra: include_bytes!("speex/wb16_vbrq1_extra.bin"),
        pkts: include_bytes!("speex/wb16_vbrq1_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_vbrq1_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_vbrq1_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "wb16_long",
        extra: include_bytes!("speex/wb16_long_extra.bin"),
        pkts: include_bytes!("speex/wb16_long_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_long_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_long_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "uwb32_mono",
        extra: include_bytes!("speex/uwb32_mono_extra.bin"),
        pkts: include_bytes!("speex/uwb32_mono_pkts.bin"),
        ref_s16: include_bytes!("speex/uwb32_mono_ref.s16"),
        ref_f32: include_bytes!("speex/uwb32_mono_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "wb16_fpp3",
        extra: include_bytes!("speex/wb16_fpp3_extra.bin"),
        pkts: include_bytes!("speex/wb16_fpp3_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_fpp3_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_fpp3_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        // VAD+DTX: contains null-mode (no transmission) frames.
        name: "wb16_dtx",
        extra: include_bytes!("speex/wb16_dtx_extra.bin"),
        pkts: include_bytes!("speex/wb16_dtx_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_dtx_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_dtx_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        // Lowest CBR quality: vocoder/comfort-noise submodes.
        name: "nb8_q0",
        extra: include_bytes!("speex/nb8_q0_extra.bin"),
        pkts: include_bytes!("speex/nb8_q0_pkts.bin"),
        ref_s16: include_bytes!("speex/nb8_q0_ref.s16"),
        ref_f32: include_bytes!("speex/nb8_q0_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        name: "nb8_q5",
        extra: include_bytes!("speex/nb8_q5_extra.bin"),
        pkts: include_bytes!("speex/nb8_q5_pkts.bin"),
        ref_s16: include_bytes!("speex/nb8_q5_ref.s16"),
        ref_f32: include_bytes!("speex/nb8_q5_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        // Wideband lowest quality: folding without fixed codebook.
        name: "wb16_q0",
        extra: include_bytes!("speex/wb16_q0_extra.bin"),
        pkts: include_bytes!("speex/wb16_q0_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_q0_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_q0_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        // Wideband highest quality: double codebook path.
        name: "wb16_q10",
        extra: include_bytes!("speex/wb16_q10_extra.bin"),
        pkts: include_bytes!("speex/wb16_q10_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_q10_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_q10_ref.f32"),
        errored_packets: 0,
    },
    Fixture {
        // Stereo with 3 frames per packet: exercises the in-place stereo
        // expansion overlapping the next frame's decode area, exactly as C.
        name: "wb16_stereo_fpp3",
        extra: include_bytes!("speex/wb16_stereo_fpp3_extra.bin"),
        pkts: include_bytes!("speex/wb16_stereo_fpp3_pkts.bin"),
        ref_s16: include_bytes!("speex/wb16_stereo_fpp3_ref.s16"),
        ref_f32: include_bytes!("speex/wb16_stereo_fpp3_ref.f32"),
        errored_packets: 0,
    },
];

fn split_packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    assert_eq!(pos, data.len(), "framed packet file has trailing bytes");
    out
}

fn f32_samples(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn s16_samples(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn decode_fixture(fx: &Fixture) -> (Vec<f32>, usize, usize) {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
    par.extradata = fx.extra.to_vec();
    let mut d = SpeexDecoder::new();
    d.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", fx.name));
    let channels = d.channels() as usize;
    assert!(
        channels == 1 || channels == 2,
        "{}: channels {channels}",
        fx.name
    );

    let mut out = Vec::new();
    let mut frames = 0usize;
    let mut errors = 0usize;
    for (i, p) in split_packets(fx.pkts).iter().enumerate() {
        match d.send_packet(Some(&AVPacket::new(p))) {
            Ok(()) => {
                let f = d
                    .receive_frame()
                    .unwrap_or_else(|e| panic!("{}: pkt {i} receive failed {e}", fx.name));
                assert_eq!(f.channels as usize, channels);
                let data = f.plane(0);
                let want = f.nb_samples as usize * channels * 4;
                assert_eq!(data.len(), want, "{}: pkt {i} plane size", fx.name);
                for c in data.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                frames += 1;
            }
            Err(_) => errors += 1,
        }
    }
    (out, frames, errors)
}

fn check_fixture(fx: &Fixture) {
    let (got, _frames, errors) = decode_fixture(fx);
    assert_eq!(
        errors, fx.errored_packets,
        "{}: errored packet count",
        fx.name
    );

    // Bit-exact float comparison: catches any deviation in the decoder
    // arithmetic, including 1-ULP libm differences.
    let want_f32 = f32_samples(fx.ref_f32);
    assert_eq!(got.len(), want_f32.len(), "{}: float sample count", fx.name);
    for (i, (g, w)) in got.iter().zip(want_f32.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{}: float mismatch at {i}: got {g:?} want {w:?}",
            fx.name
        );
    }

    // Sample-exact after the libswresample FLT->S16 conversion.
    let want_s16 = s16_samples(fx.ref_s16);
    assert_eq!(got.len(), want_s16.len(), "{}: s16 sample count", fx.name);
    for (i, (g, w)) in got.iter().zip(want_s16.iter()).enumerate() {
        let gs = flt_to_s16(*g);
        assert_eq!(
            gs, *w,
            "{}: s16 mismatch at {i}: got {gs} want {w} (float {g:?})",
            fx.name
        );
    }
}

macro_rules! fixture_test {
    ($fn_name:ident, $name:literal) => {
        #[test]
        fn $fn_name() {
            let fx = FIXTURES.iter().find(|f| f.name == $name).unwrap();
            check_fixture(fx);
        }
    };
}

fixture_test!(speex_nb8_mono_oracle_exact, "nb8_mono");
fixture_test!(speex_nb8_q3_oracle_exact, "nb8_q3");
fixture_test!(speex_wb16_mono_oracle_exact, "wb16_mono");
fixture_test!(speex_wb16_stereo_oracle_exact, "wb16_stereo");
fixture_test!(speex_wb16_vbrq1_oracle_exact, "wb16_vbrq1");
fixture_test!(speex_wb16_long_oracle_exact, "wb16_long");
fixture_test!(speex_uwb32_mono_oracle_exact, "uwb32_mono");
fixture_test!(speex_wb16_fpp3_oracle_exact, "wb16_fpp3");
fixture_test!(speex_wb16_dtx_oracle_exact, "wb16_dtx");
fixture_test!(speex_nb8_q0_oracle_exact, "nb8_q0");
fixture_test!(speex_nb8_q5_oracle_exact, "nb8_q5");
fixture_test!(speex_wb16_q0_oracle_exact, "wb16_q0");
fixture_test!(speex_wb16_q10_oracle_exact, "wb16_q10");
fixture_test!(speex_wb16_stereo_fpp3_oracle_exact, "wb16_stereo_fpp3");

fn open(fx: &Fixture) -> SpeexDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
    par.extradata = fx.extra.to_vec();
    let mut d = SpeexDecoder::new();
    d.open(&par).unwrap();
    d
}

#[test]
fn truncated_and_corrupt_packets_never_panic() {
    let fx = &FIXTURES[2]; // wb16_mono
    let packets = split_packets(fx.pkts);
    let p = packets[3];

    // Truncations of a valid packet.
    for len in 0..p.len() {
        let mut d = open(fx);
        let _ = d.send_packet(Some(&AVPacket::new(&p[..len])));
    }

    // Byte corruption at every offset.
    for i in 0..p.len() {
        let mut bad = p.to_vec();
        bad[i] ^= 0xA5;
        let mut d = open(fx);
        let _ = d.send_packet(Some(&AVPacket::new(&bad)));
    }

    // Random garbage of assorted sizes.
    let mut seed = 0x1234_5678u32;
    for len in [0usize, 1, 5, 17, 62, 63, 100, 255, 1024] {
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (seed >> 24) as u8;
        }
        let mut d = open(fx);
        let _ = d.send_packet(Some(&AVPacket::new(&buf)));
    }

    // A valid stream with the last packet cut in half must still be safe.
    let mut d = open(fx);
    for (i, p) in packets.iter().enumerate() {
        let data: &[u8] = if i + 1 == packets.len() {
            &p[..p.len() / 2]
        } else {
            p
        };
        if d.send_packet(Some(&AVPacket::new(data))).is_err() {
            break;
        }
        let _ = d.receive_frame();
    }
}

#[test]
fn flush_and_eof_semantics() {
    let fx = &FIXTURES[2];
    let packets = split_packets(fx.pkts);
    let mut d = open(fx);

    // No input yet: EAGAIN, not EOF.
    assert_eq!(d.receive_frame().unwrap_err(), -11);

    d.send_packet(Some(&AVPacket::new(packets[0]))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 320);
    assert_eq!(d.receive_frame().unwrap_err(), -11);

    // Flush discards queued output and keeps the decoder usable.
    d.flush();
    assert_eq!(d.receive_frame().unwrap_err(), -11);

    // Empty packet is invalid data, like C's bit reader running dry.
    assert_eq!(
        d.send_packet(Some(&AVPacket::new(&[]))).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // Drain and EOF.
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn open_rejects_invalid_extradata() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
    par.extradata = b"not a speex header".to_vec();
    let mut d = SpeexDecoder::new();
    assert_eq!(d.open(&par).unwrap_err(), AVERROR_INVALIDDATA);

    // Without extradata C falls back to sample rate / channel layout.
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_SPEEX);
    par.sample_rate = 16000;
    par.ch_layout.nb_channels = 1;
    let mut d = SpeexDecoder::new();
    d.open(&par).unwrap();
    assert_eq!(d.sample_rate(), 16000);
    assert_eq!(d.frame_size(), 320);
    assert_eq!(d.channels(), 1);
}
