//! Standalone oracle for the native AAC-LC encoder (`ffmpeg -c:a aac`).
//!
//! Each fixture under `tests/aacenc/` embeds the exact float PCM the reference
//! encoder consumed and the reference ADTS packets produced by FFmpeg
//! release/9.1 on x86-64 (AVX2 code paths).  The PCM was captured from the
//! reference pipeline (`-af aformat=sample_fmts=fltp -f f32le`) and verified to
//! reproduce `ref.aac` byte-for-byte when re-encoded by the reference encoder.
//!
//! Every packet our encoder emits must be byte-identical to the reference, and
//! our own AAC decoder must be able to decode the result.

use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_codecs_audio::aac::AacDecoder;
use rustmpeg_codecs_audio::aacenc::{adts_header, AacEncoder};
use rustmpeg_codecs_audio::aacenc_psy::EncConfig;
use rustmpeg_util::{AVERROR_EOF, AVPacket};

struct Fixture {
    name: &'static str,
    sample_rate: i32,
    channels: i32,
    bit_rate: i64,
    /// Interleaved f32 PCM exactly as the reference encoder received it.
    pcm: Vec<f32>,
    /// Reference ADTS frames (header included).
    adts: Vec<Vec<u8>>,
}

fn fixture_dir(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("aacenc")
        .join(name)
}

fn parse_adts(data: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut i = 0usize;
    while i + 7 <= data.len() {
        assert_eq!(data[i], 0xFF, "adts sync at {i}");
        assert_eq!(data[i + 1] & 0xF6, 0xF0, "adts header at {i}");
        let len = (((data[i + 3] & 3) as usize) << 11)
            | ((data[i + 4] as usize) << 3)
            | ((data[i + 5] as usize) >> 5);
        assert!(len >= 7 && i + len <= data.len(), "adts frame at {i}");
        frames.push(data[i..i + len].to_vec());
        i += len;
    }
    assert_eq!(i, data.len(), "trailing adts bytes");
    frames
}

fn load(name: &'static str) -> Fixture {
    let dir = fixture_dir(name);
    let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
    let mut sample_rate = 0i32;
    let mut channels = 0i32;
    let mut bit_rate = 0i64;
    for line in meta.lines() {
        let (k, v) = line.split_once('=').unwrap();
        match k {
            "sample_rate" => sample_rate = v.parse().unwrap(),
            "channels" => channels = v.parse().unwrap(),
            "bit_rate" => bit_rate = v.parse().unwrap(),
            _ => panic!("unknown meta key {k}"),
        }
    }
    let raw = std::fs::read(dir.join("in.f32")).unwrap();
    let pcm = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let adts = parse_adts(&std::fs::read(dir.join("ref.aac")).unwrap());
    Fixture {
        name,
        sample_rate,
        channels,
        bit_rate,
        pcm,
        adts,
    }
}

fn encode(f: &Fixture) -> (Vec<Vec<u8>>, i32, i32) {
    let mut enc = AacEncoder::new();
    let cfg = EncConfig {
        sample_rate: f.sample_rate,
        channels: f.channels,
        bit_rate: f.bit_rate,
        bit_rate_tolerance: 4_000_000,
        flags_qscale: false,
        global_quality: 0,
        cutoff: 0,
        frame_size: 0,
        frame_num: 0,
    };
    enc.init(cfg, -99).unwrap_or_else(|e| panic!("{}: init failed {e}", f.name));

    let ch = f.channels as usize;
    let total = f.pcm.len() / ch;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < total {
        let n = std::cmp::min(1024, total - pos);
        let frame: Vec<Vec<f32>> = (0..ch)
            .map(|c| (0..n).map(|i| f.pcm[(pos + i) * ch + c]).collect())
            .collect();
        enc.send_frame(Some(&frame)).unwrap();
        while let Ok(pkt) = enc.receive_packet() {
            out.push(pkt.data().to_vec());
        }
        pos += n;
    }
    enc.send_frame(None).unwrap();
    while let Ok(pkt) = enc.receive_packet() {
        out.push(pkt.data().to_vec());
    }
    (out, enc.samplerate_index(), enc.channel_config())
}

/// Decode the reference ADTS stream with our own AAC decoder.
fn decode_roundtrip(f: &Fixture) -> usize {
    let mut dec = AacDecoder::new();
    let mut samples = 0usize;
    let mut frames = 0usize;
    for (fi, frame) in f.adts.iter().enumerate() {
        dec.configure_from_adts(frame).unwrap();
        dec.send_packet(Some(&AVPacket::new(frame)))
            .unwrap_or_else(|e| panic!("{}: decoder rejected our output at frame {fi} ({e})", f.name));
        loop {
            match dec.receive_frame() {
                Ok(fr) => {
                    frames += 1;
                    assert_eq!(fr.channels as i32, f.channels, "{}: decoded channels", f.name);
                    for c in 0..f.channels as usize {
                        let plane = fr.plane(c);
                        for s in plane.chunks_exact(4) {
                            let v = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                            assert!(v.is_finite(), "{}: non-finite decoded sample", f.name);
                        }
                    }
                    samples += fr.nb_samples as usize;
                }
                Err(e) if e == rustmpeg_codec_core::traits::AVERROR_EAGAIN => break,
                Err(e) => panic!("{}: decode error {e}", f.name),
            }
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(fr) => {
                frames += 1;
                samples += fr.nb_samples as usize;
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{}: flush decode error {e}", f.name),
        }
    }
    assert!(frames > 0, "{}: decoder produced no frames", f.name);
    samples
}

const FIXTURES: [(&str, i32, i32, i64); 5] = [
    ("mono_44100_128k_03", 44100, 1, 128000),
    ("stereo_48000_128k_03", 48000, 2, 128000),
    ("mono_8000_128k_03", 8000, 1, 128000),
    ("mono_44100_64k_03", 44100, 1, 64000),
    ("mono_44100_128k_2s", 44100, 1, 128000),
];

#[test]
fn aacenc_byte_identical_to_oracle() {
    for (name, sr, ch, br) in FIXTURES {
        let f = load(name);
        assert_eq!((f.sample_rate, f.channels, f.bit_rate), (sr, ch, br), "{name}: metadata");
        let (got, sridx, chconf) = encode(&f);
        assert_eq!(got.len(), f.adts.len(), "{name}: packet count");
        for (i, (g, r)) in got.iter().zip(f.adts.iter()).enumerate() {
            assert_eq!(&r[7..], &g[..], "{name}: packet {i} payload");
            let hdr = adts_header(1, sridx, chconf, g.len());
            assert_eq!(&r[..7], &hdr[..], "{name}: packet {i} adts header");
        }
        println!("{name}: {} packets byte-identical", got.len());
    }
}

#[test]
fn aacdec_decodes_our_encoder_output() {
    for (name, _, _, _) in FIXTURES {
        if let Ok(only) = std::env::var("AAC_ONLY") {
            if only != name {
                continue;
            }
        }
        let f = load(name);
        let n = decode_roundtrip(&f);
        println!("{name}: decoded {} samples", n);
    }
}


