//! Standalone oracle for the native Vorbis encoder (`ffmpeg -c:a vorbis
//! -strict -2`), ported from FFmpeg release/9.1 `vorbisenc.c`.
//!
//! Each fixture under `tests/vorbisenc/<name>/` embeds:
//! - `in.f32`: the exact interleaved float PCM the reference encoder received;
//! - `extradata.bin`: the encoder's Xiph-laced identification/comment/setup
//!   header packets (captured as Matroska CodecPrivate, before the Ogg muxer
//!   rewrites the comment packet);
//! - `packets.bin`: u32le count, then u32le length + audio packet bytes.
//!
//! Every header byte and every audio packet our encoder emits must be
//! byte-identical to the reference, and our own Vorbis decoder must decode
//! the result.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VORBIS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::vorbis::VorbisDecoder;
use rustmpeg_codecs_audio::vorbisenc::VorbisEncoder;
use rustmpeg_util::{AV_SAMPLE_FMT_FLTP, AVPacket};

struct Fixture {
    name: &'static str,
    sample_rate: i32,
    channels: usize,
    /// Effective encoder quality (`-q:a`; the CLI maps negative values to
    /// the default quality 8).
    quality: f32,
    pcm: Vec<f32>,
    extradata: Vec<u8>,
    packets: Vec<Vec<u8>>,
}

fn fixture_dir(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("vorbisenc")
        .join(name)
}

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

fn load(name: &'static str) -> Fixture {
    let dir = fixture_dir(name);
    let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
    let mut sample_rate = 0i32;
    let mut channels = 0usize;
    let mut quality = "default".to_string();
    for line in meta.lines() {
        let (k, v) = line.split_once('=').unwrap();
        match k {
            "sample_rate" => sample_rate = v.parse().unwrap(),
            "channels" => channels = v.parse().unwrap(),
            "quality" => quality = v.to_string(),
            _ => {}
        }
    }
    // The CLI treats a negative -q:a as "use the default", and the native
    // encoder's default is 8.
    let quality = match quality.as_str() {
        "default" => 8.0,
        q if q.starts_with('-') => 8.0,
        q => q.parse().unwrap(),
    };
    let raw = std::fs::read(dir.join("in.f32")).unwrap();
    let pcm = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Fixture {
        name,
        sample_rate,
        channels,
        quality,
        pcm,
        extradata: std::fs::read(dir.join("extradata.bin")).unwrap(),
        packets: read_packets(&std::fs::read(dir.join("packets.bin")).unwrap()),
    }
}

fn encode(f: &Fixture) -> Vec<Vec<u8>> {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_VORBIS);
    par.sample_rate = f.sample_rate;
    par.ch_layout.nb_channels = f.channels as i32;
    let mut enc = VorbisEncoder::new();
    enc.set_quality(f.quality);
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", f.name));

    let total = f.pcm.len() / f.channels;
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < total {
        let n = (total - pos).min(1024);
        let mut planes: Vec<Vec<f32>> = (0..f.channels).map(|_| Vec::with_capacity(n)).collect();
        for i in 0..n {
            for (c, plane) in planes.iter_mut().enumerate() {
                plane.push(f.pcm[(pos + i) * f.channels + c]);
            }
        }
        enc.send_planar(Some(&planes))
            .unwrap_or_else(|e| panic!("{}: send failed {e}", f.name));
        while let Ok(p) = enc.receive_packet() {
            out.push(p.data().to_vec());
        }
        pos += n;
    }
    enc.send_planar(None)
        .unwrap_or_else(|e| panic!("{}: flush failed {e}", f.name));
    while let Ok(p) = enc.receive_packet() {
        out.push(p.data().to_vec());
    }
    out
}

const FIXTURES: [&str; 8] = [
    "st48_q3",
    "st48_q3_lr",
    "st44_q3",
    "st8k_q3",
    "st48_qm1",
    "st48_q5",
    "st48_q10",
    "st48_q8_default",
];

#[test]
fn vorbisenc_byte_identical_to_oracle() {
    for name in FIXTURES {
        let f = load(name);
        let got = encode(&f);
        assert_eq!(got.len(), f.packets.len(), "{}: audio packet count", f.name);
        for (i, (g, r)) in got.iter().zip(f.packets.iter()).enumerate() {
            assert_eq!(r, g, "{}: audio packet {i}", f.name);
        }
        let mut enc = VorbisEncoder::new();
        enc.set_quality(f.quality);
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_VORBIS);
        par.sample_rate = f.sample_rate;
        par.ch_layout.nb_channels = f.channels as i32;
        enc.open(&par).unwrap();
        assert_eq!(
            enc.extradata(),
            &f.extradata[..],
            "{}: header packets",
            f.name
        );
        println!(
            "{}: {} audio packets + 3 headers byte-identical ({} bytes)",
            f.name,
            got.len(),
            got.iter().map(Vec::len).sum::<usize>() + f.extradata.len()
        );
    }
}

#[test]
fn vorbisdec_decodes_our_encoder_output() {
    for name in FIXTURES {
        let f = load(name);
        let packets = encode(&f);
        let mut enc = VorbisEncoder::new();
        enc.set_quality(f.quality);
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_VORBIS);
        par.sample_rate = f.sample_rate;
        par.ch_layout.nb_channels = f.channels as i32;
        enc.open(&par).unwrap();

        let mut dec = VorbisDecoder::new();
        let mut dpar = AVCodecParameters::new(1, AV_CODEC_ID_VORBIS);
        dpar.extradata = enc.extradata().to_vec();
        dpar.sample_rate = f.sample_rate;
        dpar.ch_layout.nb_channels = f.channels as i32;
        dec.open(&dpar)
            .unwrap_or_else(|e| panic!("{}: decoder open failed {e}", f.name));
        let mut frames = 0usize;
        let mut samples = 0usize;
        for p in &packets {
            dec.send_packet(Some(&AVPacket::new(p)))
                .unwrap_or_else(|e| panic!("{}: decoder rejected packet {frames} ({e})", f.name));
            while let Ok(fr) = dec.receive_frame() {
                assert_eq!(fr.format, AV_SAMPLE_FMT_FLTP);
                assert_eq!(fr.channels as usize, f.channels);
                frames += 1;
                samples += fr.nb_samples as usize;
            }
        }
        assert!(frames > 0, "{}: decoder produced no frames", f.name);
        println!(
            "{}: decoder accepted {} packets, {frames} frames, {samples} samples",
            f.name,
            packets.len()
        );
    }
}

#[test]
fn vorbisenc_rejects_non_stereo() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_VORBIS);
    par.sample_rate = 44100;
    par.ch_layout.nb_channels = 1;
    let mut enc = VorbisEncoder::new();
    assert!(
        enc.open(&par).is_err(),
        "mono must be rejected like upstream"
    );
}
