//! Standalone oracle for the AAC decoder (LC, HE-AAC/SBR, HE-AACv2/PS).
//!
//! Every fixture under `tests/aacfull/<name>/` embeds
//! - `packets.bin` + `packets.idx`: the complete packet stream (ADTS frames,
//!   or raw access units with an AudioSpecificConfig for `mode=raw`),
//! - `ref_hashes.txt`: for *every* output frame, a FNV-1a 64 hash of each
//!   channel plane produced by system ffmpeg 9.1
//!   (`-cpuflags 0 -flags2 +skip_manual`),
//! - `ref_raw.bin`: the first `raw_frames` frames as planar f32, for a
//!   sample-exact (max error 0) check.
//!
//! The hash comparison proves bit-exactness for every frame; the raw excerpt
//! additionally asserts every sample is bit-identical (max error exactly 0).
//! Fixtures are regenerated with `cargo run --example aacfull_gen`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::aac::AacDecoder;
use rustmpeg_util::{AVERROR_EOF, AVPacket};

fn fixture_dir(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("aacfull")
        .join(name)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

struct Fixture {
    name: &'static str,
    channels: usize,
    raw: bool,
    frames: usize,
    frame_size: usize,
    raw_frames: usize,
    packets: Vec<Vec<u8>>,
    extradata: Vec<u8>,
    hashes: Vec<Vec<u64>>,
    raw_ref: Vec<u8>,
}

const FIXTURES: &[&str] = &[
    "lc_mono_44",
    "lc_stereo_44",
    "lc_3ch_44",
    "lc_51_44",
    "lc_51_96",
    "lc_mono_88",
    "lc_8ch_pce",
    "he_aac_stereo_48",
    "he_aacv2_ps_04",
    "he_aacv2_ps_06",
    "lc_stereo_raw_asc",
    "sr_8000",
    "sr_11025",
    "sr_12000",
    "sr_16000",
    "sr_22050",
    "sr_24000",
    "sr_32000",
    "sr_44100",
    "sr_48000",
    "sr_64000",
    "sr_88200",
    "sr_96000",
];

fn load(name: &'static str) -> Fixture {
    let dir = fixture_dir(name);
    let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
    let mut channels = 0usize;
    let mut raw = false;
    let mut frames = 0usize;
    let mut frame_size = 0usize;
    let mut raw_frames = 0usize;
    for line in meta.lines() {
        let (k, v) = line.split_once('=').unwrap();
        match k {
            "channels" => channels = v.parse().unwrap(),
            "mode" => raw = v == "raw",
            "frames" => frames = v.parse().unwrap(),
            "frame_size" => frame_size = v.parse().unwrap(),
            "raw_frames" => raw_frames = v.parse().unwrap(),
            _ => {}
        }
    }
    let pkt_data = std::fs::read(dir.join("packets.bin")).unwrap();
    let idx = std::fs::read(dir.join("packets.idx")).unwrap();
    let mut packets = Vec::new();
    let mut off = 0usize;
    for len in idx.chunks_exact(4) {
        let n = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        packets.push(pkt_data[off..off + n].to_vec());
        off += n;
    }
    assert_eq!(off, pkt_data.len(), "{name}: packet index");
    assert_eq!(packets.len(), frames, "{name}: packet count");
    let extradata = if raw {
        let hex = std::fs::read_to_string(dir.join("extradata.hex")).unwrap();
        let hex = hex.trim();
        (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    } else {
        Vec::new()
    };
    let hashes = std::fs::read_to_string(dir.join("ref_hashes.txt"))
        .unwrap()
        .lines()
        .map(|l| l.split(' ').map(|h| u64::from_str_radix(h, 16).unwrap()).collect())
        .collect();
    let raw_ref = std::fs::read(dir.join("ref_raw.bin")).unwrap();
    Fixture {
        name,
        channels,
        raw,
        frames,
        frame_size,
        raw_frames,
        packets,
        extradata,
        hashes,
        raw_ref,
    }
}

#[test]
fn aac_decoder_bit_exact_against_ffmpeg_9_1() {
    for name in FIXTURES {
        let f = load(name);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        if f.raw {
            par.extradata = f.extradata.clone();
            par.ch_layout.nb_channels = f.channels as i32;
        }
        let mut dec = AacDecoder::new();
        dec.open(&par).unwrap_or_else(|e| panic!("{}: open failed {e}", f.name));

        let mut frame_no = 0usize;
        let mut raw_off = 0usize;
        let mut max_err = 0f32;
        for (pkt_no, pkt) in f.packets.iter().enumerate() {
            if !f.raw {
                dec.configure_from_adts(pkt)
                    .unwrap_or_else(|e| panic!("{}: packet {pkt_no} header {e}", f.name));
            }
            dec.send_packet(Some(&AVPacket::new(pkt)))
                .unwrap_or_else(|e| panic!("{}: packet {pkt_no} decode error {e}", f.name));
            loop {
                match dec.receive_frame() {
                    Ok(fr) => {
                        assert_eq!(
                            fr.nb_samples as usize, f.frame_size,
                            "{}: frame {frame_no} size",
                            f.name
                        );
                        assert_eq!(fr.channels as usize, f.channels, "{}: channels", f.name);
                        for c in 0..f.channels {
                            let plane = fr.plane(c);
                            let h = fnv1a(plane);
                            assert_eq!(
                                h, f.hashes[frame_no][c],
                                "{}: frame {frame_no} ch {c} not bit-exact",
                                f.name
                            );
                            if frame_no < f.raw_frames {
                                for s in 0..f.frame_size {
                                    let got = f32::from_le_bytes([
                                        plane[s * 4],
                                        plane[s * 4 + 1],
                                        plane[s * 4 + 2],
                                        plane[s * 4 + 3],
                                    ]);
                                    let want = f32::from_le_bytes([
                                        f.raw_ref[raw_off + s * 4],
                                        f.raw_ref[raw_off + s * 4 + 1],
                                        f.raw_ref[raw_off + s * 4 + 2],
                                        f.raw_ref[raw_off + s * 4 + 3],
                                    ]);
                                    assert!(got.is_finite(), "{}: non-finite sample", f.name);
                                    let err = (got - want).abs();
                                    max_err = max_err.max(err);
                                    assert_eq!(
                                        got.to_bits(),
                                        want.to_bits(),
                                        "{}: frame {frame_no} ch {c} sample {s}",
                                        f.name
                                    );
                                }
                                raw_off += f.frame_size * 4;
                            }
                        }
                        frame_no += 1;
                    }
                    Err(e) if e == AVERROR_EAGAIN => break,
                    Err(e) => panic!("{}: receive error {e}", f.name),
                }
            }
        }
        dec.send_packet(None).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(_fr) => panic!("{}: unexpected frame after flush", f.name),
                Err(e) if e == AVERROR_EOF => break,
                Err(e) => panic!("{}: flush error {e}", f.name),
            }
        }
        assert_eq!(frame_no, f.frames, "{}: frame count", f.name);
        println!(
            "{}: {} frames bit-exact, excerpt max error {max_err:e}",
            f.name, frame_no
        );
    }
}
