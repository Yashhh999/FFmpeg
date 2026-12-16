//! ATRAC9 oracle tests against the system FFmpeg 9.1.
//!
//! The references under `tests/atrac9/` were produced with
//! `ffmpeg -cpuflags 0 -i <stream> -f f32le ref.f32`, i.e. FFmpeg's
//! portable C transform path (`ff_tx_mdct_inv` + split-radix `fft*_ns`),
//! which is exactly what this port implements. The default x86 AVX2
//! assembly path produces slightly different floats (max difference
//! ~9e-8 on the real sample) and is not reproduced.
//!
//! Fixtures (binary, no ffmpeg needed at test time):
//! - `real48_stereo_*`: 32 superframes of a real 48 kHz stereo ATRAC9
//!   stream (RIFF `.at9` sample from the public atrac9dec sample set;
//!   the FFmpeg FATE suite no longer carries ATRAC9 samples as of
//!   December 2026, so this stands in for it), 768-byte superframes,
//!   4 frames each;
//! - `<tag>_extradata.bin` / `<tag>_pkts.bin` / `<tag>_ref.f32` for the
//!   synthetic streams listed in `cases.txt` (all six channel layouts,
//!   several sample rates, band extension, gradient modes, intensity
//!   stereo base channel flips); references are interleaved f32le.
//!
//! Every comparison is bit-exact (`max error == 0`).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC9};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::atrac9::Atrac9Decoder;
use rustmpeg_util::{AVPacket, AV_SAMPLE_FMT_FLTP};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("atrac9")
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(data_dir().join(name)).unwrap_or_else(|e| panic!("missing fixture {name}: {e}"))
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Decode `npackets` packets and return one f32 vector per output plane.
fn decode_all(extradata: &[u8], block_align: i32, packets: &[u8], npackets: usize) -> Vec<Vec<f32>> {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC9);
    par.extradata = extradata.to_vec();
    par.block_align = block_align;
    let mut dec = Atrac9Decoder::new();
    dec.open(&par).expect("open");
    let mut planes: Vec<Vec<f32>> = Vec::new();
    for pkt in packets.chunks(block_align as usize).take(npackets) {
        dec.send_packet(Some(&AVPacket::new(pkt))).expect("send_packet");
        let frame = dec.receive_frame().expect("receive_frame");
        assert_eq!(frame.format, AV_SAMPLE_FMT_FLTP);
        for ch in 0..frame.channels as usize {
            if planes.len() <= ch {
                planes.push(Vec::new());
            }
            planes[ch].extend(f32s(frame.plane(ch)));
        }
    }
    planes
}

/// Compare one fixture against its oracle reference; returns the number
/// of compared samples per channel.
fn check_case(tag: &str, block_align: i32, npackets: usize) -> usize {
    let extradata = read(&format!("{tag}_extradata.bin"));
    let packets = read(&format!("{tag}_pkts.bin"));
    let want = f32s(&read(&format!("{tag}_ref.f32")));
    let got = decode_all(&extradata, block_align, &packets, npackets);
    let channels = got.len();
    assert!(channels > 0);
    let len = got[0].len();
    assert_eq!(want.len(), len * channels, "{tag}: reference length");

    let mut maxerr = 0.0f32;
    let mut first = None;
    for (ch, plane) in got.iter().enumerate() {
        assert_eq!(plane.len(), len);
        for (i, &v) in plane.iter().enumerate() {
            let w = want[i * channels + ch];
            let e = (v - w).abs();
            if e > 0.0 && first.is_none() {
                first = Some((ch, i, v, w));
            }
            maxerr = maxerr.max(e);
        }
    }
    assert_eq!(
        maxerr, 0.0,
        "{tag}: not sample-exact (first mismatch {first:?})"
    );
    len
}

#[test]
fn oracle_fixtures_are_sample_exact() {
    let manifest = std::fs::read_to_string(data_dir().join("cases.txt")).unwrap();
    let mut cases = 0;
    let mut samples = 0;
    for line in manifest.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let tag = it.next().unwrap();
        let block_align: i32 = it.next().unwrap().parse().unwrap();
        let npackets: usize = it.next().unwrap().parse().unwrap();
        samples += check_case(tag, block_align, npackets);
        cases += 1;
    }
    assert!(cases >= 12);
    assert!(samples >= 1024);
}

#[test]
fn output_frame_properties() {
    let extradata = read("real48_stereo_extradata.bin");
    let packets = read("real48_stereo_pkts.bin");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC9);
    par.extradata = extradata;
    par.block_align = 768;
    let mut dec = Atrac9Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&packets[..768]))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, AV_SAMPLE_FMT_FLTP);
    assert_eq!(f.channels, 2);
    assert_eq!(f.sample_rate, 48000);
    assert_eq!(f.channel_layout, 0x3);
    assert_eq!(f.nb_samples, 1024);
    assert_eq!(f.plane(0).len(), 1024 * 4);
    assert_eq!(f.plane(1).len(), 1024 * 4);
}

// ---------------------------------------------------------------------------
// Malformed input: garbage, truncation, invalid extradata. Any panic (index
// out of bounds, unwrap, arithmetic overflow in debug) fails the test.
// ---------------------------------------------------------------------------

fn xorshift(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Build a 12-byte extradata for a given configuration word. `bits`
/// is written MSB-first after the 0xFE magic.
fn make_extradata(
    version: u32,
    samplerate_idx: u32,
    block_config: u32,
    verification: u32,
    avg_frame_size: u32,
    superframe_idx: u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&version.to_le_bytes());
    let mut w: u64 = 0xFE;
    let mut n = 8;
    for (v, k) in [
        (samplerate_idx, 4),
        (block_config, 3),
        (verification, 1),
        (avg_frame_size - 1, 11),
        (superframe_idx, 2),
    ] {
        w = (w << k) | u64::from(v & ((1 << k) - 1));
        n += k;
    }
    // 8 + 4 + 3 + 1 + 11 + 2 = 29 bits: pad to 32.
    w <<= 32 - n;
    out.extend_from_slice(&(w as u32).to_be_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

#[test]
fn garbage_never_panics() {
    let mut seed = 0x1234_5678u32;
    for layout in 0..6u32 {
        for sri in [0u32, 2, 7, 8, 15] {
            let avg = 96u32;
            let block_align = (avg * 4) as usize;
            let extradata = make_extradata(1, sri, layout, 0, avg, 2);
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC9);
            par.extradata = extradata;
            par.block_align = block_align as i32;
            let mut dec = Atrac9Decoder::new();
            dec.open(&par).unwrap();
            for trial in 0..32 {
                let mut pkt = vec![0u8; block_align];
                for b in pkt.iter_mut() {
                    *b = xorshift(&mut seed) as u8;
                }
                match trial % 4 {
                    1 => pkt.truncate(trial * 3),
                    2 => pkt.clear(),
                    _ => {}
                }
                if dec.send_packet(Some(&AVPacket::new(&pkt))).is_ok() {
                    let _ = dec.receive_frame();
                }
            }
            dec.flush();
        }
    }
}

#[test]
fn truncation_never_panics() {
    let extradata = read("real48_stereo_extradata.bin");
    let packets = read("real48_stereo_pkts.bin");
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC9);
    par.extradata = extradata;
    par.block_align = 768;
    let mut dec = Atrac9Decoder::new();
    dec.open(&par).unwrap();
    for cut in (0..768).step_by(7) {
        let _ = dec.send_packet(Some(&AVPacket::new(&packets[..cut])));
        let _ = dec.receive_frame();
        let _ = dec.send_packet(Some(&AVPacket::new(&packets[768..768 + cut])));
        let _ = dec.receive_frame();
    }
    // Also a valid prefix followed by garbage inside the same packet.
    let mut pkt = packets[..768].to_vec();
    let mut seed = 0xDEAD_BEEFu32;
    for b in pkt.iter_mut().skip(400) {
        *b = xorshift(&mut seed) as u8;
    }
    let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
    let _ = dec.receive_frame();
}

#[test]
fn invalid_extradata_is_rejected() {
    let open = |extradata: Vec<u8>, block_align: i32| {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC9);
        par.extradata = extradata;
        par.block_align = block_align;
        Atrac9Decoder::new().open(&par)
    };
    let good = make_extradata(1, 7, 2, 0, 192, 2);
    assert!(open(good.clone(), 768).is_ok());
    assert!(open(good.clone(), 0).is_err()); // no block align
    assert!(open(good[..11].to_vec(), 768).is_err()); // short extradata
    assert!(open(make_extradata(3, 7, 2, 0, 192, 2), 768).is_err()); // version
    assert!(open(make_extradata(1, 7, 6, 0, 192, 2), 768).is_err()); // block config
    assert!(open(make_extradata(1, 7, 2, 1, 192, 2), 768).is_err()); // verification
    assert!(open(make_extradata(1, 7, 2, 0, 192, 1), 768).is_err()); // odd superframe
    assert!(open(make_extradata(1, 7, 2, 0, 192, 3), 768).is_err());
    let mut bad_magic = good.clone();
    bad_magic[4] = 0x00;
    assert!(open(bad_magic, 768).is_err());
}

#[test]
fn all_layouts_and_rates_open() {
    for layout in 0..6u32 {
        for sri in 0..16u32 {
            let extradata = make_extradata(0, sri, layout, 0, 64, 0);
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC9);
            par.extradata = extradata;
            par.block_align = 64;
            let mut dec = Atrac9Decoder::new();
            dec.open(&par).unwrap();
            // A zero packet decodes or errors, but must not panic.
            let _ = dec.send_packet(Some(&AVPacket::new(&[0u8; 64])));
            let _ = dec.receive_frame();
        }
    }
}
