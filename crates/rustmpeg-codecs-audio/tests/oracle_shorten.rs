//! Oracle differential for the Shorten decoder: encode with a minimal
//! in-test Shorten encoder (version 2, FN_DIFF1 blocks, WAVE verbatim
//! header), decode with ours and with system ffmpeg; samples must be
//! bit-exact (lossless integer codec).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::shorten::ShortenDecoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF};
use std::process::Command;

struct BW {
    bits: Vec<bool>,
}
impl BW {
    fn put(&mut self, val: u32, n: i32) {
        for i in (0..n).rev() {
            self.bits.push((val >> i) & 1 != 0);
        }
    }
    fn ur(&mut self, v: u32, k: i32) {
        let i = v >> k;
        for _ in 0..i {
            self.bits.push(false);
        }
        self.bits.push(true);
        if k > 0 {
            self.put(v & ((1u32 << k) - 1), k);
        }
    }
    fn sr(&mut self, v: i32, k: i32) {
        let u = if v >= 0 { (v as u32) << 1 } else { ((-v) as u32) << 1 | 1 };
        // inverse of (u>>1) ^ -(u&1): v>=0 -> 2v ; v<0 -> -2v-1
        let u = if v >= 0 { u } else { u.wrapping_sub(2) };
        self.ur(u, k + 1);
    }
    fn bytes(&self) -> Vec<u8> {
        let mut bits = self.bits.clone();
        while bits.len() % 8 != 0 {
            bits.push(false);
        }
        let mut out = Vec::new();
        for chunk in bits.chunks(8) {
            let mut b = 0u8;
            for bit in chunk {
                b = (b << 1) | (*bit as u8);
            }
            out.push(b);
        }
        out
    }
}

fn wave_header(rate: u32, channels: u16, bps: u16) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&36u32.to_le_bytes());
    h.extend_from_slice(b"WAVE");
    h.extend_from_slice(b"fmt ");
    h.extend_from_slice(&16u32.to_le_bytes());
    h.extend_from_slice(&1u16.to_le_bytes());
    h.extend_from_slice(&channels.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&(rate * channels as u32 * bps as u32 / 8).to_le_bytes());
    h.extend_from_slice(&(channels * bps / 8).to_le_bytes());
    h.extend_from_slice(&bps.to_le_bytes());
    h.extend_from_slice(b"data");
    h.extend_from_slice(&0u32.to_le_bytes());
    h
}

fn encode_shorten(chans: &[Vec<i32>], rate: u32) -> Vec<u8> {
    let mut bw = BW { bits: Vec::new() };
    for b in b"ajkg" {
        bw.put(*b as u32, 8);
    }
    bw.put(2, 8);
    let mut get_uint = |bw: &mut BW, v: u32| {
        bw.ur(2, 2);
        bw.ur(v, 2);
    };
    get_uint(&mut bw, 3); // ftype S16HL
    get_uint(&mut bw, chans.len() as u32);
    get_uint(&mut bw, 256); // blocksize
    get_uint(&mut bw, 0); // maxnlpc
    get_uint(&mut bw, 0); // nmean
    get_uint(&mut bw, 0); // skip_bytes
    let hdr = wave_header(rate, chans.len() as u16, 16);
    bw.ur(9, 2);
    bw.ur(hdr.len() as u32, 5);
    for byte in hdr {
        bw.ur(byte as u32, 8);
    }
    let total = chans[0].len();
    let nblocks = total.div_ceil(256);
    let mut prev = vec![0i32; chans.len()];
    for blk in 0..nblocks {
        for (ch, chan) in chans.iter().enumerate() {
            let mut xs = Vec::with_capacity(256);
            for i in 0..256 {
                let idx = blk * 256 + i;
                xs.push(if idx < total { chan[idx] } else { 0 });
            }
            let mut res = Vec::with_capacity(256);
            let mut p = prev[ch];
            for &x in &xs {
                res.push(x - p);
                p = x;
            }
            prev[ch] = xs[255];
            let maxabs = res.iter().map(|r| r.unsigned_abs()).max().unwrap_or(0);
            let kres = (32 - (maxabs.wrapping_sub(1)).leading_zeros() as i32).clamp(0, 12);
            bw.ur(1, 2); // FN_DIFF1
            bw.ur(kres as u32, 3);
            for r in res {
                bw.sr(r, kres);
            }
        }
    }
    bw.ur(4, 2); // FN_QUIT
    bw.bytes()
}

fn system_ffmpeg() -> std::ffi::OsString {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return p;
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        let in_target = c.components().any(|x| x.as_os_str() == "target");
        if !in_target && c.is_file() {
            return c.into_os_string();
        }
    }
    panic!("system ffmpeg not found on PATH");
}

fn sine(n: usize, freq: f64, rate: f64, amp: f64) -> Vec<i32> {
    (0..n)
        .map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin()).round() as i32)
        .collect()
}

fn check(name: &str, chans: Vec<Vec<i32>>, rate: u32) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_shn_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let shn_path = dir.join("in.shn");
    let data = encode_shorten(&chans, rate);
    std::fs::write(&shn_path, &data).unwrap();
    let raw_path = dir.join("ref.raw");
    let out = Command::new(system_ffmpeg())
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&shn_path)
        .args(["-f", "s16le", "-acodec", "pcm_s16le"])
        .arg(&raw_path)
        .output()
        .expect("system ffmpeg");
    assert!(out.status.success(), "oracle decode: {}", String::from_utf8_lossy(&out.stderr));
    let oracle_raw = std::fs::read(&raw_path).unwrap();
    let oracle: Vec<i16> = oracle_raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_SHORTEN);
    let mut dec = ShortenDecoder::new();
    dec.open(&par).unwrap();
    let mut ours: Vec<i16> = Vec::new();
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                let nch = f.channels.max(1) as usize;
                for i in 0..f.nb_samples as usize {
                    for c in 0..nch {
                        let plane = f.plane(c);
                        ours.push(i16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]));
                    }
                }
            }
            Err(e) if e == AVERROR_EAGAIN => break,
            Err(e) => panic!("decode error {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                let nch = f.channels.max(1) as usize;
                for i in 0..f.nb_samples as usize {
                    for c in 0..nch {
                        let plane = f.plane(c);
                        ours.push(i16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]));
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }
    assert_eq!(ours, oracle, "{name}: samples not bit-exact (ours {} oracle {})", ours.len(), oracle.len());
    let _ = par;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shorten_mono_exact() {
    check("mono", vec![sine(22050, 440.0, 44100.0, 12000.0)], 44100);
}

#[test]
fn shorten_stereo_exact() {
    check(
        "stereo",
        vec![sine(22050, 440.0, 44100.0, 12000.0), sine(22050, 660.0, 44100.0, 9000.0)],
        44100,
    );
}
