//! Batch 14 oracle tests: ScreenPressor (`scpr.c` + `scpr3.c`), Panasonic
//! RW2 (`rw2dec.c`) and the Resolume DXV encoder (`dxvenc.c`).
//!
//! `tests/scpr/` holds the packets of the ScreenPressor sample
//! (`samples.ffmpeg.org/V-codecs/SCPR.avi`, 320x240, 105 frames) together with
//! their sizes, the FNV-1a-64 hash of every frame decoded by the system FFmpeg
//! 9.1 (`-cpuflags 0 -threads 1 -fps_mode passthrough`) and frame 0 as raw
//! `bgr0`. The sample exercises the version-2 range coder (`decode`) and the
//! version-2 intra/predicted paths; no version-3 sample exists in the wild.
//!
//! `tests/rw2/` holds crafted RawFormat-8 RW2 files (Panasonic-private IFD0
//! tags) and the FFmpeg 9.1 decode of each in its native bayer16le layout.
//!
//! `tests/dxv/` holds RGBA frames and the DXV packets FFmpeg 9.1's encoder
//! produced for them (`-c:v dxv -format dxt1`), compared byte for byte.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DXV, AV_CODEC_ID_RW2, AV_CODEC_ID_SCPR, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_codecs_image::{DxvEncoder, Rw2Decoder, ScprDecoder};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket};

// -------------------------------------------------------------------- dxv

const AV_PIX_FMT_RGBA: i32 = 26;

/// Encode one RGBA frame and compare the packet byte for byte with FFmpeg
/// 9.1's DXV encoder (`-c:v dxv -format dxt1`).
fn dxv_case(name: &str, input: &[u8], reference: &[u8], w: i32, h: i32) {
    let mut enc = DxvEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DXV);
    par.width = w;
    par.height = h;
    enc.open(&par).unwrap();

    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_RGBA;
    f.width = w;
    f.height = h;
    f.linesize[0] = w * 4;
    f.buf[0] = Some(AVBuffer::from_bytes(input));

    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(pkt.data().len(), reference.len(), "{name}: packet size");
    if pkt.data() != reference {
        let fd = pkt
            .data()
            .iter()
            .zip(reference.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{name}: first diff at {fd}: got {:02x?} want {:02x?}",
            &pkt.data()[fd.saturating_sub(4)..(fd + 8).min(pkt.data().len())],
            &reference[fd.saturating_sub(4)..(fd + 8).min(reference.len())]
        );
    }
}

#[test]
fn dxv_dxt1_128x96() {
    dxv_case(
        "128x96",
        include_bytes!("dxv/in128x96.rgba"),
        include_bytes!("dxv/out128x96.pkt"),
        128,
        96,
    );
}

/// Unaligned dimensions exercise the padding/copy path (130x98 -> 144x112).
#[test]
fn dxv_dxt1_130x98_unaligned() {
    dxv_case(
        "130x98",
        include_bytes!("dxv/in130x98.rgba"),
        include_bytes!("dxv/out130x98.pkt"),
        130,
        98,
    );
}

/// Wrong dimensions/formats must error, never panic.
#[test]
fn dxv_never_panics() {
    let input = include_bytes!("dxv/in128x96.rgba");
    let mut enc = DxvEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DXV);
    par.width = 128;
    par.height = 96;
    enc.open(&par).unwrap();

    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_RGBA;
    f.width = 64;
    f.height = 96;
    f.linesize[0] = 64 * 4;
    f.buf[0] = Some(AVBuffer::from_bytes(&input[..64 * 4 * 96]));
    let _ = enc.send_frame(Some(&f));

    let mut f = AVFrame::new();
    f.format = 0; // YUV420P
    f.width = 128;
    f.height = 96;
    f.linesize[0] = 128;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 128 * 96]));
    let _ = enc.send_frame(Some(&f));

    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_RGBA;
    f.width = 128;
    f.height = 96;
    f.linesize[0] = 128 * 4;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 37]));
    let _ = enc.send_frame(Some(&f));
}

// -------------------------------------------------------------------- rw2

// Crafted RawFormat-8 files (Panasonic-private IFD0 tags) covering multiple
// stripes, joint and escape Huffman symbols, an active gamma LUT, all four
// CFA layouts and 12/14-bit data. Each `.raw` is the system FFmpeg 9.1
// decode (`-cpuflags 0 -threads 1`) in the stream's native bayer16le format.
const RW2_CASES: [(&str, &[u8], &[u8]); 15] = [
    ("a", include_bytes!("rw2/rw2_a.rw2"), include_bytes!("rw2/rw2_a.raw")),
    ("b", include_bytes!("rw2/rw2_b.rw2"), include_bytes!("rw2/rw2_b.raw")),
    ("c", include_bytes!("rw2/rw2_c.rw2"), include_bytes!("rw2/rw2_c.raw")),
    ("d", include_bytes!("rw2/rw2_d.rw2"), include_bytes!("rw2/rw2_d.raw")),
    ("e", include_bytes!("rw2/rw2_e.rw2"), include_bytes!("rw2/rw2_e.raw")),
    ("f2", include_bytes!("rw2/rw2_f2.rw2"), include_bytes!("rw2/rw2_f2.raw")),
    ("f3", include_bytes!("rw2/rw2_f3.rw2"), include_bytes!("rw2/rw2_f3.raw")),
    ("f4", include_bytes!("rw2/rw2_f4.rw2"), include_bytes!("rw2/rw2_f4.raw")),
    ("g", include_bytes!("rw2/rw2_g.rw2"), include_bytes!("rw2/rw2_g.raw")),
    ("h", include_bytes!("rw2/rw2_h.rw2"), include_bytes!("rw2/rw2_h.raw")),
    ("qaa", include_bytes!("rw2/rw2_qaa.rw2"), include_bytes!("rw2/rw2_qaa.raw")),
    ("q55", include_bytes!("rw2/rw2_q55.rw2"), include_bytes!("rw2/rw2_q55.raw")),
    ("q01", include_bytes!("rw2/rw2_q01.rw2"), include_bytes!("rw2/rw2_q01.raw")),
    ("q02", include_bytes!("rw2/rw2_q02.rw2"), include_bytes!("rw2/rw2_q02.raw")),
    ("q04", include_bytes!("rw2/rw2_q04.rw2"), include_bytes!("rw2/rw2_q04.raw")),
];

fn rw2_open() -> Rw2Decoder {
    let mut dec = Rw2Decoder::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RW2);
    dec.open(&par).unwrap();
    dec
}

fn rw2_visible(f: &AVFrame, width: i32, height: i32, bytes_pp: usize) -> Vec<u8> {
    let stride = f.linesize[0] as usize;
    let row = width as usize * bytes_pp;
    let plane = f.plane(0);
    let mut out = Vec::with_capacity(row * height as usize);
    for y in 0..height as usize {
        out.extend_from_slice(&plane[y * stride..y * stride + row]);
    }
    out
}

/// Every crafted RW2 must decode pixel-exactly like FFmpeg 9.1.
#[test]
fn rw2_crafted_frames_pixel_exact() {
    for (name, data, want) in RW2_CASES {
        let mut dec = rw2_open();
        dec.send_packet(Some(&AVPacket::new(data)))
            .unwrap_or_else(|e| panic!("rw2 {name}: send failed {e}"));
        let f = dec
            .receive_frame()
            .unwrap_or_else(|e| panic!("rw2 {name}: receive failed {e}"));
        assert_eq!((f.width, f.height), (8, 8), "rw2 {name} dims");
        let got = rw2_visible(&f, 8, 8, 2);
        assert_eq!(got.len(), want.len(), "rw2 {name} size");
        if got != want {
            let fd = got.iter().zip(want.iter()).position(|(a, b)| a != b).unwrap();
            panic!(
                "rw2 {name}: first diff at {fd}: got {:02x?} want {:02x?}",
                &got[fd.saturating_sub(4)..(fd + 8).min(got.len())],
                &want[fd.saturating_sub(4)..(fd + 8).min(want.len())]
            );
        }
    }
}

/// Truncations and mutations of a RW2 file must never panic.
#[test]
fn rw2_never_panics() {
    let data = include_bytes!("rw2/rw2_e.rw2");
    for cut in 0..data.len().min(600) {
        let mut dec = rw2_open();
        let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
        let _ = dec.receive_frame();
    }
    let mut st: u32 = 0x1234_5678;
    for _ in 0..64 {
        let mut m = data.to_vec();
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        let at = (st as usize) % m.len();
        m[at] ^= (st as u8) | 1;
        let mut dec = rw2_open();
        let _ = dec.send_packet(Some(&AVPacket::new(&m)));
        let _ = dec.receive_frame();
    }
}

// ------------------------------------------------------------------- scpr

const SCPR_W: i32 = 320;
const SCPR_H: i32 = 240;

struct Fnv1a64(u64);

impl Fnv1a64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn update(&mut self, buf: &[u8]) {
        for &b in buf {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Visible pixels in display order. The decoder returns the C frame view:
/// data points at the last memory row with a negative linesize, so display
/// row `y` is memory row `height - 1 - y`.
fn frame_image(f: &AVFrame, width: i32, height: i32) -> Vec<u8> {
    let stride = f.linesize[0].unsigned_abs() as usize;
    let buf = f.buf[0].as_ref().expect("frame buffer").as_slice();
    let row = width as usize * 4;
    assert!(stride >= row);
    let mut out = Vec::with_capacity(row * height as usize);
    for y in 0..height as usize {
        let mem = height as usize - 1 - y;
        out.extend_from_slice(&buf[mem * stride..mem * stride + row]);
    }
    out
}

fn scpr_sizes() -> Vec<usize> {
    include_bytes!("scpr/SCPR.sizes")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
        .collect()
}

fn scpr_open() -> ScprDecoder {
    let mut dec = ScprDecoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_SCPR);
    par.width = SCPR_W;
    par.height = SCPR_H;
    par.bits_per_coded_sample = 32;
    dec.open(&par).unwrap();
    dec
}

/// Every frame of the sample must be pixel-exact against FFmpeg 9.1.
#[test]
fn scpr_sample_frames_pixel_exact() {
    let data = include_bytes!("scpr/SCPR.pkts");
    let hashes = include_bytes!("scpr/SCPR.hashes");
    let frame0 = include_bytes!("scpr/SCPR.frame0.bgr0.raw");
    let sizes = scpr_sizes();
    assert_eq!(hashes.len(), sizes.len() * 8);

    let mut dec = scpr_open();
    let mut pos = 0usize;
    for (n, &size) in sizes.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(&data[pos..pos + size])))
            .unwrap_or_else(|e| panic!("packet {n} failed: {e}"));
        pos += size;
        let f = dec
            .receive_frame()
            .unwrap_or_else(|e| panic!("frame {n} missing: {e}"));
        assert_eq!((f.width, f.height), (SCPR_W, SCPR_H), "frame {n} dims");
        let img = frame_image(&f, SCPR_W, SCPR_H);
        let mut h = Fnv1a64::new();
        h.update(&img);
        let want = u64::from_le_bytes(hashes[n * 8..n * 8 + 8].try_into().unwrap());
        assert_eq!(h.finish(), want, "frame {n} hash");
        if n == 0 {
            assert_eq!(img.len(), frame0.len());
            assert!(img == frame0[..], "frame 0 pixels");
        }
    }
    assert_eq!(pos, data.len());
}
/// Truncated prefixes, mutations and random buffers must never panic.
#[test]
fn scpr_never_panics() {
    let data = include_bytes!("scpr/SCPR.pkts");
    let sizes = scpr_sizes();
    let mut packets: Vec<&[u8]> = Vec::new();
    let mut pos = 0usize;
    for &size in &sizes {
        packets.push(&data[pos..pos + size]);
        pos += size;
    }
    let mut st: u32 = 0x9e37_79b9;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    for pkt in packets.iter().take(12) {
        for cut in [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            16,
            31,
            64,
            127,
            pkt.len() / 2,
            pkt.len() - 1,
        ] {
            if cut <= pkt.len() {
                let mut dec = scpr_open();
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
        for _ in 0..4 {
            let mut m = pkt.to_vec();
            let at = (rnd() as usize) % m.len();
            m[at] ^= (rnd() as u8) | 1;
            let mut dec = scpr_open();
            let _ = dec.send_packet(Some(&AVPacket::new(&m)));
            let _ = dec.receive_frame();
        }
    }
    for _ in 0..32 {
        let len = (rnd() as usize) % 8192;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rnd() as u8;
        }
        let mut dec = scpr_open();
        let _ = dec.send_packet(Some(&AVPacket::new(&buf)));
        let _ = dec.receive_frame();
    }
    // Version-3 entry points: force the frame type and feed garbage.
    for _ in 0..48 {
        let len = (rnd() as usize) % 16384;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rnd() as u8;
        }
        if !buf.is_empty() {
            buf[0] = [0u8, 1, 17, 33, 34][(rnd() % 5) as usize];
        }
        let mut dec = scpr_open();
        let _ = dec.send_packet(Some(&AVPacket::new(&buf)));
        let _ = dec.receive_frame();
    }
}
