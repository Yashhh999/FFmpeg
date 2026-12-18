//! Batch 13 oracle tests: MSS4 (`mts2`), the HAP encoder and the LZW
//! encoder.
//!
//! `tests/mss4/` holds the FATE `mts2` sample split into packets (plus their
//! sizes), the per-plane FNV-1a-64 hashes of every oracle-decoded frame and
//! frame 0 as raw `yuv444p`. `tests/hapenc/` holds RGBA input frames and the
//! HAP packets produced by FFmpeg 9.1 (`Hap1`/`Hap5`/`HapY`, none and snappy
//! second-stage compression, one and many chunks) - packets are compared
//! byte for byte.
//!
//! `tests/lzwenc/` holds raw row data plus the LZW-coded TIFF strips
//! (rgb24/gray8/rgba) and a GIF re-encode's index rows and LZW sub-block
//! stream, all produced by FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_HAP, AV_CODEC_ID_MTS2, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Encoder as _};
use rustmpeg_codecs_image::hapenc::{
    HAP_COMP_NONE, HAP_COMP_SNAPPY, HAP_FMT_RGBADXT5, HAP_FMT_RGBDXT1, HAP_FMT_YCOCGDXT5,
};
use rustmpeg_codecs_image::{HapEncoder, LzwEncoder, LzwMode, Mss4Decoder};
use rustmpeg_util::{AVFrame, AVPacket};

// ------------------------------------------------------------------ mss4

const MSS4_W: i32 = 1368;
const MSS4_H: i32 = 768;
const MSS4_SIZES: [usize; 17] = [
    47314, 30580, 25868, 26391, 30125, 25465, 26306, 19978, 18230, 8, 8, 8, 8, 8, 8, 578, 2988,
];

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

/// The FATE `mts2` sample (`sample.xesc`, ASF, 1368x768 YUV444P) decoded
/// packet by packet. Every frame of every plane is asserted against the
/// FNV-1a-64 hashes of the system FFmpeg 9.1 output (`-cpuflags 0
/// -threads 1 -fps_mode passthrough`); frame 0 is additionally compared
/// pixel-exact against the embedded raw reference.
#[test]
fn mss4_sample_frames_pixel_exact() {
    let data = include_bytes!("mss4/sample.pkts");
    let hashes = include_bytes!("mss4/sample.hashes");
    let frame0 = include_bytes!("mss4/frame0.yuv444p.raw");
    assert_eq!(hashes.len(), MSS4_SIZES.len() * 3 * 8);

    let mut dec = Mss4Decoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MTS2);
    par.width = MSS4_W;
    par.height = MSS4_H;
    dec.open(&par).unwrap();

    let mut pos = 0usize;
    for (n, &size) in MSS4_SIZES.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(&data[pos..pos + size])))
            .unwrap();
        pos += size;
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (MSS4_W, MSS4_H), "frame {n} dims");
        assert_eq!(f.format, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P);
        let mut tight = Vec::new();
        for p in 0..3 {
            let plane = f.plane(p);
            let stride = f.linesize[p] as usize;
            assert!(stride >= MSS4_W as usize);
            let mut h = Fnv1a64::new();
            for y in 0..MSS4_H as usize {
                let row = &plane[y * stride..y * stride + MSS4_W as usize];
                h.update(row);
                if n == 0 {
                    tight.extend_from_slice(row);
                }
            }
            let want = u64::from_le_bytes(
                hashes[(n * 3 + p) * 8..(n * 3 + p) * 8 + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(h.finish(), want, "frame {n} plane {p} hash");
        }
        if n == 0 {
            assert_eq!(tight.len(), frame0.len());
            if tight != frame0[..] {
                let fd = tight
                    .iter()
                    .zip(frame0.iter())
                    .position(|(a, b)| a != b)
                    .unwrap();
                panic!(
                    "frame 0 first diff at {fd}: got {:02x?} want {:02x?}",
                    &tight[fd.saturating_sub(4)..(fd + 8).min(tight.len())],
                    &frame0[fd.saturating_sub(4)..(fd + 8).min(frame0.len())]
                );
            }
        }
    }
    assert_eq!(pos, data.len());
}

/// Truncated prefixes, mutations and random buffers must never panic.
#[test]
fn mss4_never_panics() {
    let data = include_bytes!("mss4/sample.pkts");
    let mut packets: Vec<&[u8]> = Vec::new();
    let mut pos = 0usize;
    for &size in &MSS4_SIZES {
        packets.push(&data[pos..pos + size]);
        pos += size;
    }
    let open = || {
        let mut dec = Mss4Decoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MTS2);
        par.width = MSS4_W;
        par.height = MSS4_H;
        dec.open(&par).unwrap();
        dec
    };
    let mut st: u32 = 0x9e37_79b9;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    for pkt in packets {
        for cut in [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            9,
            15,
            16,
            23,
            31,
            32,
            pkt.len() / 2,
            pkt.len() - 1,
        ] {
            if cut <= pkt.len() {
                let mut dec = open();
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
        for _ in 0..4 {
            let mut m = pkt.to_vec();
            let at = (rnd() as usize) % m.len();
            m[at] ^= (rnd() as u8) | 1;
            let mut dec = open();
            let _ = dec.send_packet(Some(&AVPacket::new(&m)));
            let _ = dec.receive_frame();
        }
    }
    for _ in 0..32 {
        let len = (rnd() as usize) % 4096;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rnd() as u8;
        }
        let mut dec = open();
        let _ = dec.send_packet(Some(&AVPacket::new(&buf)));
        let _ = dec.receive_frame();
    }
}

// ------------------------------------------------------------------- hap

#[allow(clippy::too_many_arguments)]
fn hap_case(
    name: &str,
    input: &[u8],
    reference: &[u8],
    w: i32,
    h: i32,
    fmt: i32,
    comp: i32,
    chunks: i32,
) {
    let mut f = AVFrame::new();
    f.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
    f.width = w;
    f.height = h;
    f.linesize[0] = w * 4;
    f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(input));

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HAP);
    par.width = w;
    par.height = h;
    par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;

    let mut enc = HapEncoder::new();
    enc.set_format(fmt).unwrap();
    enc.set_compressor(comp).unwrap();
    enc.set_chunk_count(chunks);
    enc.open(&par).unwrap();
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
fn hap1_none() {
    hap_case(
        "hap1_ts_64x48_none",
        include_bytes!("hapenc/hap1_ts_64x48_none.in"),
        include_bytes!("hapenc/hap1_ts_64x48_none.pkt"),
        64,
        48,
        HAP_FMT_RGBDXT1,
        HAP_COMP_NONE,
        1,
    );
}

#[test]
fn hap1_snappy() {
    hap_case(
        "hap1_ts_64x48_snappy",
        include_bytes!("hapenc/hap1_ts_64x48_snappy.in"),
        include_bytes!("hapenc/hap1_ts_64x48_snappy.pkt"),
        64,
        48,
        HAP_FMT_RGBDXT1,
        HAP_COMP_SNAPPY,
        1,
    );
}

#[test]
fn hap5_none() {
    hap_case(
        "hap5_ts_64x48_none",
        include_bytes!("hapenc/hap5_ts_64x48_none.in"),
        include_bytes!("hapenc/hap5_ts_64x48_none.pkt"),
        64,
        48,
        HAP_FMT_RGBADXT5,
        HAP_COMP_NONE,
        1,
    );
}

#[test]
fn hap5_snappy() {
    hap_case(
        "hap5_ts_64x48_snappy",
        include_bytes!("hapenc/hap5_ts_64x48_snappy.in"),
        include_bytes!("hapenc/hap5_ts_64x48_snappy.pkt"),
        64,
        48,
        HAP_FMT_RGBADXT5,
        HAP_COMP_SNAPPY,
        1,
    );
}

#[test]
fn hapy_none() {
    hap_case(
        "hapy_ts_64x48_none",
        include_bytes!("hapenc/hapy_ts_64x48_none.in"),
        include_bytes!("hapenc/hapy_ts_64x48_none.pkt"),
        64,
        48,
        HAP_FMT_YCOCGDXT5,
        HAP_COMP_NONE,
        1,
    );
}

#[test]
fn hapy_snappy() {
    hap_case(
        "hapy_ts_64x48_snappy",
        include_bytes!("hapenc/hapy_ts_64x48_snappy.in"),
        include_bytes!("hapenc/hapy_ts_64x48_snappy.pkt"),
        64,
        48,
        HAP_FMT_YCOCGDXT5,
        HAP_COMP_SNAPPY,
        1,
    );
}

#[test]
fn hap1_gradient_52x36_snappy() {
    hap_case(
        "hap1_grad_52x36_snappy",
        include_bytes!("hapenc/hap1_grad_52x36_snappy.in"),
        include_bytes!("hapenc/hap1_grad_52x36_snappy.pkt"),
        52,
        36,
        HAP_FMT_RGBDXT1,
        HAP_COMP_SNAPPY,
        1,
    );
}

#[test]
fn hap1_noise_chunks_raw() {
    hap_case(
        "hap1_noise_64x48_snappy",
        include_bytes!("hapenc/hap1_noise_64x48_snappy.in"),
        include_bytes!("hapenc/hap1_noise_64x48_snappy.pkt"),
        64,
        48,
        HAP_FMT_RGBDXT1,
        HAP_COMP_SNAPPY,
        1,
    );
}

#[test]
fn hap1_snappy_chunks4() {
    hap_case(
        "hap1_ts_64x48_chunks4",
        include_bytes!("hapenc/hap1_ts_64x48_chunks4.in"),
        include_bytes!("hapenc/hap1_ts_64x48_chunks4.pkt"),
        64,
        48,
        HAP_FMT_RGBDXT1,
        HAP_COMP_SNAPPY,
        4,
    );
}

#[test]
fn hap1_snappy_chunks16() {
    hap_case(
        "hap1_ts_64x48_chunks16",
        include_bytes!("hapenc/hap1_ts_64x48_chunks16.in"),
        include_bytes!("hapenc/hap1_ts_64x48_chunks16.pkt"),
        64,
        48,
        HAP_FMT_RGBDXT1,
        HAP_COMP_SNAPPY,
        16,
    );
}

/// Bad dimensions, wrong pixel formats and short planes must error or clamp,
/// never panic.
#[test]
fn hap_never_panics() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HAP);
    par.width = 63;
    par.height = 48;
    par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
    let mut enc = HapEncoder::new();
    assert!(enc.open(&par).is_err(), "width not multiple of 4");

    par.width = 64;
    par.height = 48;
    let mut enc = HapEncoder::new();
    enc.open(&par).unwrap();
    let mut f = AVFrame::new();
    f.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
    f.width = 64;
    f.height = 48;
    f.linesize[0] = 64 * 4;
    f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&[0u8; 37]));
    let _ = enc.send_frame(Some(&f));

    let mut f = AVFrame::new();
    f.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    f.width = 64;
    f.height = 48;
    f.linesize[0] = 64;
    f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&[0u8; 64 * 48]));
    let _ = enc.send_frame(Some(&f));

    let mut f = AVFrame::new();
    f.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
    f.width = 32;
    f.height = 32;
    f.linesize[0] = 32 * 4;
    f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&[0u8; 32 * 32 * 4]));
    let _ = enc.send_frame(Some(&f));
}

// ----------------------------------------------------------------- lzwenc

/// One TIFF-LZW strip: feed the rows one by one exactly like `tiffenc.c`
/// (`ff_lzw_encode` per row, `ff_lzw_encode_flush` at the strip end) and
/// compare the resulting bytes with the strip FFmpeg 9.1 wrote.
fn lzw_case(name: &str, raw: &[u8], want: &[u8], row: usize, height: usize) {
    let mut enc = LzwEncoder::new();
    enc.init(1 << 20, 12, LzwMode::Tiff, false);
    for y in 0..height {
        let n = enc.encode(&raw[y * row..(y + 1) * row]);
        assert!(n >= 0, "{name}: encode row {y} failed");
    }
    enc.flush();
    assert_eq!(enc.output().len(), want.len(), "{name}: strip size");
    if enc.output() != want {
        let fd = enc
            .output()
            .iter()
            .zip(want.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{name}: first diff at {fd}: got {:02x?} want {:02x?}",
            &enc.output()[fd.saturating_sub(4)..(fd + 8).min(enc.output().len())],
            &want[fd.saturating_sub(4)..(fd + 8).min(want.len())]
        );
    }
}

#[test]
fn lzwenc_tiff_rgb24() {
    lzw_case(
        "rgb24_33x17",
        include_bytes!("lzwenc/rgb24_33x17.raw"),
        include_bytes!("lzwenc/rgb24_33x17.lzw"),
        33 * 3,
        17,
    );
}

#[test]
fn lzwenc_tiff_gray8() {
    lzw_case(
        "gray8_31x9",
        include_bytes!("lzwenc/gray8_31x9.raw"),
        include_bytes!("lzwenc/gray8_31x9.lzw"),
        31,
        9,
    );
}

#[test]
fn lzwenc_tiff_rgba() {
    lzw_case(
        "rgba_29x13",
        include_bytes!("lzwenc/rgba_29x13.raw"),
        include_bytes!("lzwenc/rgba_29x13.lzw"),
        29 * 4,
        13,
    );
}

/// GIF flavour (LSB-first codes): the index rows decoded from an FFmpeg 9.1
/// GIF re-encode must reproduce that GIF'"'"'s LZW sub-block stream.
#[test]
fn lzwenc_gif_oracle() {
    let idx = include_bytes!("lzwenc/gif_37x21.idx");
    let want = include_bytes!("lzwenc/gif_37x21.lzw");
    let (w, h) = (37usize, 21usize);
    let mut enc = LzwEncoder::new();
    enc.init(1 << 20, 12, LzwMode::Gif, true);
    for y in 0..h {
        assert!(enc.encode(&idx[y * w..(y + 1) * w]) >= 0);
    }
    enc.flush();
    assert_eq!(enc.output().len(), want.len(), "gif lzw size");
    assert_eq!(enc.output(), want, "gif lzw bytes");
}

/// The C output-buffer guard returns -1 instead of writing past the end.
#[test]
fn lzwenc_small_buffer_rejected() {
    let mut enc = LzwEncoder::new();
    enc.init(4, 12, LzwMode::Tiff, false);
    assert_eq!(enc.encode(&[1u8; 100]), -1);
}
