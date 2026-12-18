//! Batch 12 oracle tests: CCITT fax (Group 3 1-D and Group 4) TIFF strips,
//! port of `libavcodec/faxcompr.c` wired into the TIFF decoder.
//!
//! Fixtures live under `tests/faxcompr/`: the FATE `CCITT_fax` samples
//! (`G4.TIF`, `G4S.TIF`, `G31D.TIF`, `G31DS.TIF`, 2464x3248, multi-strip and
//! single-strip variants) and the reference decoded by system FFmpeg 9.1
//! with `-cpuflags 0 -threads 1` to `rawvideo` `monob` (tight rows of
//! `ceil(2464/8) = 308` bytes, 3248 rows). All four samples decode to the
//! same image, so one reference file is shared. Every row is asserted
//! byte-exact, and truncated/mutated samples must never panic.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MAGICYUV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Encoder;
use rustmpeg_codecs_image::magicyuvenc::MagicYuvEncoder;
use rustmpeg_codecs_image::proresenc_anatoliy::ProresEncoder;
use rustmpeg_codecs_image::tiff::decode_tiff;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame};

fn read_fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

const WIDTH: usize = 2464;
const HEIGHT: usize = 3248;
const ROW_BYTES: usize = (WIDTH + 7) / 8;

fn check_fax(name: &str, tif: &[u8], reference: &[u8]) {
    let frame = decode_tiff(tif).unwrap_or_else(|e| panic!("{name}: decode error {e}"));
    assert_eq!((frame.width, frame.height), (WIDTH as i32, HEIGHT as i32));
    assert_eq!(
        reference.len(),
        ROW_BYTES * HEIGHT,
        "{name}: reference size"
    );
    let stride = frame.linesize[0].max(0) as usize;
    let plane = frame.plane(0);
    assert!(stride >= ROW_BYTES, "{name}: stride {stride}");
    let mut bad_rows = 0usize;
    let mut first_bad = None;
    for y in 0..HEIGHT {
        let got = &plane[y * stride..y * stride + ROW_BYTES];
        let want = &reference[y * ROW_BYTES..(y + 1) * ROW_BYTES];
        if got != want {
            bad_rows += 1;
            if first_bad.is_none() {
                let col = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
                first_bad = Some((y, col, got[col], want[col]));
            }
        }
    }
    assert_eq!(
        bad_rows, 0,
        "{name}: {bad_rows} bad rows, first at {:?}",
        first_bad
    );
}

fn reference() -> &'static [u8] {
    include_bytes!("faxcompr/reference.monob.raw")
}

#[test]
fn ccitt_g4_pixel_exact() {
    check_fax("G4", include_bytes!("faxcompr/G4.TIF"), reference());
}

#[test]
fn ccitt_g4_single_strip_pixel_exact() {
    check_fax("G4S", include_bytes!("faxcompr/G4S.TIF"), reference());
}

#[test]
fn ccitt_g3_1d_pixel_exact() {
    check_fax("G31D", include_bytes!("faxcompr/G31D.TIF"), reference());
}

#[test]
fn ccitt_g3_1d_single_strip_pixel_exact() {
    check_fax("G31DS", include_bytes!("faxcompr/G31DS.TIF"), reference());
}

/// Truncated prefixes, single-byte mutations and random buffers must
/// never panic, whatever the TIFF/fax decoder returns.
#[test]
fn ccitt_never_panics() {
    let samples: [&[u8]; 4] = [
        include_bytes!("faxcompr/G4.TIF"),
        include_bytes!("faxcompr/G4S.TIF"),
        include_bytes!("faxcompr/G31D.TIF"),
        include_bytes!("faxcompr/G31DS.TIF"),
    ];
    for s in samples {
        for cut in [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            15,
            16,
            32,
            64,
            128,
            s.len() / 4,
            s.len() / 2,
            s.len() - 1,
        ] {
            if cut <= s.len() {
                let _ = decode_tiff(&s[..cut]);
            }
        }
    }
    let mut st: u32 = 0x1234_5678;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    for _ in 0..64 {
        let len = (rnd() as usize) % 2048;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rnd() as u8;
        }
        let _ = decode_tiff(&buf);
    }
    for s in samples {
        for _ in 0..8 {
            let mut m = s.to_vec();
            let pos = (rnd() as usize) % m.len();
            m[pos] ^= (rnd() as u8) | 1;
            let _ = decode_tiff(&m);
        }
    }
}

// --------------------------------------------------------------- magicyuv

fn magy_plane_layout(fmt: i32, w: usize, h: usize) -> Vec<(usize, usize)> {
    let cw = (w + 1) / 2;
    let ch = (h + 1) / 2;
    if fmt == AV_PIX_FMT_YUV420P {
        vec![(w, h), (cw, ch), (cw, ch)]
    } else if fmt == AV_PIX_FMT_YUV422P {
        vec![(w, h), (cw, h), (cw, h)]
    } else if fmt == AV_PIX_FMT_YUV444P {
        vec![(w, h); 3]
    } else if fmt == AV_PIX_FMT_GRAY8 {
        vec![(w, h)]
    } else if fmt == AV_PIX_FMT_GBRP {
        vec![(w, h); 3]
    } else if fmt == AV_PIX_FMT_YUVA444P {
        vec![(w, h); 4]
    } else {
        panic!("unexpected pix fmt {fmt}")
    }
}

fn magy_case(name: &str, w: i32, h: i32, fmt: i32, pred: i32, slices: i32) {
    magy_case_ext(name, w, h, fmt, pred, slices, 1);
}

#[allow(clippy::too_many_arguments)]
fn magy_case_ext(name: &str, w: i32, h: i32, fmt: i32, pred: i32, slices: i32, threads: i32) {
    let input = read_fixture("magicyuv_enc", &format!("{name}.in"));
    let reference = read_fixture("magicyuv_enc", &format!("{name}.pkt"));
    let layout = magy_plane_layout(fmt, w as usize, h as usize);
    let mut f = AVFrame::new();
    f.format = fmt;
    f.width = w;
    f.height = h;
    let mut pos = 0usize;
    for (p, (row, rows)) in layout.iter().enumerate() {
        let len = row * rows;
        f.linesize[p] = *row as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&input[pos..pos + len]));
        pos += len;
    }
    assert_eq!(pos, input.len(), "{name}: input layout");

    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MAGICYUV,
    );
    par.width = w;
    par.height = h;
    par.format = fmt;

    let mut enc = MagicYuvEncoder::new();
    enc.set_pred(pred).unwrap();
    if slices > 0 {
        enc.set_slices(slices);
    }
    enc.set_thread_count(threads);
    enc.open(&par).unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(pkt.data(), &reference[..], "{name}: packet bytes");

    // Extradata: 32 bytes, `MAGY` + version 7 + format + max Huffman
    // length 12 + dimensions (magy_encode_init).
    let ex = enc.extradata();
    assert_eq!(ex.len(), 32, "{name}: extradata size");
    assert_eq!(&ex[0..4], b"MAGY");
    assert_eq!(&ex[8..12], &[7, ex[9], 12, 0]);
    assert_eq!(u32::from_le_bytes(ex[16..20].try_into().unwrap()), w as u32);
    assert_eq!(u32::from_le_bytes(ex[20..24].try_into().unwrap()), h as u32);
}

#[test]
fn magicyuv_yuv420p_left() {
    magy_case("y420_left", 64, 48, AV_PIX_FMT_YUV420P, 1, 0);
}

#[test]
fn magicyuv_yuv444p_gradient() {
    magy_case("y444_grad", 64, 48, AV_PIX_FMT_YUV444P, 2, 0);
}

#[test]
fn magicyuv_yuv422p_median() {
    magy_case("y422_median", 64, 48, AV_PIX_FMT_YUV422P, 3, 0);
}

#[test]
fn magicyuv_gray_left_two_slices() {
    magy_case("gray_left_s2", 64, 48, AV_PIX_FMT_GRAY8, 1, 2);
}

#[test]
fn magicyuv_gbrp_median_correlated() {
    magy_case("gbrp_median", 64, 48, AV_PIX_FMT_GBRP, 3, 0);
}

#[test]
fn magicyuv_yuva444p_left_three_slices() {
    magy_case("yuva444_left_s3", 64, 48, AV_PIX_FMT_YUVA444P, 1, 3);
}

#[test]
fn magicyuv_slice_threads() {
    // FATE runs the encoder with `-threads 7 -thread_type slice`; the
    // slice count is derived from avctx->thread_count.
    magy_case_ext(
        "y420_threads7",
        64,
        48,
        AV_PIX_FMT_YUV420P,
        1,
        0,
        7,
    );
}

#[test]
fn magicyuv_odd_dimensions() {
    magy_case("odd_51x37_y444", 51, 37, AV_PIX_FMT_YUV444P, 1, 0);
    magy_case("odd_53x39_y420_median", 53, 39, AV_PIX_FMT_YUV420P, 3, 0);
}

#[test]
fn magicyuv_honors_linesize_padding() {
    // Same frame with a wider stride and garbage padding must encode the
    // same packet.
    let name = "y444_grad";
    let input = read_fixture("magicyuv_enc", &format!("{name}.in"));
    let reference = read_fixture("magicyuv_enc", &format!("{name}.pkt"));
    let (w, h) = (64usize, 48usize);
    let padded = 96usize;
    let mut buf = vec![0xA5u8; padded * h * 3];
    for p in 0..3 {
        for y in 0..h {
            let src = p * w * h + y * w;
            let dst = p * padded * h + y * padded;
            buf[dst..dst + w].copy_from_slice(&input[src..src + w]);
        }
    }
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV444P;
    f.width = w as i32;
    f.height = h as i32;
    for p in 0..3 {
        f.linesize[p] = padded as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(
            &buf[p * padded * h..(p + 1) * padded * h],
        ));
    }
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MAGICYUV,
    );
    par.width = w as i32;
    par.height = h as i32;
    par.format = AV_PIX_FMT_YUV444P;
    let mut enc = MagicYuvEncoder::new();
    enc.set_pred(2).unwrap();
    enc.open(&par).unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(pkt.data(), &reference[..]);
}

#[test]
fn magicyuv_rejects_unknown_format() {
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MAGICYUV,
    );
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_RGB24;
    let mut enc = MagicYuvEncoder::new();
    assert!(enc.open(&par).is_err());
}

// ----------------------------------------------------------------- prores

const AV_PIX_FMT_YUVA444P10LE: i32 = 91;

fn prores_plane_layout(fmt: i32, w: usize, h: usize) -> Vec<(usize, usize)> {
    let cw = (w + 1) / 2;
    if fmt == AV_PIX_FMT_YUV422P10LE {
        vec![(w * 2, h), (cw * 2, h), (cw * 2, h)]
    } else if fmt == AV_PIX_FMT_YUV444P10LE {
        vec![(w * 2, h); 3]
    } else if fmt == AV_PIX_FMT_YUVA444P10LE {
        vec![(w * 2, h); 4]
    } else {
        panic!("unexpected pix fmt {fmt}")
    }
}

#[allow(clippy::too_many_arguments)]
fn prores_case(name: &str, w: i32, h: i32, fmt: i32, profile: i32, interlaced: bool) {
    let input = read_fixture("prores_enc", &format!("{name}.in"));
    let reference = read_fixture("prores_enc", &format!("{name}.pkt"));
    let layout = prores_plane_layout(fmt, w as usize, h as usize);
    let mut f = AVFrame::new();
    f.format = fmt;
    f.width = w;
    f.height = h;
    let mut pos = 0usize;
    for (p, (row, rows)) in layout.iter().enumerate() {
        let len = row * rows;
        f.linesize[p] = *row as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&input[pos..pos + len]));
        pos += len;
    }
    assert_eq!(pos, input.len(), "{name}: input layout");

    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES,
    );
    par.width = w;
    par.height = h;
    par.format = fmt;
    par.profile = profile;

    let mut enc = ProresEncoder::new();
    enc.set_interlaced(interlaced);
    enc.open(&par).unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    pkt_diff(name, pkt.data(), &reference);
}

fn pkt_diff(name: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{name}: packet size");
    if got != want {
        let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
        panic!(
            "{name}: first diff at {i}: got {:02x?} want {:02x?}",
            &got[i.saturating_sub(4)..(i + 8).min(got.len())],
            &want[i.saturating_sub(4)..(i + 8).min(want.len())]
        );
    }
}

#[test]
fn prores_yuv422p10_standard() {
    prores_case("y422_std", 64, 48, AV_PIX_FMT_YUV422P10LE, 2, false);
}

#[test]
fn prores_yuv422p10_hq() {
    prores_case("y422_hq", 64, 48, AV_PIX_FMT_YUV422P10LE, 3, false);
}

#[test]
fn prores_yuv422p10_proxy() {
    prores_case("y422_proxy", 64, 48, AV_PIX_FMT_YUV422P10LE, 0, false);
}

#[test]
fn prores_yuv422p10_lt() {
    prores_case("y422_lt", 64, 48, AV_PIX_FMT_YUV422P10LE, 1, false);
}

#[test]
fn prores_yuv444p10_4444() {
    prores_case("y444_4444", 64, 48, AV_PIX_FMT_YUV444P10LE, 4, false);
}

#[test]
fn prores_yuv444p10_xq() {
    prores_case("y444_xq", 64, 48, AV_PIX_FMT_YUV444P10LE, 5, false);
}

#[test]
fn prores_yuva444p10_4444_alpha() {
    prores_case("y444a_4444", 64, 48, AV_PIX_FMT_YUVA444P10LE, 4, false);
}

#[test]
fn prores_odd_dimensions_unsafe_slices() {
    prores_case("odd_50x34_std", 50, 34, AV_PIX_FMT_YUV422P10LE, 2, false);
}

#[test]
fn prores_interlaced() {
    prores_case(
        "interlaced_422_std",
        64,
        48,
        AV_PIX_FMT_YUV422P10LE,
        2,
        true,
    );
}

#[test]
fn prores_rejects_odd_width() {
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES,
    );
    par.width = 63;
    par.height = 48;
    par.format = AV_PIX_FMT_YUV422P10LE;
    let mut enc = ProresEncoder::new();
    assert!(enc.open(&par).is_err());
}
