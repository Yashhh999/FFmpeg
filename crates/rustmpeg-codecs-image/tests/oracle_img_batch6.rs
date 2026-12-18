//! Oracle differential tests for the wave-87 image batch (oracle_img_batch6):
//! Kodak Photo CD, IFF/ILBM and QuickTime RLE.
//!
//! Samples are crafted deterministically and the reference outputs were
//! produced with system FFmpeg 9.1 (`-cpuflags 0`) by decoding each sample to
//! its native pixel format and writing rawvideo:
//! * `tests/photocd/*.pcd` + `*.yuv420p.raw` (thumbnail, base/4 and the
//!   Huffman-coded high resolution via `-lowres 1`)
//! * `tests/iff/*.extra` (IFF header-derived extradata) + `*.pkt` + `*.raw`
//!   for ILBM 1/4/8bpp raw and Byterun1, HAM6, EHB, masking, PBM, RGB8,
//!   RGBN, DEEP and a two-frame ANIM
//! * `tests/qtrle/*.pkt` + `*.frames.raw` decoded from qtrle MOV files
//!   (rgb24/argb/rgb555be/gray) plus crafted 1/2/4/8bpp MOV samples and the
//!   encoder golden packets (`qtrleenc` fed with `src_*.raw`)
//!
//! Every codec additionally gets never-panic tests on truncated packets
//! and on random junk.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_util::{AVFrame, AVPacket};

fn read_fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn open_par<D: Decoder>(dec: &mut D, id: i32, w: i32, h: i32) {
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        id,
    );
    par.width = w;
    par.height = h;
    dec.open(&par).unwrap();
}

/// Packed plane rows (`width_bytes` per row, `height` rows), as the
/// rawvideo muxer writes them.
fn plane_bytes(f: &AVFrame, plane: usize, width_bytes: usize, height: usize) -> Vec<u8> {
    let ls = f.linesize[plane].max(0) as usize;
    let p = f.plane(plane);
    let mut out = Vec::with_capacity(width_bytes * height);
    for y in 0..height {
        let start = y * ls;
        let end = start + width_bytes;
        let row = p
            .get(start..end)
            .unwrap_or_else(|| panic!("plane {plane} row {y}: need {end} have {}", p.len()));
        out.extend_from_slice(row);
    }
    out
}

/// All planes of a 4:2:0 frame in rawvideo order.
fn yuv420p_bytes(f: &AVFrame) -> Vec<u8> {
    let w = f.width as usize;
    let h = f.height as usize;
    let mut out = plane_bytes(f, 0, w, h);
    out.extend_from_slice(&plane_bytes(f, 1, w / 2, h / 2));
    out.extend_from_slice(&plane_bytes(f, 2, w / 2, h / 2));
    out
}

fn first_diff(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: size got={} want={}",
        got.len(),
        want.len()
    );
    if got != want {
        let fd = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
        panic!(
            "{what}: first mismatch at {fd}: got {:02x?} want {:02x?}",
            &got[fd.saturating_sub(4)..(fd + 8).min(got.len())],
            &want[fd.saturating_sub(4)..(fd + 8).min(want.len())]
        );
    }
}

// ------------------------------------------------------------------ photocd

fn decode_photocd(name: &str, lowres: i32) -> AVFrame {
    let data = read_fixture("photocd", name);
    let mut dec = rustmpeg_codecs_image::PhotocdDecoder::new();
    dec.set_lowres(lowres);
    open_par(&mut dec, rustmpeg_codec_core::codec_id::AV_CODEC_ID_PHOTOCD, 0, 0);
    dec.send_packet(Some(&AVPacket::new(&data))).unwrap();
    dec.receive_frame().unwrap()
}

#[test]
fn photocd_pixel_exact() {
    for (pcd, raw, lowres, dims) in [
        ("thumb.pcd", "thumb.yuv420p.raw", 0, (192, 128)),
        ("res2.pcd", "res2.yuv420p.raw", 0, (768, 512)),
        ("res3.pcd", "res3.yuv420p.raw", 1, (1536, 1024)),
    ] {
        let f = decode_photocd(pcd, lowres);
        assert_eq!(f.format, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P, "{pcd}: pix fmt");
        assert_eq!((f.width, f.height), dims, "{pcd}: dims");
        let want = read_fixture("photocd", raw);
        first_diff(pcd, &yuv420p_bytes(&f), &want);
    }
}

#[test]
fn photocd_truncated_never_panics() {
    for name in ["thumb.pcd", "res2.pcd", "res3.pcd"] {
        let data = read_fixture("photocd", name);
        for cut in [
            0usize,
            1,
            7,
            8,
            0x48,
            0x800,
            8191,
            8192,
            10240,
            196608,
            196608 + 1000,
            data.len() / 2,
            data.len() - 1,
        ] {
            let cut = cut.min(data.len());
            for lowres in [0, 1, 4] {
                let mut dec = rustmpeg_codecs_image::PhotocdDecoder::new();
                dec.set_lowres(lowres);
                open_par(
                    &mut dec,
                    rustmpeg_codec_core::codec_id::AV_CODEC_ID_PHOTOCD,
                    0,
                    0,
                );
                let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    for junk in [
        vec![0u8; 9000],
        vec![0xFFu8; 300000],
        {
            let mut v = vec![0u8; 786432];
            v[0x800..0x807].copy_from_slice(b"PCD_IPI");
            v
        },
    ] {
        let mut dec = rustmpeg_codecs_image::PhotocdDecoder::new();
        open_par(
            &mut dec,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_PHOTOCD,
            0,
            0,
        );
        let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
        let _ = dec.receive_frame();
    }
}

// -------------------------------------------------------------------- qtrle

const QW: usize = 48;
const QH: usize = 32;
/// `AV_PIX_FMT_RGB555BE` (only the LE twin is exported by pixfmt).
const AV_PIX_FMT_RGB555BE: i32 = 38;

fn open_qtrle_dec(dec: &mut rustmpeg_codecs_image::QtrleDecoder, bpc: i32) {
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_QTRLE,
    );
    par.width = QW as i32;
    par.height = QH as i32;
    par.bits_per_coded_sample = bpc;
    dec.open(&par).unwrap();
}

fn qtrle_dec_case(pf: &str, bpc: i32, fmt: i32, bpp: usize, palette: bool) {
    use rustmpeg_util::pixfmt::*;
    let mut dec = rustmpeg_codecs_image::QtrleDecoder::new();
    open_qtrle_dec(&mut dec, bpc);
    let raw = read_fixture("qtrle", &format!("{pf}.frames.raw"));
    let pal = read_fixture("qtrle", "gray.palette");
    let frame_size = QW * QH * bpp + if palette { 1024 } else { 0 };
    assert_eq!(raw.len(), frame_size * 4, "{pf}: reference size");
    for i in 0..4 {
        let data = read_fixture("qtrle", &format!("{pf}_{i}.pkt"));
        let mut pkt = AVPacket::new(&data);
        if palette {
            // The MOV demuxer attaches the 'clut' as AV_PKT_DATA_PALETTE.
            pkt.side_data.push((0, pal.clone()));
        }
        dec.send_packet(Some(&pkt))
            .unwrap_or_else(|e| panic!("{pf} pkt {i}: send failed {e}"));
        let f = dec.receive_frame().expect("frame");
        assert_eq!(f.format, fmt, "{pf} frame {i}: pix fmt");
        let _ = AV_PIX_FMT_PAL8;
        let mut got = plane_bytes(&f, 0, QW * bpp, QH);
        if palette {
            got.extend_from_slice(&f.plane(1)[..1024]);
        }
        first_diff(
            &format!("qtrle {pf} frame {i}"),
            &got,
            &raw[i * frame_size..(i + 1) * frame_size],
        );
    }
}

#[test]
fn qtrle_decoder_pixel_exact() {
    use rustmpeg_util::pixfmt::*;
    qtrle_dec_case("rgb24", 24, AV_PIX_FMT_RGB24, 3, false);
    qtrle_dec_case("argb", 32, AV_PIX_FMT_ARGB, 4, false);
    qtrle_dec_case("rgb555be", 16, AV_PIX_FMT_RGB555LE, 2, false);
    qtrle_dec_case("gray", 8, AV_PIX_FMT_PAL8, 1, true);
}

fn qtrle_enc_case(pf: &str, fmt: i32, bpp: usize) {
    use rustmpeg_util::AVBuffer;
    let src = read_fixture("qtrle", &format!("src_{pf}.raw"));
    let mut enc = rustmpeg_codecs_image::QtrleEncoder::new();
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_QTRLE,
    );
    par.width = QW as i32;
    par.height = QH as i32;
    par.format = fmt;
    enc.open(&par).unwrap();
    let frame_bytes = QW * QH * bpp;
    assert_eq!(src.len() % frame_bytes, 0);
    for i in 0..src.len() / frame_bytes {
        let mut f = AVFrame::new();
        f.width = QW as i32;
        f.height = QH as i32;
        f.format = fmt;
        f.linesize[0] = (QW * bpp) as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(
            &src[i * frame_bytes..(i + 1) * frame_bytes],
        ));
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        let want = read_fixture("qtrle", &format!("{pf}_{i}.pkt"));
        first_diff(&format!("qtrle enc {pf} pkt {i}"), pkt.data(), &want);
    }
}

fn qtrle_pal_case(bpp: i32) {
    use rustmpeg_util::pixfmt::*;
    let raw = read_fixture("qtrle", &format!("crafted_{bpp}bpp.raw"));
    // Palette the MOV demuxer derives from the patched stsd depth
    // (ff_get_qtpalette default tables / greyscale ramp).
    let pal = read_fixture("qtrle", &format!("crafted_{bpp}bpp.palette"));
    let mut dec = rustmpeg_codecs_image::QtrleDecoder::new();
    open_qtrle_dec(&mut dec, bpp);
    let frame_size = QW * QH + 1024;
    assert_eq!(raw.len(), frame_size * 4);
    for i in 0..4 {
        let data = read_fixture("qtrle", &format!("crafted_{bpp}bpp_{i}.pkt"));
        let mut pkt = AVPacket::new(&data);
        pkt.side_data.push((0, pal.clone()));
        dec.send_packet(Some(&pkt))
            .unwrap_or_else(|e| panic!("crafted {bpp}bpp pkt {i}: send failed {e}"));
        let f = dec.receive_frame().expect("frame");
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "crafted {bpp}bpp frame {i}: pix fmt");
        let mut got = plane_bytes(&f, 0, QW, QH);
        got.extend_from_slice(&f.plane(1)[..1024]);
        first_diff(
            &format!("qtrle crafted {bpp}bpp frame {i}"),
            &got,
            &raw[i * frame_size..(i + 1) * frame_size],
        );
    }
}

#[test]
fn qtrle_decoder_pal8_modes_pixel_exact() {
    // Crafted MOV samples (patched stsd depth + packets) covering the
    // 1/2/4/8 bpp modes, including the upstream pixel_ptr CHECK aborts.
    for bpp in [1, 2, 4, 8] {
        qtrle_pal_case(bpp);
    }
}

#[test]
fn qtrle_encoder_byte_identical() {
    use rustmpeg_util::pixfmt::*;
    qtrle_enc_case("rgb24", AV_PIX_FMT_RGB24, 3);
    qtrle_enc_case("argb", AV_PIX_FMT_ARGB, 4);
    qtrle_enc_case("rgb555be", AV_PIX_FMT_RGB555BE, 2);
    qtrle_enc_case("gray", AV_PIX_FMT_GRAY8, 1);
}

#[test]
fn qtrle_truncated_never_panics() {
    for (pf, bpc) in [("rgb24", 24), ("argb", 32), ("rgb555be", 16), ("gray", 8)] {
        for i in 0..4 {
            let data = read_fixture("qtrle", &format!("{pf}_{i}.pkt"));
            for cut in [0usize, 1, 2, 4, 7, 8, 9, 14, 15, 64, 200, data.len() / 2, data.len() - 1] {
                let cut = cut.min(data.len());
                let mut dec = rustmpeg_codecs_image::QtrleDecoder::new();
                open_qtrle_dec(&mut dec, bpc);
                let _ = dec.send_packet(Some(&AVPacket::new(&data[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    for bpc in [1, 2, 4, 8, 16, 24, 32, 33, 34, 36, 40] {
        for junk in [vec![0u8; 64], vec![0xFFu8; 300], vec![0x55u8; 1000]] {
            let mut dec = rustmpeg_codecs_image::QtrleDecoder::new();
            open_qtrle_dec(&mut dec, bpc);
            let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
            let _ = dec.receive_frame();
        }
    }
}

// ----------------------------------------------------------------------- iff

const AV_CODEC_ID_IFF_ILBM: i32 = rustmpeg_codec_core::codec_id::AV_CODEC_ID_IFF_ILBM;

fn iff_case(name: &str, tag: &[u8; 4], w: i32, h: i32, bpc: i32, fmt: i32, bpp: usize) {
    let extra = read_fixture("iff", &format!("{name}.extra"));
    let pkt = read_fixture("iff", &format!("{name}.pkt"));
    let raw = read_fixture("iff", &format!("{name}.raw"));
    let mut dec = rustmpeg_codecs_image::IffDecoder::new();
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_IFF_ILBM,
    );
    par.width = w;
    par.height = h;
    par.bits_per_coded_sample = bpc;
    par.codec_tag = u32::from_le_bytes(*tag);
    par.format = fmt;
    par.extradata = extra;
    dec.open(&par).unwrap_or_else(|e| panic!("{name}: open failed {e}"));
    dec.send_packet(Some(&AVPacket::new(&pkt)))
        .unwrap_or_else(|e| panic!("{name}: send failed {e}"));
    let f = dec.receive_frame().unwrap_or_else(|e| panic!("{name}: no frame {e}"));

    let mut got = plane_bytes(&f, 0, w as usize * bpp, h as usize);
    if f.format == rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8 {
        got.extend_from_slice(&f.plane(1)[..1024]);
    }
    first_diff(name, &got, &raw);
}

#[test]
fn iff_decoder_pixel_exact() {
    // (name, FORM tag, width, height, bits_per_coded_sample, codecpar format hint, bytes/pixel)
    iff_case("ilbm8_raw", b"ILBM", 37, 23, 8, -1, 1);
    iff_case("ilbm8_rle", b"ILBM", 64, 32, 8, -1, 1);
    iff_case("ilbm4_rle", b"ILBM", 64, 32, 4, -1, 1);
    iff_case("ilbm1_raw", b"ILBM", 37, 23, 1, -1, 1);
    iff_case("ham6_raw", b"ILBM", 64, 32, 24, -1, 4);
    iff_case("ehb8_raw", b"ILBM", 37, 23, 8, -1, 1);
    iff_case("mask8_raw", b"ILBM", 37, 23, 8, -1, 4);
    iff_case("pbm8_raw", b"PBM ", 37, 23, 8, -1, 1);
    iff_case("rgb8_rle", b"RGB8", 37, 23, 24, -1, 4);
    iff_case("rgbn_rle", b"RGBN", 37, 23, 16, -1, 2);
    iff_case("deep_rle", b"DEEP", 37, 23, 32, 26, 4);
}

#[test]
fn iff_anim_two_frames_pixel_exact() {
    // Two-frame ANIM (compression 0): frame 1 is a nested FORM ILBM with
    // BMHD/CMAP/BODY, frame 2 an ANHD/DLTA packet.
    let extra = read_fixture("iff", "anim2.extra");
    let raw = read_fixture("iff", "anim2.raw");
    let mut dec = rustmpeg_codecs_image::IffDecoder::new();
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_IFF_ILBM,
    );
    par.width = 64;
    par.height = 32;
    par.bits_per_coded_sample = 8;
    par.codec_tag = u32::from_le_bytes(*b"ANIM");
    par.extradata = extra;
    dec.open(&par).unwrap();
    let frame_size = 64 * 32 + 1024;
    for i in 0..2 {
        let pkt = read_fixture("iff", &format!("anim2_{i}.pkt"));
        dec.send_packet(Some(&AVPacket::new(&pkt)))
            .unwrap_or_else(|e| panic!("anim2 pkt {i}: send failed {e}"));
        let f = dec.receive_frame().expect("frame");
        let mut got = plane_bytes(&f, 0, 64, 32);
        got.extend_from_slice(&f.plane(1)[..1024]);
        first_diff(
            &format!("iff anim2 frame {i}"),
            &got,
            &raw[i * frame_size..(i + 1) * frame_size],
        );
    }
}

#[test]
fn iff_truncated_never_panics() {
    let cases: [(&str, &[u8; 4], i32, i32, i32); 11] = [
        ("ilbm8_raw", b"ILBM", 37, 23, 8),
        ("ilbm8_rle", b"ILBM", 64, 32, 8),
        ("ilbm4_rle", b"ILBM", 64, 32, 4),
        ("ilbm1_raw", b"ILBM", 37, 23, 1),
        ("ham6_raw", b"ILBM", 64, 32, 24),
        ("ehb8_raw", b"ILBM", 37, 23, 8),
        ("mask8_raw", b"ILBM", 37, 23, 8),
        ("pbm8_raw", b"PBM ", 37, 23, 8),
        ("rgb8_rle", b"RGB8", 37, 23, 24),
        ("rgbn_rle", b"RGBN", 37, 23, 16),
        ("deep_rle", b"DEEP", 37, 23, 32),
    ];
    for (name, tag, w, h, bpc) in cases {
        let extra = read_fixture("iff", &format!("{name}.extra"));
        let pkt = read_fixture("iff", &format!("{name}.pkt"));
        for cut in [
            0usize,
            1,
            2,
            7,
            8,
            16,
            40,
            64,
            pkt.len() / 3,
            pkt.len() / 2,
            pkt.len() - 1,
        ] {
            let cut = cut.min(pkt.len());
            let mut dec = rustmpeg_codecs_image::IffDecoder::new();
            let mut par = AVCodecParameters::new(
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_IFF_ILBM,
            );
            par.width = w;
            par.height = h;
            par.bits_per_coded_sample = bpc;
            par.codec_tag = u32::from_le_bytes(*tag);
            par.extradata = extra.clone();
            if dec.open(&par).is_ok() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    // Junk extradata and junk packets across tags.
    for tag in [b"ILBM", b"ANIM", b"ACBM", b"PBM ", b"RGB8", b"RGBN", b"DEEP"] {
        for extra in [
            vec![0u8; 0],
            vec![0u8; 1],
            vec![0xFFu8; 41],
            vec![0u8; 41],
            {
                let mut v = vec![0u8; 41];
                v[0] = 0;
                v[1] = 41;
                v[2] = 0; // compression
                v[3] = 8; // bpp
                v
            },
        ] {
            let mut dec = rustmpeg_codecs_image::IffDecoder::new();
            let mut par = AVCodecParameters::new(
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
                AV_CODEC_ID_IFF_ILBM,
            );
            par.width = 32;
            par.height = 16;
            par.bits_per_coded_sample = 8;
            par.codec_tag = u32::from_le_bytes(*tag);
            par.extradata = extra;
            if dec.open(&par).is_ok() {
                for junk in [vec![0u8; 64], vec![0xFFu8; 300], vec![0x80u8; 500]] {
                    let _ = dec.send_packet(Some(&AVPacket::new(&junk)));
                    let _ = dec.receive_frame();
                }
            }
        }
    }
}


