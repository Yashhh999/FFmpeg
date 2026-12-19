//! Batch 20 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; the expected values were produced by
//! FFmpeg 9.1 on the dev host (`-cpuflags 0` where a decoder is involved) and
//! no ffmpeg binary is needed at test time.
//!
//! Delivered:
//! * `jpeg2000htdec.c` - HTJ2K block decoder (Rec. ITU-T T.814). The sample is
//!   the ITU-T T.803 conformance codestream
//!   `jpeg2000/itu-iso/htj2k_bsets_profile0/ds0_ht_01_b11.j2k` from the FATE
//!   suite; the reference pixels are FFmpeg 9.1's native `jpeg2000` decoder
//!   output (`-cpuflags 0`, gray 128x128).
//! * `j2kenc.c` - JPEG 2000 encoder. Every expected packet is FFmpeg 9.1's
//!   native `jpeg2000` encoder output for the embedded input (`-cpuflags 0`);
//!   the packets must be byte-identical.
//! * `mjpegenc_common.c` - MJPEG/LJPEG shared encoder parts. The expected
//!   data are the SOI..SOS header segments of real FFmpeg 9.1 MJPEG encodes
//!   (`-cpuflags 0`), byte-identical, plus a re-stuffing round-trip of each
//!   oracle entropy segment through `ff_mjpeg_escape_FF`.
//!
//! Evaluated and skipped: the profile-1 HT sample `ds0_ht_01_b12.j2k` -
//! FFmpeg 9.1 itself fails to decode it ("Invalid argument"), so there is no
//! oracle; `prores_raw.c` - the FATE suite has no ProRes RAW samples and
//! FFmpeg has no ProRes RAW encoder, so no sample can be produced here.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder};
use rustmpeg_codecs_image::jpeg2000::Jpeg2000Decoder;
use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codecs_image::mjpegenc_common::*;
use rustmpeg_codecs_image::{J2kEncOptions, J2kEncoder};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P};

// Not exported by rustmpeg-util yet (values from pixdesc_data).
const AV_PIX_FMT_YUVJ420P: i32 = 12;
const AV_PIX_FMT_YUVJ422P: i32 = 13;
const AV_PIX_FMT_YUVJ444P: i32 = 14;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket};

// ------------------------------------------------------------------ helpers

fn decode_j2k(jp2: &[u8]) -> Result<AVFrame, i32> {
    let mut dec = Jpeg2000Decoder::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000);
    dec.open(&par)?;
    dec.send_packet(Some(&AVPacket::new(jp2)))?;
    dec.receive_frame()
}

fn make_frame(
    width: i32,
    height: i32,
    fmt: i32,
    planes: &[&[u8]],
    linesizes: &[i32],
    quality: i32,
) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.width = width;
    frame.height = height;
    frame.format = fmt;
    frame.quality = quality;
    for (i, p) in planes.iter().enumerate() {
        frame.buf[i] = Some(AVBuffer::from_bytes(p));
        frame.linesize[i] = linesizes.get(i).copied().unwrap_or(width);
    }
    frame
}

fn assert_bytes_equal(out: &[u8], expected: &[u8], what: &str) {
    assert_eq!(out.len(), expected.len(), "{what}: size");
    let mut mism = 0usize;
    for (i, (&a, &b)) in out.iter().zip(expected.iter()).enumerate() {
        if a != b {
            if mism < 10 {
                eprintln!("{what}: mismatch at {i}: got {a:02X} want {b:02X}");
            }
            mism += 1;
        }
    }
    assert_eq!(mism, 0, "{what}: {mism} mismatching bytes");
}

#[allow(clippy::too_many_arguments)]
fn j2kenc_check(
    width: i32,
    height: i32,
    fmt: i32,
    planes: &[&[u8]],
    linesizes: &[i32],
    quality: i32,
    opts: J2kEncOptions,
    expected: &[u8],
    what: &str,
) {
    let frame = make_frame(width, height, fmt, planes, linesizes, quality);
    let mut enc = J2kEncoder::with_options(opts);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000);
    par.width = width;
    par.height = height;
    par.format = fmt;
    enc.open(&par).expect("open");
    let out = enc.encode_frame(&frame).expect("encode");
    assert_bytes_equal(&out, expected, what);
}

// -------------------------------------------------------------- jpeg2000ht

#[test]
fn htj2k_b11_gray_exact() {
    let jp2 = include_bytes!("jpeg2000ht/ds0_ht_01_b11.j2k");
    let reference = include_bytes!("jpeg2000ht/ds0_ht_01_b11.gray");
    let frame = decode_j2k(jp2).expect("decode");
    assert_eq!((frame.width, frame.height), (128, 128));
    assert_eq!(frame.format, AV_PIX_FMT_GRAY8);
    assert_bytes_equal(frame.plane(0), reference, "htj2k b11");
}

/// Truncation and bit-flip fuzz: the decoder may return any error but must
/// never panic (no unwrap, no out-of-bounds, no arithmetic overflow).
#[test]
fn htj2k_truncation_and_mutation_never_panic() {
    let jp2 = include_bytes!("jpeg2000ht/ds0_ht_01_b11.j2k");
    // Keep the main header (SOC/SIZ/CAP/CPF/COD/QCD) intact so the geometry
    // stays bounded; everything after it is fair game.
    const HEADER: usize = 96;
    assert!(jp2.len() > HEADER);

    // Every prefix length, stepping through the packet data.
    let mut len = HEADER;
    while len < jp2.len() {
        let _ = decode_j2k(&jp2[..len]);
        len += 13;
    }

    // Deterministic bit flips in the packet data / tile-part payload.
    let mut state: u32 = 0x1234_5678;
    for _ in 0..400 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut buf = jp2.to_vec();
        let nflips = 1 + (state >> 28) as usize & 3;
        for _ in 0..nflips {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let off = HEADER + (state as usize % (buf.len() - HEADER));
            let bit = (state >> 8) & 7;
            buf[off] ^= 1 << bit;
        }
        let _ = decode_j2k(&buf);
    }
}

// ------------------------------------------------------------------ j2kenc

#[test]
fn j2kenc_rgb24_default() {
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_RGB24,
        &[include_bytes!("j2kenc/in_rgb32x24.raw")],
        &[32 * 3],
        0,
        J2kEncOptions::default(),
        include_bytes!("j2kenc/exp_rgb32x24.jp2"),
        "rgb24 default",
    );
}

#[test]
fn j2kenc_rgb24_dwt53() {
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_RGB24,
        &[include_bytes!("j2kenc/in_rgb32x24.raw")],
        &[32 * 3],
        0,
        J2kEncOptions {
            pred: 1,
            ..Default::default()
        },
        include_bytes!("j2kenc/exp_rgb32x24_53.jp2"),
        "rgb24 dwt53",
    );
}

#[test]
fn j2kenc_rgb24_raw_codestream() {
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_RGB24,
        &[include_bytes!("j2kenc/in_rgb32x24.raw")],
        &[32 * 3],
        0,
        J2kEncOptions {
            format: 0,
            ..Default::default()
        },
        include_bytes!("j2kenc/exp_rgb32x24_j2k.j2k"),
        "rgb24 j2k",
    );
}

#[test]
fn j2kenc_rgb24_tiles_16x16() {
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_RGB24,
        &[include_bytes!("j2kenc/in_rgb32x24.raw")],
        &[32 * 3],
        0,
        J2kEncOptions {
            tile_width: 16,
            tile_height: 16,
            ..Default::default()
        },
        include_bytes!("j2kenc/exp_rgb32x24_tile16.jp2"),
        "rgb24 tile16",
    );
}

#[test]
fn j2kenc_rgb24_rpcl() {
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_RGB24,
        &[include_bytes!("j2kenc/in_rgb32x24.raw")],
        &[32 * 3],
        0,
        J2kEncOptions {
            prog: 2,
            ..Default::default()
        },
        include_bytes!("j2kenc/exp_rgb32x24_rpcl.jp2"),
        "rgb24 rpcl",
    );
}

#[test]
fn j2kenc_rgb24_sop_eph() {
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_RGB24,
        &[include_bytes!("j2kenc/in_rgb32x24.raw")],
        &[32 * 3],
        0,
        J2kEncOptions {
            sop: 1,
            eph: 1,
            ..Default::default()
        },
        include_bytes!("j2kenc/exp_rgb32x24_sopeph.jp2"),
        "rgb24 sop+eph",
    );
}

#[test]
fn j2kenc_rgb24_rate_control_q5() {
    // `-q:v 5` -> AVFrame.quality = 5 * FF_QP2LAMBDA = 590.
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_RGB24,
        &[include_bytes!("j2kenc/in_rgb32x24.raw")],
        &[32 * 3],
        5 * 118,
        J2kEncOptions::default(),
        include_bytes!("j2kenc/exp_rgb32x24_q5.jp2"),
        "rgb24 q5",
    );
}

#[test]
fn j2kenc_rgb24_odd_33x25() {
    let n = 33 * 25 * 3;
    let raw: Vec<u8> = (0..n)
        .map(|i| (((i * 31) + (i / 7) * 13) % 256) as u8)
        .collect();
    j2kenc_check(
        33,
        25,
        AV_PIX_FMT_RGB24,
        &[&raw],
        &[33 * 3],
        0,
        J2kEncOptions::default(),
        include_bytes!("j2kenc/exp_rgb33x25.jp2"),
        "rgb24 odd 33x25",
    );
}

#[test]
fn j2kenc_yuv420p() {
    let raw = include_bytes!("j2kenc/in_yuv420_32x24.raw");
    let (y, rest) = raw.split_at(32 * 24);
    let (u, v) = rest.split_at(16 * 12);
    j2kenc_check(
        32,
        24,
        AV_PIX_FMT_YUV420P,
        &[y, u, v],
        &[32, 16, 16],
        0,
        J2kEncOptions::default(),
        include_bytes!("j2kenc/exp_yuv420.jp2"),
        "yuv420p",
    );
}

#[test]
fn j2kenc_gray8_dwt53() {
    j2kenc_check(
        8,
        8,
        AV_PIX_FMT_GRAY8,
        &[include_bytes!("j2kenc/g8.raw")],
        &[8],
        0,
        J2kEncOptions {
            pred: 1,
            format: 0,
            ..Default::default()
        },
        include_bytes!("j2kenc/g8_exp.j2k"),
        "gray8 dwt53",
    );
}

#[test]
fn j2kenc_gray8_dwt97int() {
    j2kenc_check(
        8,
        8,
        AV_PIX_FMT_GRAY8,
        &[include_bytes!("j2kenc/g8.raw")],
        &[8],
        0,
        J2kEncOptions {
            format: 0,
            ..Default::default()
        },
        include_bytes!("j2kenc/g8_exp97.j2k"),
        "gray8 dwt97int",
    );
}

// --------------------------------------------------------- mjpegenc_common

/// `ff_zigzag_direct` (mathtables.c).
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Walk the JPEG marker segments (skipping entropy-coded data) and return the
/// (marker, payload_start, payload_end) of every segment before the first SOS.
fn jpeg_segments(data: &[u8]) -> Vec<(u8, usize, usize)> {
    let mut segs = Vec::new();
    let mut i = 2usize; // after SOI
    while i + 3 < data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        let m = data[i + 1];
        if m == 0xD8 || (0xD0..=0xD7).contains(&m) {
            i += 2;
            continue;
        }
        let len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
        let end = i + 2 + len;
        segs.push((m, i + 4, end));
        if m == 0xDA {
            break;
        }
        i = end;
    }
    segs
}

fn sos_header_end(data: &[u8]) -> usize {
    let segs = jpeg_segments(data);
    let (_, _, end) = *segs.iter().find(|s| s.0 == 0xDA).expect("SOS");
    end
}

fn parse_dqt(data: &[u8]) -> Vec<Vec<u8>> {
    let mut tables = Vec::new();
    for (m, start, end) in jpeg_segments(data) {
        if m != 0xDB {
            continue;
        }
        let mut j = start;
        while j < end {
            let pq = data[j] >> 4;
            j += 1;
            if pq == 0 {
                tables.push(data[j..j + 64].to_vec());
                j += 64;
            } else {
                tables.push(data[j..j + 128].to_vec());
                j += 128;
            }
        }
    }
    tables
}

/// Parse every DHT table into (bits[17], vals) keyed by (class, id).
fn parse_dht(data: &[u8]) -> Vec<((u8, u8), ([u8; 17], Vec<u8>))> {
    let mut tables = Vec::new();
    for (m, start, end) in jpeg_segments(data) {
        if m != 0xC4 {
            continue;
        }
        let mut j = start;
        while j < end {
            let tc = data[j] >> 4;
            let th = data[j] & 15;
            j += 1;
            let mut bits = [0u8; 17];
            let mut n = 0usize;
            for k in 1..=16 {
                bits[k] = data[j];
                n += data[j] as usize;
                j += 1;
            }
            let vals = data[j..j + n].to_vec();
            j += n;
            tables.push(((tc, th), (bits, vals)));
        }
    }
    tables
}

fn mjpeg_header_case(oracle: &[u8], params: &MjpegEncParams, optimal: bool, what: &str) {
    let hdr_end = sos_header_end(oracle);
    let dqts = parse_dqt(oracle);
    assert!(!dqts.is_empty(), "{what}: no DQT");

    let mut luma = [0u16; 64];
    let mut chroma = [0u16; 64];
    for i in 0..64 {
        luma[ZIGZAG[i] as usize] = u16::from(dqts[0][i]);
        let src = if dqts.len() > 1 { &dqts[1] } else { &dqts[0] };
        chroma[ZIGZAG[i] as usize] = u16::from(src[i]);
    }

    let mut m = MJpegContext::default();
    if optimal {
        m.huffman = HUFFMAN_TABLE_OPTIMAL;
        for ((tc, th), (bits, vals)) in parse_dht(oracle) {
            match (tc, th) {
                (0, 0) => {
                    m.bits_dc_luminance = bits;
                    m.val_dc_luminance[..vals.len()].copy_from_slice(&vals);
                }
                (0, 1) => {
                    m.bits_dc_chrominance = bits;
                    m.val_dc_chrominance[..vals.len()].copy_from_slice(&vals);
                }
                (1, 0) => {
                    m.bits_ac_luminance = bits;
                    m.val_ac_luminance[..vals.len()].copy_from_slice(&vals);
                }
                (1, 1) => {
                    m.bits_ac_chrominance = bits;
                    m.val_ac_chrominance[..vals.len()].copy_from_slice(&vals);
                }
                _ => {}
            }
        }
    }

    let frame = MjpegFrame::default();
    let mut pb = PutBitContext::new();
    ff_mjpeg_encode_picture_header(
        params, &mut pb, &frame, Some(&m), &ZIGZAG, 0, &luma, &chroma, false,
    );
    let out = pb.finish();
    assert_bytes_equal(&out, &oracle[..hdr_end], what);
}

fn mjpeg_escape_case(oracle: &[u8], what: &str) {
    let start = sos_header_end(oracle);
    let end = oracle.len() - 2; // before EOI
    let stuffed = &oracle[start..end];
    // Unstuff: drop the 0x00 after every 0xFF.
    let mut raw = Vec::with_capacity(stuffed.len());
    let mut i = 0;
    while i < stuffed.len() {
        raw.push(stuffed[i]);
        if stuffed[i] == 0xFF && i + 1 < stuffed.len() && stuffed[i + 1] == 0 {
            i += 1;
        }
        i += 1;
    }
    let mut pb = PutBitContext::new();
    for &b in &raw {
        pb.put_bits(8, u64::from(b));
    }
    let pb = ff_mjpeg_escape_ff(pb, 0);
    let out = pb.finish();
    assert_bytes_equal(&out, stuffed, what);
}

fn mjpeg_params(pix_fmt: i32, sar: AVRational, bitexact: bool) -> MjpegEncParams {
    MjpegEncParams {
        codec_id: AV_CODEC_ID_MJPEG,
        pix_fmt,
        width: 32,
        height: 24,
        sample_aspect_ratio: sar,
        color_range: AVCOL_RANGE_JPEG,
        bitexact,
        strict_std_compliance: 0,
    }
}

#[test]
fn mjpegenc_header_444_default() {
    let oracle = include_bytes!("mjpegenc_common/mc_default.mjpg");
    mjpeg_header_case(
        oracle,
        &mjpeg_params(AV_PIX_FMT_YUVJ444P, AVRational::new(0, 1), false),
        true,
        "mjpeg 444 default",
    );
    mjpeg_escape_case(oracle, "mjpeg 444 default escape");
}

#[test]
fn mjpegenc_header_default_huffman() {
    let oracle = include_bytes!("mjpegenc_common/mc_huffdefault.mjpg");
    mjpeg_header_case(
        oracle,
        &mjpeg_params(AV_PIX_FMT_YUVJ444P, AVRational::new(0, 1), false),
        false,
        "mjpeg default huffman",
    );
}

#[test]
fn mjpegenc_header_422() {
    let oracle = include_bytes!("mjpegenc_common/mc_422.mjpg");
    mjpeg_header_case(
        oracle,
        &mjpeg_params(AV_PIX_FMT_YUVJ422P, AVRational::new(0, 1), false),
        true,
        "mjpeg 422",
    );
    mjpeg_escape_case(oracle, "mjpeg 422 escape");
}

#[test]
fn mjpegenc_header_420_q5() {
    let oracle = include_bytes!("mjpegenc_common/mc_q5.mjpg");
    mjpeg_header_case(
        oracle,
        &mjpeg_params(AV_PIX_FMT_YUVJ420P, AVRational::new(0, 1), false),
        true,
        "mjpeg 420 q5",
    );
    mjpeg_escape_case(oracle, "mjpeg 420 q5 escape");
}

#[test]
fn mjpegenc_header_sar() {
    let oracle = include_bytes!("mjpegenc_common/mc_sar.mjpg");
    mjpeg_header_case(
        oracle,
        &mjpeg_params(AV_PIX_FMT_YUVJ444P, AVRational::new(1, 1), false),
        true,
        "mjpeg sar 1:1",
    );
}

#[test]
fn mjpegenc_header_bitexact() {
    let oracle = include_bytes!("mjpegenc_common/mc_bitexact.mjpg");
    mjpeg_header_case(
        oracle,
        &mjpeg_params(AV_PIX_FMT_YUVJ444P, AVRational::new(0, 1), true),
        true,
        "mjpeg bitexact",
    );
}

#[test]
fn mjpegenc_header_optimal_huffman() {
    let oracle = include_bytes!("mjpegenc_common/mc_optimal.mjpg");
    mjpeg_header_case(
        oracle,
        &mjpeg_params(AV_PIX_FMT_YUVJ444P, AVRational::new(0, 1), false),
        true,
        "mjpeg optimal huffman",
    );
}
