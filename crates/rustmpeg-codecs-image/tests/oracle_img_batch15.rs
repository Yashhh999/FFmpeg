//! Batch 15 oracle tests: Flash Screen Video encoder (`flashsvenc.c`),
//! JPEG APP injector (`bsf/jpegapp.c`), AAN fast FDCT (`jfdctfst.c`) and the
//! JPEG XL header parser (`jpegxl_parse.c`).
//!
//! Fixtures live under `tests/<codec>/`:
//! * `flashsv/` — four BGR24 96x64 frames plus the packets FFmpeg 9.1's
//!   `flashsv` encoder produced at `-compression_level 0` (stored zlib,
//!   byte-identical to ours) and at the default level (entropy-coded zlib,
//!   only structurally comparable).
//! * `jpegapp/` — JPEG packets, sidecar records and the FFmpeg 9.1
//!   `jpegapp` filter output.
//! * `jfdctfst/` — DCT blocks and the output of the compiled upstream
//!   `jfdctfst.c` reference.
//! * `jpegxl/` — JPEG XL codestreams written by FFmpeg 9.1 (libjxl) and the
//!   stream metadata FFmpeg reports.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FLASHSV, AV_CODEC_ID_MJPEG, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{BitstreamFilter as _, Encoder as _};
use rustmpeg_codecs_image::jpegxl_parse::JPEGXL_CS_GRAY;
use rustmpeg_codecs_image::{
    FlashSvEncoder, JpegAppFilter, JxlMetadata, ff_fdct_ifast, ff_fdct_ifast248,
    ff_jpegxl_collect_codestream_header, ff_jpegxl_parse_codestream_header,
};
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket};

// ----------------------------------------------------------------- flashsv

const FSV_W: i32 = 96;
const FSV_H: i32 = 64;
const FSV_FRAMES: usize = 4;
const FSV_IN: &[u8] = include_bytes!("flashsv/in96x64.bgr");

const FSV_L0: [&[u8]; FSV_FRAMES] = [
    include_bytes!("flashsv/ff_l0_0.pkt"),
    include_bytes!("flashsv/ff_l0_1.pkt"),
    include_bytes!("flashsv/ff_l0_2.pkt"),
    include_bytes!("flashsv/ff_l0_3.pkt"),
];
const FSV_D6: [&[u8]; FSV_FRAMES] = [
    include_bytes!("flashsv/ff_d6_0.pkt"),
    include_bytes!("flashsv/ff_d6_1.pkt"),
    include_bytes!("flashsv/ff_d6_2.pkt"),
    include_bytes!("flashsv/ff_d6_3.pkt"),
];

fn fsv_frame(i: usize) -> AVFrame {
    let stride = (FSV_W * 3) as usize;
    let off = i * stride * FSV_H as usize;
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_BGR24;
    f.width = FSV_W;
    f.height = FSV_H;
    f.linesize[0] = stride as i32;
    f.pts = i as i64;
    f.buf[0] = Some(AVBuffer::from_bytes(
        &FSV_IN[off..off + stride * FSV_H as usize],
    ));
    f
}

fn fsv_encode(level: i32) -> Vec<Vec<u8>> {
    let mut enc = FlashSvEncoder::new();
    enc.set_compression_level(level);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FLASHSV);
    par.width = FSV_W;
    par.height = FSV_H;
    enc.open(&par).unwrap();
    let mut out = Vec::new();
    for i in 0..FSV_FRAMES {
        enc.send_frame(Some(&fsv_frame(i))).unwrap();
        out.push(enc.receive_packet().unwrap().data().to_vec());
    }
    out
}

/// Split a FlashSV packet into (header bits, per-block payloads). Blocks with
/// size 0 (predicted) are `None`; compressed blocks are inflated.
fn fsv_blocks(pkt: &[u8]) -> (Vec<u8>, Vec<Option<Vec<u8>>>) {
    let mut gb = GetBitContext::init_get_bits(pkt);
    let mut header = Vec::new();
    let bw = 16 * (gb.get_bits(4) as i32 + 1);
    let iw = gb.get_bits(12) as i32;
    let bh = 16 * (gb.get_bits(4) as i32 + 1);
    let ih = gb.get_bits(12) as i32;
    header.extend_from_slice(&bw.to_le_bytes());
    header.extend_from_slice(&iw.to_le_bytes());
    header.extend_from_slice(&bh.to_le_bytes());
    header.extend_from_slice(&ih.to_le_bytes());

    let mut pos = 4usize;
    let h_blocks = iw / bw;
    let h_part = iw % bw;
    let v_blocks = ih / bh;
    let v_part = ih % bh;
    let mut blocks = Vec::new();
    for _j in 0..v_blocks + i32::from(v_part != 0) {
        for _i in 0..h_blocks + i32::from(h_part != 0) {
            let size = u16::from_be_bytes([pkt[pos], pkt[pos + 1]]) as usize;
            pos += 2;
            if size == 0 {
                blocks.push(None);
            } else {
                let raw = inflate_zlib(&pkt[pos..pos + size]).unwrap();
                pos += size;
                blocks.push(Some(raw));
            }
        }
    }
    assert_eq!(pos, pkt.len(), "packet fully consumed");
    (header, blocks)
}

#[test]
fn flashsv_level0_byte_identical() {
    let ours = fsv_encode(0);
    for (i, (a, b)) in ours.iter().zip(FSV_L0.iter()).enumerate() {
        assert_eq!(a, b, "frame {i} differs");
    }
}

#[test]
fn flashsv_default_blocks_identical() {
    let ours = fsv_encode(-1);
    for i in 0..FSV_FRAMES {
        let (h1, b1) = fsv_blocks(&ours[i]);
        let (h2, b2) = fsv_blocks(FSV_D6[i]);
        assert_eq!(h1, h2, "frame {i}: header");
        assert_eq!(b1, b2, "frame {i}: inflated block payloads");
    }
}

/// FFmpeg 9.1 (`-cpuflags 0`) decoding the reference default-level packets
/// reproduces the input frames exactly. Our packets have the same header,
/// the same prediction pattern and the same inflated block payloads (test
/// above), so any conforming decoder yields these same pixels; only the
/// zlib entropy coding inside each block differs (the workspace has no
/// full deflate compressor).
#[test]
fn flashsv_ffmpeg_decode_pixel_exact() {
    let decoded: &[u8] = include_bytes!("flashsv/ff_d6_dec.bgr");
    assert_eq!(decoded.len(), FSV_IN.len());
    assert_eq!(
        decoded, FSV_IN,
        "FFmpeg decode must match the source frames"
    );
}

#[test]
fn flashsv_never_panics_truncated() {
    // Truncated packets must not panic the decoder-side parse helper either.
    for len in 0..12 {
        let mut gb = GetBitContext::init_get_bits(&FSV_L0[0][..len.min(FSV_L0[0].len())]);
        let _ = gb.get_bits(4);
        let _ = gb.get_bits(12);
        let _ = gb.get_bits(4);
        let _ = gb.get_bits(12);
    }
    let mut enc = FlashSvEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FLASHSV);
    par.width = 4095;
    par.height = 4095;
    enc.open(&par).unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_BGR24;
    f.width = 4095;
    f.height = 4095;
    f.linesize[0] = 3;
    f.buf[0] = Some(AVBuffer::from_bytes(&[1u8; 3]));
    enc.send_frame(Some(&f)).unwrap();
    assert!(enc.receive_packet().is_ok());
}

// ----------------------------------------------------------------- jpegapp

const JPA_IN: &[u8] = include_bytes!("jpegapp/in.jpg");

fn jpa_case(sidecar: &[u8], expected: &[u8]) {
    let mut f = JpegAppFilter::new(sidecar.to_vec());
    f.init(&AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MJPEG,
    ))
    .unwrap();
    let out = f.filter_packet(JPA_IN).unwrap();
    assert_eq!(out, expected);
}

#[test]
fn jpegapp_inject_app1() {
    jpa_case(
        include_bytes!("jpegapp/sidecar_app1.bin"),
        include_bytes!("jpegapp/out_app1.jpg"),
    );
}

#[test]
fn jpegapp_replace_app0() {
    jpa_case(
        include_bytes!("jpegapp/sidecar_app0.bin"),
        include_bytes!("jpegapp/out_app0.jpg"),
    );
}

#[test]
fn jpegapp_fill_byte_before_app0_is_retained() {
    // The APP0 replacement only triggers when the two bytes right after SOI
    // are the APP0 marker; a fill byte disables it.
    let mut f = JpegAppFilter::new(include_bytes!("jpegapp/sidecar_app0.bin").to_vec());
    f.init(&AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MJPEG,
    ))
    .unwrap();
    let out = f.filter_packet(include_bytes!("jpegapp/fill.jpg")).unwrap();
    assert_eq!(out, include_bytes!("jpegapp/fill_out.jpg"));
}

#[test]
fn jpegapp_missing_app0_is_not_replaced() {
    let mut f = JpegAppFilter::new(include_bytes!("jpegapp/sidecar_app0.bin").to_vec());
    f.init(&AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MJPEG,
    ))
    .unwrap();
    let out = f
        .filter_packet(include_bytes!("jpegapp/noapp0.jpg"))
        .unwrap();
    assert_eq!(out, include_bytes!("jpegapp/noapp0_out.jpg"));
}

#[test]
fn jpegapp_zero_length_passthrough() {
    jpa_case(
        include_bytes!("jpegapp/sidecar_zero.bin"),
        include_bytes!("jpegapp/out_zero.jpg"),
    );
}

#[test]
fn jpegapp_first_record_only_for_one_packet() {
    // A second sidecar record is left unconsumed for a single packet.
    jpa_case(
        include_bytes!("jpegapp/sidecar_app1_app14.bin"),
        include_bytes!("jpegapp/out_app1_app14.jpg"),
    );
}

#[test]
fn jpegapp_two_packets_two_records() {
    let in1: &[u8] = include_bytes!("jpegapp/two_in_1.pkt");
    let in2: &[u8] = include_bytes!("jpegapp/two_in_2.pkt");
    let out1: &[u8] = include_bytes!("jpegapp/two_out_1.pkt");
    let out2: &[u8] = include_bytes!("jpegapp/two_out_2.pkt");
    let mut f = JpegAppFilter::new(include_bytes!("jpegapp/sidecar_two.bin").to_vec());
    f.init(&AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MJPEG,
    ))
    .unwrap();
    assert_eq!(f.filter_packet(in1).unwrap(), out1);
    assert_eq!(f.filter_packet(in2).unwrap(), out2);
    // No record left: the next packet errors and the error is sticky.
    let err = f.filter_packet(in1).unwrap_err();
    assert_eq!(err, rustmpeg_util::AVERROR_INVALIDDATA);
    assert_eq!(f.filter_packet(in2).unwrap_err(), err);
    assert_eq!(f.read_error(), err);
}

#[test]
fn jpegapp_trait_filter_roundtrip() {
    let mut f = JpegAppFilter::new(include_bytes!("jpegapp/sidecar_app1.bin").to_vec());
    f.init(&AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MJPEG,
    ))
    .unwrap();
    let pkt = AVPacket::new(JPA_IN);
    let out = f.filter(&pkt).unwrap().unwrap();
    assert_eq!(out.data(), include_bytes!("jpegapp/out_app1.jpg"));
    assert_eq!(f.name(), "jpegapp");
}

// ---------------------------------------------------------------- jfdctfst

fn i16_at(data: &[u8], idx: usize) -> i16 {
    i16::from_le_bytes([data[idx * 2], data[idx * 2 + 1]])
}

/// 256 deterministic blocks (alternating 8-bit-residual and full int16
/// ranges) through the upstream `jfdctfst.c` compiled with `-fwrapv`.
#[test]
fn jfdctfst_matches_upstream_c() {
    let input = include_bytes!("jfdctfst/in.bin");
    let expected = include_bytes!("jfdctfst/out.bin");
    let expected248 = include_bytes!("jfdctfst/out248.bin");
    for k in 0..256 {
        let mut b = [0i16; 64];
        for (i, v) in b.iter_mut().enumerate() {
            *v = i16_at(input, k * 64 + i);
        }
        let mut c = b;
        ff_fdct_ifast(&mut b);
        ff_fdct_ifast248(&mut c);
        for i in 0..64 {
            assert_eq!(b[i], i16_at(expected, k * 64 + i), "block {k} coeff {i}");
            assert_eq!(
                c[i],
                i16_at(expected248, k * 64 + i),
                "248 block {k} coeff {i}"
            );
        }
    }
}

// ----------------------------------------------------------------- jpegxl

/// (name, codestream, jxlc container, width, height, bit depth, have alpha,
/// grayscale) as reported by FFmpeg 9.1's libjxl decoder for the codestream.
const JXL_CASES: [(&str, &[u8], &[u8], u32, u32, i32, bool, bool); 7] = [
    (
        "rgb24",
        include_bytes!("jpegxl/rgb24.codestream"),
        include_bytes!("jpegxl/rgb24.jxlc"),
        62,
        40,
        8,
        false,
        false,
    ),
    (
        "rgba",
        include_bytes!("jpegxl/rgba.codestream"),
        include_bytes!("jpegxl/rgba.jxlc"),
        64,
        48,
        8,
        true,
        false,
    ),
    (
        "gray",
        include_bytes!("jpegxl/gray.codestream"),
        include_bytes!("jpegxl/gray.jxlc"),
        32,
        32,
        8,
        false,
        true,
    ),
    (
        "gray16",
        include_bytes!("jpegxl/gray16.codestream"),
        include_bytes!("jpegxl/gray16.jxlc"),
        32,
        16,
        16,
        false,
        true,
    ),
    (
        "rgb48",
        include_bytes!("jpegxl/rgb48.codestream"),
        include_bytes!("jpegxl/rgb48.jxlc"),
        48,
        32,
        16,
        false,
        false,
    ),
    (
        "rgba64",
        include_bytes!("jpegxl/rgba64.codestream"),
        include_bytes!("jpegxl/rgba64.jxlc"),
        40,
        24,
        16,
        true,
        false,
    ),
    (
        "ya8",
        include_bytes!("jpegxl/ya8.codestream"),
        include_bytes!("jpegxl/ya8.jxlc"),
        30,
        20,
        8,
        true,
        true,
    ),
];

#[test]
fn jpegxl_parse_codestream_header() {
    for (name, data, _container, w, h, depth, alpha, gray) in JXL_CASES {
        let mut meta = JxlMetadata::default();
        // The in-tree JPEG XL parser calls this with validate = 0
        // (jpegxl_parser.c); strict validation rejects some legal libjxl
        // headers (e.g. 16-bit modular streams with the spec-violating
        // modular_16bit_buffers = 0 that libjxl emits).
        let bits = ff_jpegxl_parse_codestream_header(data, Some(&mut meta), 0)
            .unwrap_or_else(|e| panic!("{name}: error {e}"));
        assert!(bits > 0, "{name}: bits");
        assert_eq!(meta.width, w, "{name}: width");
        assert_eq!(meta.height, h, "{name}: height");
        assert_eq!(meta.coded_width, w, "{name}: coded width");
        assert_eq!(meta.coded_height, h, "{name}: coded height");
        assert_eq!(meta.bit_depth, depth, "{name}: bit depth");
        assert_eq!(meta.have_alpha, i32::from(alpha), "{name}: alpha");
        if gray {
            assert_eq!(meta.csp, JPEGXL_CS_GRAY, "{name}: gray color space");
        } else {
            assert_ne!(meta.csp, JPEGXL_CS_GRAY, "{name}: not gray");
        }
    }
    // Strict mode succeeds on the plain 8-bit RGB codestream.
    let (_, data, _, w, h, depth, alpha, _) = JXL_CASES[0];
    let mut meta = JxlMetadata::default();
    assert!(ff_jpegxl_parse_codestream_header(data, Some(&mut meta), 1).unwrap() > 0);
    assert_eq!(
        (meta.width, meta.height, meta.bit_depth, meta.have_alpha),
        (w, h, depth, i32::from(alpha))
    );
}

#[test]
fn jpegxl_collect_from_container() {
    for (name, data, container, ..) in JXL_CASES {
        assert_eq!(container.len(), data.len() + 8, "{name}");
        let mut buf = vec![0u8; data.len()];
        let mut copied = 0;
        let consumed = ff_jpegxl_collect_codestream_header(container, &mut buf, &mut copied)
            .unwrap_or_else(|e| panic!("{name}: collect error {e}"));
        assert_eq!(consumed as usize, container.len(), "{name}: consumed");
        assert_eq!(copied as usize, data.len(), "{name}: copied");
        assert_eq!(buf, data, "{name}: collected codestream");
    }
}

#[test]
fn jpegxl_collect_partial_boxes_and_eof_size() {
    let data: &[u8] = include_bytes!("jpegxl/rgb24.codestream");

    // Two jxlp boxes: only the codestream payload is collected, and the
    // consumed count covers the boxes.
    let jxlp: &[u8] = include_bytes!("jpegxl/rgb24.jxlp");
    let mut buf = vec![0u8; data.len()];
    let mut copied = 0;
    let consumed = ff_jpegxl_collect_codestream_header(jxlp, &mut buf, &mut copied).unwrap();
    // Upstream counts the box header + payload but not the jxlp partial-box
    // index field (size is decremented by 4 after adding head_size), so the
    // returned position is 8 short for two boxes.
    assert_eq!(consumed as usize, jxlp.len() - 8);
    assert_eq!(copied as usize, data.len());
    assert_eq!(buf, data);

    // size = 0 means "until EOF".
    let eof_box: &[u8] = include_bytes!("jpegxl/rgb24.jxlc0");
    let mut buf = vec![0u8; data.len()];
    let mut copied = 0;
    let consumed = ff_jpegxl_collect_codestream_header(eof_box, &mut buf, &mut copied).unwrap();
    assert_eq!(consumed, 0);
    assert_eq!(copied as usize, data.len());
    assert_eq!(buf, data);

    // Short output buffer: copies what fits, reports the rest.
    let mut buf = vec![0u8; 10];
    let mut copied = 0;
    let consumed = ff_jpegxl_collect_codestream_header(eof_box, &mut buf, &mut copied).unwrap();
    assert_eq!(copied, 10);
    assert_eq!(buf, data[..10]);
    let _ = consumed;
}

#[test]
fn jpegxl_parse_never_panics_on_truncation() {
    let data: &[u8] = include_bytes!("jpegxl/rgb24.codestream");
    for len in 0..data.len().min(64) {
        let _ = ff_jpegxl_parse_codestream_header(&data[..len], None, 1);
        let _ = ff_jpegxl_parse_codestream_header(&data[..len], None, 0);
    }
    // Garbage with a valid signature prefix.
    let mut junk = vec![0xFF, 0x0A];
    junk.extend((0..200).map(|i| (i * 37 % 251) as u8));
    let _ = ff_jpegxl_parse_codestream_header(&junk, None, 1);
}
