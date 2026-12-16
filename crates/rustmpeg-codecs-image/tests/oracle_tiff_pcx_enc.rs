//! Standalone oracle tests for the TIFF and PCX encoder ports
//! (`libavcodec/tiffenc.c`, `libavcodec/pcxenc.c`).
//!
//! Every fixture in `tests/tiff_pcx_enc/` was produced with system ffmpeg 9.1
//! (`tiff` / `pcx` encoders) from the deterministic `testsrc2` source, a
//! cropped odd-size variant and a paletted PNG for the PAL8 paths; the `cmd`
//! line inside each fixture records the exact command. The `in` line is the
//! raw frame bytes the encoder received (`-f rawvideo` layout; for PAL8 the
//! index plane followed by the 1024-byte `AV_PIX_FMT_PAL8` palette), so no
//! pixel-format conversion can hide a difference.
//!
//! Packet payloads are compared byte-for-byte (and packet sizes, flags and
//! timestamps) for every fixture except the TIFF Deflate ones. FFmpeg
//! compresses those with the zlib it is linked against, and this oracle build
//! links zlib-ng (`1.3.2.zlib-ng`, zlib-ng 2.3.90 devel per the binary's
//! version string): compressed output is a third-party implementation
//! detail, and for the 64x48 rgb24 input vanilla zlib 1.3.2 emits 475 bytes,
//! zlib-ng 1.3.1 emits 524 and the oracle emits 530, all inflating to the
//! same 9216 bytes. The oracle output is deterministic (`-cpuflags 0` gives
//! identical bytes), so the difference is the zlib implementation, not CPU
//! dispatch. Our Deflate path uses `rustmpeg-bitstream`'s DEFLATE writer;
//! the Deflate fixtures are checked structurally instead: the IFD tags must
//! match the oracle layout and both our strip and the oracle's strip must
//! inflate to the exact row bytes.
//!
//! Neither encoder sets extradata (the `Encoder` trait exposes none), and no
//! ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PCX, AV_CODEC_ID_TIFF, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_codecs_image::pcx::PcxEncoder;
use rustmpeg_codecs_image::tiff::TiffEncoder;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVFrame, AVPacket, AVRational, av_pix_fmt_desc_get, av_pix_fmt_from_name,
};

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

struct Case {
    name: String,
    w: usize,
    h: usize,
    pix: i32,
    codec: String,
    compr: u32,
    dpi: u32,
    bitexact: bool,
    chroma: i32,
    sar: AVRational,
    input: Vec<u8>,
    pkt: Vec<u8>,
    #[allow(dead_code)]
    cmd: String,
}

fn load(name: &str) -> Case {
    let path = format!(
        "{}/tests/tiff_pcx_enc/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut c = Case {
        name: name.to_string(),
        w: 0,
        h: 0,
        pix: -1,
        codec: String::new(),
        compr: 0x8005,
        dpi: 72,
        bitexact: false,
        chroma: 0,
        sar: AVRational::new(0, 1),
        input: Vec::new(),
        pkt: Vec::new(),
        cmd: String::new(),
    };
    for line in txt.lines() {
        let mut it = line.splitn(2, ' ');
        let k = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match k {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "pix" => {
                c.pix = av_pix_fmt_from_name(v)
                    .unwrap_or_else(|| panic!("{name}: unknown pixel format {v}"))
            }
            "codec" => c.codec = v.to_string(),
            "compr" => {
                c.compr = match v {
                    "raw" => 1,
                    "lzw" => 5,
                    "deflate" => 8,
                    "packbits" => 0x8005,
                    other => panic!("{name}: unknown compression {other}"),
                }
            }
            "dpi" => c.dpi = v.parse().unwrap(),
            "bitexact" => c.bitexact = v == "1",
            "chroma" => c.chroma = v.parse().unwrap(),
            "sar" => {
                let (n, d) = v.split_once('/').unwrap();
                c.sar = AVRational::new(n.parse().unwrap(), d.parse().unwrap());
            }
            "in" => c.input = unhex(v),
            "pkt" => c.pkt = unhex(v),
            "cmd" => c.cmd = v.to_string(),
            _ => {}
        }
    }
    assert!(
        c.w > 0 && c.h > 0 && c.pix >= 0 && !c.input.is_empty() && !c.pkt.is_empty(),
        "{name}: bad fixture"
    );
    c
}

/// Build an `AVFrame` from tight-packed raw bytes (the rawvideo layout, plus
/// the palette appended for PAL8).
fn frame_from_raw(c: &Case) -> AVFrame {
    let raw = &c.input;
    let desc = av_pix_fmt_desc_get(c.pix).unwrap();
    let mut f = AVFrame::new();
    f.format = c.pix;
    f.width = c.w as i32;
    f.height = c.h as i32;
    let mut off = 0usize;
    if c.pix == AV_PIX_FMT_PAL8 {
        let n = c.w * c.h;
        f.linesize[0] = c.w as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[..n]));
        f.linesize[1] = 1024;
        f.buf[1] = Some(AVBuffer::from_bytes(&raw[n..n + 1024]));
        off = n + 1024;
    } else if c.pix == AV_PIX_FMT_MONOWHITE || c.pix == AV_PIX_FMT_MONOBLACK {
        let stride = (c.w + 7) / 8;
        f.linesize[0] = stride as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[off..off + stride * c.h]));
        off += stride * c.h;
    } else if desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        let bytes = if desc.comp[0].depth > 8 { 2 } else { 1 };
        for p in 0..8usize {
            if !desc
                .comp
                .iter()
                .take(desc.nb_components as usize)
                .any(|comp| comp.plane as usize == p)
            {
                continue;
            }
            let shift_w = if p == 1 || p == 2 {
                desc.log2_chroma_w as usize
            } else {
                0
            };
            let shift_h = if p == 1 || p == 2 {
                desc.log2_chroma_h as usize
            } else {
                0
            };
            let cw = (c.w + (1 << shift_w) - 1) >> shift_w;
            let ch = (c.h + (1 << shift_h) - 1) >> shift_h;
            let stride = cw * bytes;
            let n = stride * ch;
            f.linesize[p] = stride as i32;
            f.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + n]));
            off += n;
        }
    } else {
        let stride = c.w * desc.max_step[0] as usize;
        f.linesize[0] = stride as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw[off..off + stride * c.h]));
        off += stride * c.h;
    }
    assert_eq!(off, raw.len(), "{}: raw input size mismatch", c.name);
    f
}

fn params(c: &Case) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        if c.codec == "tiff" {
            AV_CODEC_ID_TIFF
        } else {
            AV_CODEC_ID_PCX
        },
    );
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = c.pix;
    par.sample_aspect_ratio = c.sar;
    par
}

/// Open the matching encoder, encode one frame and drain it.
fn encode_case(c: &Case) -> AVPacket {
    let par = params(c);
    let mut frame = frame_from_raw(c);
    frame.pts = 0;
    frame.pkt_duration = 1;
    frame.time_base = AVRational::new(1, 25);
    let pkt = if c.codec == "tiff" {
        let mut e = TiffEncoder::new();
        e.compression = c.compr;
        e.dpi = c.dpi;
        e.bitexact = c.bitexact;
        e.chroma_sample_location = c.chroma;
        e.open(&par)
            .unwrap_or_else(|err| panic!("{}: open failed {err}", c.name));
        e.send_frame(Some(&frame)).unwrap();
        let p = e.receive_packet().unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        e.send_frame(None).unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
        p
    } else {
        let mut e = PcxEncoder::new();
        e.open(&par)
            .unwrap_or_else(|err| panic!("{}: open failed {err}", c.name));
        e.send_frame(Some(&frame)).unwrap();
        let p = e.receive_packet().unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        e.send_frame(None).unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
        p
    };
    assert_eq!(pkt.flags, rustmpeg_util::pkt_flag::KEY, "{}: flags", c.name);
    assert_eq!(pkt.pts, 0, "{}: pts", c.name);
    assert_eq!(pkt.dts, 0, "{}: dts", c.name);
    assert_eq!(pkt.duration, 1, "{}: duration", c.name);
    assert_eq!(
        pkt.time_base,
        AVRational::new(1, 25),
        "{}: time_base",
        c.name
    );
    pkt
}

/// Byte-for-byte comparison of our packet with the oracle packet.
fn check_exact(name: &str) {
    let c = load(name);
    let pkt = encode_case(&c);
    assert_eq!(pkt.data().len(), c.pkt.len(), "{}: packet size", c.name);
    assert_eq!(
        hex(pkt.data()),
        hex(&c.pkt),
        "{}: packet payload mismatch",
        c.name
    );
}

#[derive(Debug)]
struct Entry {
    tag: u16,
    typ: u16,
    count: u32,
    value: [u8; 4],
}

/// Minimal classic-TIFF IFD reader for the encoder output.
fn ifd_entries(d: &[u8]) -> Vec<Entry> {
    assert_eq!(&d[0..2], b"II", "TIFF byte order");
    assert_eq!(u16::from_le_bytes([d[2], d[3]]), 42);
    let off = u32::from_le_bytes(d[4..8].try_into().unwrap()) as usize;
    let n = u16::from_le_bytes([d[off], d[off + 1]]) as usize;
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let p = off + 2 + 12 * i;
        v.push(Entry {
            tag: u16::from_le_bytes([d[p], d[p + 1]]),
            typ: u16::from_le_bytes([d[p + 2], d[p + 3]]),
            count: u32::from_le_bytes(d[p + 4..p + 8].try_into().unwrap()),
            value: d[p + 8..p + 12].try_into().unwrap(),
        });
    }
    v
}

fn inline_u32(e: &Entry) -> u32 {
    match e.typ {
        3 => u32::from(u16::from_le_bytes([e.value[0], e.value[1]])),
        4 => u32::from_le_bytes(e.value),
        t => panic!("tag 0x{:x}: unexpected type {t}", e.tag),
    }
}

/// Deflate path: our zlib stream cannot be byte-identical (see the file
/// comment), so assert the TIFF structure matches the oracle's and that both
/// strips inflate to the exact rows.
fn check_deflate(name: &str) {
    let c = load(name);
    assert_eq!(c.compr, 8, "{}: not a deflate fixture", c.name);
    let pkt = encode_case(&c);
    let entries = ifd_entries(pkt.data());
    let get = |tag: u16| -> &Entry {
        entries
            .iter()
            .find(|e| e.tag == tag)
            .unwrap_or_else(|| panic!("{}: missing tag 0x{tag:x}", c.name))
    };
    assert_eq!(inline_u32(get(0x103)), 8, "{}: compression", c.name);
    assert_eq!(
        inline_u32(get(0x116)),
        c.h as u32,
        "{}: rows per strip",
        c.name
    );
    let so = get(0x111);
    let ss = get(0x117);
    assert_eq!(so.count, 1, "{}: one strip", c.name);
    assert_eq!(ss.count, 1, "{}: one strip", c.name);
    let (so, ss) = (inline_u32(so) as usize, inline_u32(ss) as usize);
    let ours = rustmpeg_bitstream::inflate::inflate_zlib(&pkt.data()[so..so + ss])
        .unwrap_or_else(|e| panic!("{}: our deflate stream invalid: {e}", c.name));
    let frame = frame_from_raw(&c);

    // the oracle's strip, located through its own IFD
    let ref_entries = ifd_entries(&c.pkt);
    let get_ref = |tag: u16| -> &Entry {
        ref_entries
            .iter()
            .find(|e| e.tag == tag)
            .unwrap_or_else(|| panic!("{}: oracle missing tag 0x{tag:x}", c.name))
    };
    let (rso, rss) = (
        inline_u32(get_ref(0x111)) as usize,
        inline_u32(get_ref(0x117)) as usize,
    );
    let theirs = rustmpeg_bitstream::inflate::inflate_zlib(&c.pkt[rso..rso + rss])
        .unwrap_or_else(|e| panic!("{}: oracle deflate stream invalid: {e}", c.name));
    assert_eq!(
        theirs,
        frame.plane(0),
        "{}: oracle strip != input rows",
        c.name
    );
    assert_eq!(ours, theirs, "{}: inflated strip mismatch", c.name);
    assert_ne!(
        pkt.data()[so..so + ss],
        c.pkt[rso..rso + rss],
        "{}: deflate bytes unexpectedly identical to zlib-ng",
        c.name
    );
}

// --- TIFF ------------------------------------------------------------------

#[test]
fn tiff_enc_rgb24() {
    check_exact("tiff_rgb24_raw");
    check_exact("tiff_rgb24_lzw");
    check_exact("tiff_rgb24_packbits");
    check_deflate("tiff_rgb24_deflate");
}

#[test]
fn tiff_enc_rgba() {
    check_exact("tiff_rgba_raw");
    check_exact("tiff_rgba_lzw");
    check_exact("tiff_rgba_packbits");
    check_deflate("tiff_rgba_deflate");
}

#[test]
fn tiff_enc_gray8() {
    check_exact("tiff_gray_raw");
    check_exact("tiff_gray_lzw");
    check_exact("tiff_gray_packbits");
    check_deflate("tiff_gray_deflate");
}

#[test]
fn tiff_enc_gray16le() {
    check_exact("tiff_gray16le_raw");
    check_exact("tiff_gray16le_lzw");
    check_exact("tiff_gray16le_packbits");
    check_deflate("tiff_gray16le_deflate");
}

#[test]
fn tiff_enc_rgb48le() {
    check_exact("tiff_rgb48le_raw");
    check_exact("tiff_rgb48le_lzw");
    check_exact("tiff_rgb48le_packbits");
    check_deflate("tiff_rgb48le_deflate");
}

#[test]
fn tiff_enc_rgba64le() {
    check_exact("tiff_rgba64le_raw");
    check_exact("tiff_rgba64le_lzw");
    check_exact("tiff_rgba64le_packbits");
    check_deflate("tiff_rgba64le_deflate");
}

#[test]
fn tiff_enc_pal8() {
    check_exact("tiff_pal8_raw");
    check_exact("tiff_pal8_lzw");
    check_exact("tiff_pal8_packbits");
    check_deflate("tiff_pal8_deflate");
}

#[test]
fn tiff_enc_bilevel() {
    check_exact("tiff_monow_raw");
    check_exact("tiff_monow_lzw");
    check_exact("tiff_monow_packbits");
    check_deflate("tiff_monow_deflate");
    check_exact("tiff_monob_raw");
    check_exact("tiff_monob_lzw");
    check_exact("tiff_monob_packbits");
    check_deflate("tiff_monob_deflate");
}

#[test]
fn tiff_enc_yuv_and_extra_formats() {
    check_exact("tiff_yuv420p_raw");
    check_exact("tiff_yuv420p_lzw");
    // odd height: chroma rows are clamped by pack_yuv, rps rounds up
    check_exact("tiff_yuv420p_odd47_lzw");
    check_exact("tiff_yuv444p_raw");
    check_exact("tiff_gray8a_raw");
    check_exact("tiff_ya16le_raw");
}

#[test]
fn tiff_enc_chroma_location_topleft_tag() {
    // The ffmpeg CLI does not propagate -chroma_sample_location to the
    // encoder, so this branch has no oracle fixture; check the tag the C
    // code would add (YCbCrPositioning = 2, one SHORT) directly.
    let c = load("tiff_yuv444p_raw");
    let par = params(&c);
    let mut frame = frame_from_raw(&c);
    frame.pts = 0;
    frame.pkt_duration = 1;
    frame.time_base = AVRational::new(1, 25);
    let mut e = TiffEncoder::new();
    e.compression = 1;
    e.chroma_sample_location = 3; // AVCHROMA_LOC_TOPLEFT
    e.open(&par).unwrap();
    e.send_frame(Some(&frame)).unwrap();
    let pkt = e.receive_packet().unwrap();
    let entries = ifd_entries(pkt.data());
    let pos = entries
        .iter()
        .find(|en| en.tag == 0x213)
        .expect("YCbCrPositioning entry");
    assert_eq!(inline_u32(pos), 2);
}

#[test]
fn tiff_enc_odd_and_wide() {
    check_exact("tiff_odd33x17_rgb24_raw");
    check_exact("tiff_odd33x17_rgb24_lzw");
    check_exact("tiff_odd33x17_rgb24_packbits");
    check_deflate("tiff_odd33x17_rgb24_deflate");
    check_exact("tiff_wide160x48_rgb24_raw");
    check_exact("tiff_wide160x48_rgb24_lzw");
    check_exact("tiff_wide160x48_rgb24_packbits");
    check_deflate("tiff_wide160x48_rgb24_deflate");
}

#[test]
fn tiff_enc_lzw_table_clear() {
    // 256x96 rgb24: enough codes to grow to 12 bits and clear the table.
    check_exact("tiff_big256x96_rgb24_lzw");
}

#[test]
fn tiff_enc_rle_edges() {
    // synthetic rows: 127-capped runs, the 0 1 1 0 raw-block heuristic,
    // alternating and constant data.
    check_exact("tiff_packbits_edges");
    check_exact("tiff_lzw_edges");
}

#[test]
fn pcx_enc_rle_edges() {
    // synthetic rows: 63-capped runs, 0xC0-escaped literals, odd plane size.
    check_exact("pcx_rle_edges");
}

#[test]
fn tiff_enc_options() {
    // dpi 96 changes both resolution rationals
    check_exact("tiff_rgb24_raw_dpi96");
    // sar 4:3 only changes the Y resolution (72 * 4/3 = 96/1)
    check_exact("tiff_rgb24_raw_sar43");
    // bitexact drops the Software tag
    check_exact("tiff_rgb24_lzw_bitexact");
}

#[test]
fn tiff_enc_rejects_unsupported_pix_fmt() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_TIFF);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_BGR24;
    let mut e = TiffEncoder::new();
    e.open(&par).unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_BGR24;
    f.width = 16;
    f.height = 16;
    f.linesize[0] = 48;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 16 * 16 * 3]));
    assert_eq!(e.send_frame(Some(&f)).unwrap_err(), -22);
}

// --- PCX -------------------------------------------------------------------

#[test]
fn pcx_enc_rgb24() {
    check_exact("pcx_rgb24");
    check_exact("pcx_rgb24_sar43");
}

#[test]
fn pcx_enc_odd33x17_rgb24() {
    check_exact("pcx_odd33x17_rgb24");
}

#[test]
fn pcx_enc_pal8() {
    check_exact("pcx_pal8");
}

#[test]
fn pcx_enc_gray8() {
    check_exact("pcx_gray8");
}

#[test]
fn pcx_enc_small_palettes() {
    check_exact("pcx_rgb8");
    check_exact("pcx_bgr8");
    check_exact("pcx_rgb4_byte");
    check_exact("pcx_bgr4_byte");
}

#[test]
fn pcx_enc_monob() {
    check_exact("pcx_monob");
}

#[test]
fn pcx_enc_rejects_unsupported_pix_fmt() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PCX);
    par.width = 16;
    par.height = 16;
    par.format = AV_PIX_FMT_RGBA;
    let mut e = PcxEncoder::new();
    e.open(&par).unwrap();
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_RGBA;
    f.width = 16;
    f.height = 16;
    f.linesize[0] = 64;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 16 * 16 * 4]));
    assert_eq!(e.send_frame(Some(&f)).unwrap_err(), -22);
}
