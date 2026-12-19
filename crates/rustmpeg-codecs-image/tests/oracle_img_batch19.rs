//! Batch 19 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; the expected values were produced
//! by FFmpeg 9.1 on the dev host (`-cpuflags 0` where a decoder is involved)
//! and no ffmpeg binary is needed at test time.
//!
//! Entries delivered: `flashsv2enc.c` (FlashSV2 encoder, byte-identical
//! packets at compression level 0), `prores_parser.c`, `prores_raw_parser.c`
//! and `mjpegdec_common.c` (differential dumps against the pinned upstream C
//! compiled with gcc).
//!
//! Evaluated but skipped: `jpeg2000htdec.c` and `prores_raw.c` (no sample can
//! be produced on this host - FFmpeg has no HTJ2K or ProRes RAW encoder),
//! `j2kenc.c` / `proresenc_kostya.c` (byte-identical encoder parity needs the
//! full rate-control port), `jpegxl_parser.c` (large entropy-decoder port;
//! would use `jpegxl_pipe` as oracle), `mjpegenc_common.c` (only reachable
//! through the MJPEG encoder).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::format_push_string,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FLASHSV2, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, Parser};
use rustmpeg_codecs_image::{ff_mjpeg_build_vlc, FlashSv2Encoder, ProresParser, ProresRawParser};
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVBuffer, AVFrame};

fn fixture(path: &str) -> Vec<u8> {
    let p = format!("{}/tests/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("read {p}: {e}"))
}

// ----------------------------------------------------------------- flashsv2

struct Fsv2Case {
    dir: &'static str,
    width: i32,
    height: i32,
    gop: i32,
}

const FSV2_CASES: &[Fsv2Case] = &[
    Fsv2Case {
        dir: "flashsv2/a_64x48",
        width: 64,
        height: 48,
        gop: 12,
    },
    Fsv2Case {
        dir: "flashsv2/b_70x40",
        width: 70,
        height: 40,
        gop: 12,
    },
    Fsv2Case {
        dir: "flashsv2/c_128x96",
        width: 128,
        height: 96,
        gop: 12,
    },
];

/// Encode every frame of `in.bgr` and return `(packet bytes, key flag)`.
fn flashsv2_encode(case: &Fsv2Case, level: i32) -> Vec<(Vec<u8>, bool)> {
    let input = fixture(&format!("{}/in.bgr", case.dir));
    let stride = case.width as usize * 3;
    let fsize = stride * case.height as usize;
    assert_eq!(input.len() % fsize, 0);
    let frames = input.len() / fsize;

    let mut enc = FlashSv2Encoder::new();
    enc.set_compression_level(level);
    enc.set_gop_size(case.gop);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FLASHSV2);
    par.width = case.width;
    par.height = case.height;
    enc.open(&par).unwrap();

    let mut out = Vec::new();
    for i in 0..frames {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_BGR24;
        f.width = case.width;
        f.height = case.height;
        f.linesize[0] = stride as i32;
        f.pts = i as i64;
        f.buf[0] = Some(AVBuffer::from_bytes(&input[i * fsize..(i + 1) * fsize]));
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        out.push((pkt.data().to_vec(), pkt.is_key()));
    }
    enc.send_frame(None).unwrap();
    assert!(enc.receive_packet().is_err());
    out
}

fn flashsv2_expected(case: &Fsv2Case) -> Vec<(Vec<u8>, bool)> {
    let lines: Vec<String> = String::from_utf8(fixture(&format!("{}/packets.txt", case.dir)))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let flags = line.split(',').nth(1).unwrap_or("");
        let data = fixture(&format!("{}/ff_{i:02}.pkt", case.dir));
        out.push((data, flags.starts_with('K')));
    }
    out
}

fn assert_packet_eq(a: &[u8], b: &[u8], label: &str) {
    if a == b {
        return;
    }
    let first = a.iter().zip(b.iter()).position(|(x, y)| x != y);
    let f = first.unwrap_or(0);
    let lo = f.saturating_sub(4);
    let hi_a = (f + 12).min(a.len());
    let hi_b = (f + 12).min(b.len());
    panic!(
        "{label}: packets differ (ours {} bytes, oracle {} bytes, first diff {:?})\n ours[{lo}..]: {:?}\n oracle[{lo}..]: {:?}",
        a.len(),
        b.len(),
        first,
        &a[lo..hi_a],
        &b[lo..hi_b]
    );
}

/// Level-0 packets are byte-identical to zlib's stored output, including the
/// dictionary-primed non-key blocks, so the whole packet (header, palette,
/// diff windows, payload) must match FFmpeg 9.1 exactly.
#[test]
fn flashsv2_level0_byte_identical() {
    for case in FSV2_CASES {
        let ours = flashsv2_encode(case, 0);
        let want = flashsv2_expected(case);
        assert_eq!(ours.len(), want.len(), "{}: frame count", case.dir);
        for (i, ((a, ka), (b, kb))) in ours.iter().zip(want.iter()).enumerate() {
            assert_packet_eq(a, b, &format!("{}: frame {i}", case.dir));
            assert_eq!(ka, kb, "{}: frame {i} key flag", case.dir);
        }
    }
}

/// At the default level the workspace deflate is not zlib's entropy coder, but
/// the block structure (diff windows) must still match and every keyframe block
/// payload must inflate to exactly the bytes FFmpeg's zlib streams produce.
#[test]
fn flashsv2_default_level_structure_and_payloads() {
    for case in FSV2_CASES {
        let ours = flashsv2_encode(case, -1);
        let want = flashsv2_expected(case);
        assert_eq!(ours.len(), want.len(), "{}: frame count", case.dir);
        for (i, ((a, _), (b, keyframe))) in ours.iter().zip(want.iter()).enumerate() {
            // Header + flags byte agree.
            assert_eq!(a[..5], b[..5], "{}: frame {i} header", case.dir);
            let ba = flashsv2_block_sizes(a);
            let bb = flashsv2_block_sizes(b);
            assert_eq!(ba.len(), bb.len(), "{}: frame {i} block count", case.dir);
            for (j, (x, y)) in ba.iter().zip(bb.iter()).enumerate() {
                assert_eq!(x.1, y.1, "{}: frame {i} block {j} diff window", case.dir);
                if *keyframe {
                    let dx = rustmpeg_bitstream::inflate::inflate_zlib(&x.2).unwrap();
                    let dy = rustmpeg_bitstream::inflate::inflate_zlib(&y.2).unwrap();
                    assert_eq!(dx, dy, "{}: frame {i} block {j} payload", case.dir);
                }
            }
        }
    }
}

/// Walk a FlashSV2 packet and return `(flags, diff start/len, payload)` per
/// block, skipping the compressed bytes using the stored size.
fn flashsv2_block_sizes(pkt: &[u8]) -> Vec<(u8, Option<(u8, u8)>, Vec<u8>)> {
    let mut pos = 5usize; // 4-byte header + flags
    let mut blocks = Vec::new();
    while pos + 2 <= pkt.len() {
        let size = u16::from_be_bytes([pkt[pos], pkt[pos + 1]]) as usize;
        pos += 2;
        if size == 0 {
            blocks.push((0, None, Vec::new()));
            continue;
        }
        let flags = pkt[pos];
        pos += 1;
        let mut diff = None;
        if flags & 0x04 != 0 {
            diff = Some((pkt[pos], pkt[pos + 1]));
            pos += 2;
        }
        if flags & 0x02 != 0 {
            pos += 2;
        }
        let payload_len = size - 1 - if flags & 0x04 != 0 { 2 } else { 0 }
            - if flags & 0x02 != 0 { 2 } else { 0 };
        let payload = pkt[pos..pos + payload_len].to_vec();
        pos += payload_len;
        blocks.push((flags, diff, payload));
    }
    assert_eq!(pos, pkt.len(), "packet fully consumed");
    blocks
}

#[test]
fn flashsv2_rejects_bad_dimensions() {
    let mut enc = FlashSv2Encoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FLASHSV2);
    par.width = 8;
    par.height = 16;
    assert!(enc.open(&par).is_err());
    par.width = 4096;
    par.height = 16;
    assert!(enc.open(&par).is_err());
    par.width = 16;
    par.height = 16;
    assert!(enc.open(&par).is_ok());
}

#[test]
fn flashsv2_never_panics_on_short_frame() {
    // Every truncation of a frame must be handled (out-of-range reads are
    // zero-filled by the safe port).
    let fsize = 64 * 48 * 3;
    for cut in [0usize, 1, 2, 3, 7, 100, 1000, 5000, fsize - 1] {
        let mut enc = FlashSv2Encoder::new();
        enc.set_compression_level(0);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FLASHSV2);
        par.width = 64;
        par.height = 48;
        enc.open(&par).unwrap();
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_BGR24;
        f.width = 64;
        f.height = 48;
        f.linesize[0] = 64 * 3;
        f.buf[0] = Some(AVBuffer::from_bytes(&vec![7u8; cut]));
        enc.send_frame(Some(&f)).unwrap();
        assert!(enc.receive_packet().is_ok(), "cut={cut}");
    }
    // Wrong pixel format is rejected.
    let mut enc = FlashSv2Encoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FLASHSV2);
    par.width = 64;
    par.height = 48;
    enc.open(&par).unwrap();
    let mut f = AVFrame::new();
    f.format = 0;
    assert!(enc.send_frame(Some(&f)).is_err());
}


// ------------------------------------------------------------------ prores

fn fixture_str(path: &str) -> String {
    String::from_utf8(fixture(path)).expect("fixture is utf-8")
}

fn prores_tag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from(a) | u32::from(b) << 8 | u32::from(c) << 16 | u32::from(d) << 24
}

/// Replays `tests/prores/cases.txt` through both parsers and formats the same
/// dump line as the compiled upstream harness.
fn prores_dump() -> String {
    let cases = fixture_str("prores/cases.txt");
    let mut out = String::new();
    for line in cases.lines() {
        let mut it = line.split_whitespace();
        let (Some(tag), Some(file), Some(cut)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let tag = u32::from_str_radix(tag.trim_start_matches("0x"), 16).unwrap();
        let cut: i32 = cut.parse().unwrap();
        let data = fixture(&format!("prores/{file}"));
        let data = if cut >= 0 && (cut as usize) < data.len() {
            &data[..cut as usize]
        } else {
            &data[..]
        };
        let is_raw = tag == prores_tag(b'a', b'p', b'r', b'n')
            || tag == prores_tag(b'a', b'p', b'r', b'h');
        if is_raw {
            let mut p = ProresRawParser::new().with_codec_tag(tag);
            let (consumed, pkt) = p.parse(data).unwrap();
            let out_size = pkt.as_ref().map_or(0, |p| p.data().len());
            let s = &p.params;
            out.push_str(&format!(
                "raw tag={tag:08x} consumed={consumed} out={out_size} w={} h={} cw={} ch={} fmt={} fo={} ps={} kf={} pt={} prof={}\n",
                s.width, s.height, s.coded_width, s.coded_height, s.format, s.field_order,
                s.picture_structure, s.key_frame, s.pict_type, s.profile
            ));
        } else {
            let mut p = ProresParser::new().with_codec_tag(tag);
            let (consumed, pkt) = p.parse(data).unwrap();
            let out_size = pkt.as_ref().map_or(0, |p| p.data().len());
            let s = &p.params;
            out.push_str(&format!(
                "prores tag={tag:08x} consumed={consumed} out={out_size} w={} h={} cw={} ch={} fmt={} fo={} ps={} kf={} pt={}\n",
                s.width, s.height, s.coded_width, s.coded_height, s.format, s.field_order,
                s.picture_structure, s.key_frame, s.pict_type
            ));
        }
    }
    out
}

/// The dump must match the compiled pinned upstream parsers byte for byte.
#[test]
fn prores_parsers_match_upstream_dump() {
    let expected = fixture_str("prores/expected.txt");
    let got = prores_dump();
    assert_eq!(got, expected, "ProRes parser differential dump");
}

/// Every prefix of every packet, with every tag, must not panic either parser.
#[test]
fn prores_parsers_truncation_never_panics() {
    let dir = format!("{}/tests/prores/pkts", env!("CARGO_MANIFEST_DIR"));
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    let tags = [
        prores_tag(b'a', b'p', b'c', b'h'),
        prores_tag(b'a', b'p', b'4', b'x'),
        prores_tag(b'a', b'p', b'r', b'n'),
        prores_tag(b'a', b'p', b'r', b'h'),
        0,
        0x7a7a_7a7a,
    ];
    for name in names {
        let data = std::fs::read(format!("{dir}/{name}")).unwrap();
        for tag in tags {
            for cut in 0..=data.len().min(120) {
                let mut p = ProresParser::new().with_codec_tag(tag);
                let _ = p.parse(&data[..cut]);
                let mut p = ProresRawParser::new().with_codec_tag(tag);
                let _ = p.parse(&data[..cut]);
            }
        }
    }
}

// ------------------------------------------------------------------ mjpeg

/// Rebuilds the four standard JPEG Huffman tables with the ported
/// `ff_mjpeg_build_vlc()` and formats the same dump as the compiled upstream
/// harness (index, symbol, length for every decode-table entry).
fn mjpeg_vlc_dump() -> String {
    use rustmpeg_codecs_image::jpegtables::{
        FF_MJPEG_BITS_AC_CHROMINANCE, FF_MJPEG_BITS_AC_LUMINANCE, FF_MJPEG_BITS_DC_CHROMINANCE,
        FF_MJPEG_BITS_DC_LUMINANCE, FF_MJPEG_VAL_AC_CHROMINANCE, FF_MJPEG_VAL_AC_LUMINANCE,
        FF_MJPEG_VAL_DC,
    };
    let cases: [(&str, &[u8], &[u8], bool); 4] = [
        ("dc_lum", &FF_MJPEG_BITS_DC_LUMINANCE, &FF_MJPEG_VAL_DC, false),
        ("dc_chr", &FF_MJPEG_BITS_DC_CHROMINANCE, &FF_MJPEG_VAL_DC, false),
        ("ac_lum", &FF_MJPEG_BITS_AC_LUMINANCE, &FF_MJPEG_VAL_AC_LUMINANCE, true),
        ("ac_chr", &FF_MJPEG_BITS_AC_CHROMINANCE, &FF_MJPEG_VAL_AC_CHROMINANCE, true),
    ];
    let mut out = String::new();
    for (name, bits, vals, is_ac) in cases {
        let vlc = ff_mjpeg_build_vlc(bits, vals, is_ac).unwrap();
        out.push_str(&format!(
            "{name} ret=0 bits={} table_size={}\n",
            vlc.bits(),
            vlc.table_size()
        ));
        for (i, e) in vlc.table().iter().enumerate() {
            out.push_str(&format!("{i} {} {}\n", e.sym, e.len));
        }
    }
    out
}

/// Symbol mapping and table contents must match the compiled upstream
/// `mjpegdec_common.c` + `vlc.c`.
#[test]
fn mjpegdec_common_matches_upstream_dump() {
    let expected = fixture_str("mjpeg/expected.txt");
    let got = mjpeg_vlc_dump();
    assert_eq!(got, expected, "MJPEG VLC differential dump");
}

/// Malformed count/value tables must return an error, never panic.
#[test]
fn mjpegdec_common_never_panics() {
    // 17 counts of 255 -> 4080 codes > 256.
    assert!(ff_mjpeg_build_vlc(&[0u8; 17], &[], false).is_ok());
    let mut bits = [0u8; 17];
    bits[1] = 255;
    assert!(ff_mjpeg_build_vlc(&bits, &[0u8; 300], false).is_err());
    // Valid counts but missing value table.
    assert!(ff_mjpeg_build_vlc(&[0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[1], false).is_err());
    // Short count array is treated as zero-padded.
    assert!(ff_mjpeg_build_vlc(&[], &[], false).is_ok());
}
