//! Batch 18 oracle tests: EXIF metadata (`exif.c`), CGA/EGA ROM data
//! (`cga_data.c`), the CRI parser (`cri_parser.c`) and the RW2 parser
//! (`rw2_parser.c`).
//!
//! Fixtures live under `tests/<codec>/`:
//! * `exif/` - EXIF/TIFF inputs (crafted + real TIFF fixtures) and the
//!   canonical dump produced by compiling the pinned upstream `exif.c`
//!   against a minimal FFmpeg 9.1 build (`av_exif_parse_buffer`,
//!   `av_exif_ifd_to_dict`, `av_exif_write`, clone/remove/set and the
//!   orientation matrix conversions). The Rust port must reproduce the dump
//!   byte for byte.
//! * `cga_data/` - palette and font-drawing vectors from the pinned upstream
//!   `cga_data.c` compiled with gcc.
//! * `cri_parser/` / `rw2_parser/` - packet sizes (and RW2 stream
//!   parameters) that FFmpeg 9.1's `cri_pipe` / `rw2_pipe` demuxer produced
//!   for the concatenated fixtures already present in `tests/cri/` and
//!   `tests/rw2/`.
//!
//! FFmpeg 9.1 was run with `-cpuflags 0`; no ffmpeg binary is needed at
//! test time.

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

use rustmpeg_codec_core::traits::Parser;
use rustmpeg_codecs_image::cga_data::{ff_draw_pc_font, FF_CGA_PALETTE, FF_EGA_PALETTE};
use rustmpeg_codecs_image::cri_parser::CriParser;
use rustmpeg_codecs_image::exif::{
    av_exif_clone_ifd, av_exif_get_tag_id, av_exif_get_tag_name, av_exif_ifd_to_dict,
    av_exif_matrix_to_orientation, av_exif_orientation_to_matrix, av_exif_parse_buffer,
    av_exif_remove_entry, av_exif_set_entry, av_exif_write, ff_exif_get_buffer,
    ff_exif_sanitize_ifd, AVDictionary, AvExifEntry, AvExifMetadata, ExifHeaderMode, ExifValue,
    AV_TIFF_SHORT,
};
use rustmpeg_codecs_image::rw2_parser::{Rw2Parser, Rw2ParserParams};
use rustmpeg_util::frame::{
    av_frame_new_side_data, frame_side_data, AVFrame,
};
use rustmpeg_util::AVBuffer;

fn fixture(path: &str) -> Vec<u8> {
    let p = format!("{}/tests/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("read {p}: {e}"))
}

fn fixture_str(path: &str) -> String {
    String::from_utf8(fixture(path)).expect("fixture is utf-8")
}

fn hex(data: &[u8]) -> String {
    if data.is_empty() {
        return "-".to_string();
    }
    let mut s = String::with_capacity(data.len() * 2);
    for b in data {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ------------------------------------------------------------------- EXIF

fn dump_ifd(ifd: &AvExifMetadata, indent: usize, out: &mut String) {
    for e in &ifd.entries {
        out.push_str(&format!(
            "{}E {:04x} {} {} {} ",
            " ".repeat(indent * 2),
            e.id,
            e.type_,
            e.count,
            e.ifd_offset
        ));
        out.push_str(&hex(&e.ifd_lead));
        out.push(' ');
        match &e.value {
            ExifValue::Ifd(sub) => {
                out.push_str("ifd\n");
                dump_ifd(sub, indent + 1, out);
                continue;
            }
            ExifValue::Uint(v) => {
                out.push('u');
                for &x in v.iter().take(e.count as usize) {
                    out.push_str(&format!(" {x}"));
                }
            }
            ExifValue::Sint(v) => {
                out.push('s');
                for &x in v.iter().take(e.count as usize) {
                    out.push_str(&format!(" {x}"));
                }
            }
            ExifValue::Rat(v) => {
                out.push('r');
                for r in v.iter().take(e.count as usize) {
                    out.push_str(&format!(" {}/{}", r.num, r.den));
                }
            }
            ExifValue::Dbl(v) => {
                out.push('d');
                for &x in v.iter().take(e.count as usize) {
                    out.push_str(&format!(" {:016x}", x.to_bits()));
                }
            }
            ExifValue::Str(v) => {
                out.push_str("t ");
                let n = v.len().min(e.count as usize + 1);
                out.push_str(&hex(&v[..n]));
            }
            ExifValue::Ubytes(v) => {
                out.push_str("b ");
                let n = v.len().min(e.count as usize);
                out.push_str(&hex(&v[..n]));
            }
            ExifValue::Sbytes(v) => {
                out.push_str("sb");
                for &x in v.iter().take(e.count as usize) {
                    out.push_str(&format!(" {x}"));
                }
            }
            ExifValue::None => {}
        }
        out.push('\n');
    }
}

fn dump_dict(dict: &AVDictionary, out: &mut String) {
    for (k, v) in dict.entries() {
        out.push_str(&format!("D {} {}\n", hex(k), hex(v)));
    }
}

fn dump_frame_case(data: &[u8], w: i32, h: i32, orientation: i32, out: &mut String) {
    out.push_str(&format!("F {w} {h} {orientation}\n"));
    let mut frame = AVFrame::default();
    frame.width = w;
    frame.height = h;

    if !data.is_empty() {
        if let Some(sd) = av_frame_new_side_data(&mut frame, frame_side_data::EXIF, data.len()) {
            sd.buf.as_mut_slice().copy_from_slice(data);
        }
    }
    if let Some(sd) =
        av_frame_new_side_data(&mut frame, frame_side_data::DISPLAYMATRIX, 9 * 4)
    {
        let mut m = [0i32; 9];
        av_exif_orientation_to_matrix(&mut m, orientation);
        let dst = sd.buf.as_mut_slice();
        for (i, v) in m.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
    }

    let mut ifd = AvExifMetadata::default();
    av_exif_parse_buffer(data, &mut ifd, ExifHeaderMode::TiffHeader);
    let ret = ff_exif_sanitize_ifd(&frame, &mut ifd);
    out.push_str(&format!("S {ret}\n"));
    dump_ifd(&ifd, 0, out);

    let mut buf: Option<AVBuffer> = None;
    let ret = ff_exif_get_buffer(&frame, &mut buf, ExifHeaderMode::TiffHeader);
    out.push_str(&format!("G {ret} "));
    match &buf {
        Some(b) => out.push_str(&format!("{}\n", hex(b.as_slice()))),
        None => out.push_str("-\n"),
    }
}

fn dump_case(name: &str, case_idx: usize, mode: ExifHeaderMode, data: &[u8], out: &mut String) {
    out.push_str(&format!("CASE {name}\n"));
    let mut ifd = AvExifMetadata::default();
    let ret = av_exif_parse_buffer(data, &mut ifd, mode);
    out.push_str(&format!("P {ret}\n"));
    dump_ifd(&ifd, 0, out);
    let mut dict = AVDictionary::new();
    av_exif_ifd_to_dict(&ifd, &mut dict);
    dump_dict(&dict, out);

    let mut buf: Option<AVBuffer> = None;
    let ret = av_exif_write(&ifd, &mut buf, ExifHeaderMode::TiffHeader);
    match &buf {
        Some(b) => {
            out.push_str(&format!("W {ret} {}\n", hex(b.as_slice())));
        }
        None => {
            out.push_str(&format!("W {ret} -\n"));
        }
    }
    if let Some(b) = &buf {
        let mut rt = AvExifMetadata::default();
        let rret = av_exif_parse_buffer(b.as_slice(), &mut rt, ExifHeaderMode::TiffHeader);
        out.push_str(&format!("R {rret}\n"));
        dump_ifd(&rt, 0, out);
    }

    let mut cl = av_exif_clone_ifd(&ifd);
    out.push_str("X 1\n");
    dump_ifd(&cl, 0, out);
    av_exif_remove_entry(&mut cl, 0x112, 0);
    av_exif_remove_entry(&mut cl, 0x100, 0);
    dump_ifd(&cl, 0, out);

    let sret = av_exif_set_entry(
        &mut ifd,
        0x1234,
        AV_TIFF_SHORT,
        2,
        None,
        0,
        ExifValue::Uint(vec![0x1234, 0xabcd]),
    );
    out.push_str(&format!("S {sret}\n"));
    dump_ifd(&ifd, 0, out);

    let w = if case_idx % 2 != 0 { 37 } else { 64 };
    let h = if case_idx % 3 != 0 { 23 } else { 48 };
    let orientation = (case_idx % 8) as i32 + 1;
    dump_frame_case(data, w, h, orientation, out);
}

fn exif_dump() -> String {
    let cases = fixture_str("exif/cases.txt");
    let dir = format!("{}/tests/exif", env!("CARGO_MANIFEST_DIR"));
    let mut out = String::new();
    for (case_idx, line) in cases.lines().enumerate() {
        let mut it = line.split_whitespace();
        let (Some(name), Some(mode), Some(file)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let mode = match mode.parse::<i32>().unwrap() {
            0 => ExifHeaderMode::TiffHeader,
            1 => ExifHeaderMode::AssumeLe,
            2 => ExifHeaderMode::AssumeBe,
            3 => ExifHeaderMode::TOff,
            4 => ExifHeaderMode::Exif00,
            other => panic!("bad mode {other}"),
        };
        let data = std::fs::read(format!("{dir}/{file}")).unwrap();
        dump_case(name, case_idx, mode, &data, &mut out);
    }
    for o in 0..=9i32 {
        let mut m = [7i32; 9];
        let ret = av_exif_orientation_to_matrix(&mut m, o);
        out.push_str(&format!("O {o} {ret}"));
        for v in m {
            out.push_str(&format!(" {v}"));
        }
        let back = if ret < 0 {
            -1
        } else {
            av_exif_matrix_to_orientation(&m)
        };
        out.push_str(&format!(" -> {back}\n"));
    }
    out
}

#[test]
fn exif_matches_upstream_c() {
    let expected = fixture_str("exif/expected.txt");
    let got = exif_dump();
    assert_eq!(got, expected, "EXIF differential dump");
}

#[test]
fn exif_tag_names_match_upstream() {
    assert_eq!(av_exif_get_tag_name(0x112), Some("Orientation"));
    assert_eq!(av_exif_get_tag_name(0x8769), Some("ExifIFD"));
    assert_eq!(av_exif_get_tag_name(0xffff), None);
    assert_eq!(av_exif_get_tag_id("Orientation"), 0x112);
    assert_eq!(av_exif_get_tag_id("GPSLatitude"), 0x02);
    assert_eq!(av_exif_get_tag_id("nope"), -1);
    assert_eq!(av_exif_get_tag_id(""), -1);
}

/// Truncated/garbage EXIF never panics; every prefix of every fixture is
/// parsed in every header mode.
#[test]
fn exif_truncation_never_panics() {
    let dir = format!("{}/tests/exif", env!("CARGO_MANIFEST_DIR"));
    let cases = fixture_str("exif/cases.txt");
    for line in cases.lines() {
        let mut it = line.split_whitespace();
        let (_name, _mode, file) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        let data = std::fs::read(format!("{dir}/{file}")).unwrap();
        for mode in [
            ExifHeaderMode::TiffHeader,
            ExifHeaderMode::AssumeLe,
            ExifHeaderMode::AssumeBe,
            ExifHeaderMode::TOff,
            ExifHeaderMode::Exif00,
        ] {
            for cut in 0..=data.len() {
                let mut ifd = AvExifMetadata::default();
                let _ = av_exif_parse_buffer(&data[..cut], &mut ifd, mode);
                let mut dict = AVDictionary::new();
                let _ = av_exif_ifd_to_dict(&ifd, &mut dict);
                let mut buf = None;
                let _ = av_exif_write(&ifd, &mut buf, mode);
            }
        }
    }
    // Deterministic garbage sweep.
    let mut seed = 0x1234_5678u32;
    for _ in 0..200 {
        let mut buf = vec![0u8; (seed % 97) as usize];
        for b in &mut buf {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *b = seed as u8;
        }
        let mut ifd = AvExifMetadata::default();
        let _ = av_exif_parse_buffer(&buf, &mut ifd, ExifHeaderMode::TiffHeader);
    }
}

// ------------------------------------------------------------------- CGA

#[test]
fn cga_palettes_match_upstream() {
    let text = fixture_str("cga_data/palettes.txt");
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("cga"));
    let cga: Vec<u32> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|t| u32::from_str_radix(t, 16).unwrap())
        .collect();
    assert_eq!(cga, FF_CGA_PALETTE.to_vec());
    assert_eq!(lines.next(), Some("ega"));
    let ega: Vec<u32> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|t| u32::from_str_radix(t, 16).unwrap())
        .collect();
    assert_eq!(ega, FF_EGA_PALETTE.to_vec());
}

#[test]
fn cga_font_drawing_matches_upstream() {
    let text = fixture_str("cga_data/font_vectors.txt");
    // Font: 256 glyphs x 16 rows of a deterministic pattern.
    let mut font = vec![0u8; 256 * 16];
    for (i, b) in font.iter_mut().enumerate() {
        *b = (i.wrapping_mul(37).wrapping_add(i >> 3)) as u8;
    }
    let mut cases = 0usize;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() != Some("font") {
            continue;
        }
        let linesize: i32 = it.next().unwrap().parse().unwrap();
        let font_height: i32 = it.next().unwrap().parse().unwrap();
        let ch: i32 = it.next().unwrap().parse().unwrap();
        let fg: i32 = it.next().unwrap().parse().unwrap();
        let bg: i32 = it.next().unwrap().parse().unwrap();
        let dst_size: usize = it.next().unwrap().parse().unwrap();
        let expected: Vec<u8> = it.map(|t| u8::from_str_radix(t, 16).unwrap()).collect();
        let mut dst = vec![0xAAu8; dst_size];
        ff_draw_pc_font(&mut dst, 0, linesize, &font, font_height, ch, fg, bg);
        assert_eq!(dst, expected, "case {cases}");
        cases += 1;
    }
    assert!(cases >= 20);
}

#[test]
fn cga_font_out_of_bounds_never_panics() {
    let font = [0u8; 32];
    let mut dst = [0u8; 16];
    // Font too short.
    ff_draw_pc_font(&mut dst, 0, 8, &font, 16, 0, 1, 0);
    // Destination too short.
    let mut dst = [0u8; 4];
    ff_draw_pc_font(&mut dst, 0, 8, &font, 16, 0, 1, 0);
    // Negative font height / huge char index.
    ff_draw_pc_font(&mut dst, 0, 8, &font, -1, 0, 1, 0);
    ff_draw_pc_font(&mut dst, 0, 8, &font, 16, i32::MAX, 1, 0);
}

// ------------------------------------------------------------------- Parsers

fn next_chunk_size(chunk: usize, data_len: usize) -> usize {
    if chunk == 0 { data_len.max(1) } else { chunk }
}

struct Lcg(u64);
impl Lcg {
    fn next_chunk(&mut self, max: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize % max.max(1)) + 1
    }
}

fn run_parser(parser: &mut dyn Parser, data: &[u8], chunk: usize, random: bool) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut lcg = Lcg(0x5eed_1234_abcd_0002);
    while pos < data.len() {
        let n = if random {
            lcg.next_chunk(9000)
        } else {
            next_chunk_size(chunk, data.len() - pos)
        };
        let n = n.max(1).min(data.len() - pos);
        let slice = &data[pos..pos + n];
        let mut retries = 0;
        loop {
            let (consumed, pkt) = parser.parse(slice).expect("parser must not return Err");
            if let Some(pkt) = pkt {
                out.push(pkt.data().to_vec());
            }
            if consumed > 0 {
                assert!(consumed <= slice.len(), "consumed {consumed} > {}", slice.len());
                pos += consumed;
                break;
            }
            retries += 1;
            assert!(retries < 8, "parser keeps consuming nothing");
        }
    }
    loop {
        let (consumed, pkt) = parser.parse(&[]).expect("parser must not return Err");
        let got_pkt = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        if consumed == 0 && !got_pkt {
            break;
        }
    }
    out
}

fn concat(dir: &str, ext: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}", env!("CARGO_MANIFEST_DIR"));
    let mut names: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(ext))
        .collect();
    names.sort();
    let mut data = Vec::new();
    for n in names {
        data.extend_from_slice(&std::fs::read(format!("{path}/{n}")).unwrap());
    }
    data
}

#[test]
fn cri_parser_matches_ffmpeg() {
    let data = concat("cri", ".cri");
    let expected: Vec<usize> = fixture_str("cri_parser/packets.txt")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').nth(1).unwrap().parse().unwrap())
        .collect();
    assert_eq!(expected.iter().sum::<usize>(), data.len());
    for &chunk in &[0usize, 1, 2, 3, 7, 64, 100, 512, 4096, 8192, 65536] {
        for &random in &[false, true] {
            let mut p = CriParser::new();
            let got = run_parser(&mut p, &data, chunk, random);
            let sizes: Vec<usize> = got.iter().map(Vec::len).collect();
            assert_eq!(sizes, expected, "cri chunk={chunk} random={random}");
            // The parser sets I / key / duration on every call.
            assert_eq!(p.pict_type, 1);
            assert_eq!(p.key_frame, 1);
            assert_eq!(p.duration, 1);
        }
    }
}

#[test]
fn rw2_parser_matches_ffmpeg() {
    let data = concat("rw2", ".rw2");
    let expected: Vec<usize> = fixture_str("rw2_parser/packets.txt")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect();
    assert_eq!(expected.iter().sum::<usize>(), data.len());
    for &chunk in &[0usize, 1, 2, 3, 7, 64, 100, 512, 4096, 8192, 65536] {
        for &random in &[false, true] {
            let mut p = Rw2Parser::new();
            let got = run_parser(&mut p, &data, chunk, random);
            let sizes: Vec<usize> = got.iter().map(Vec::len).collect();
            assert_eq!(sizes, expected, "rw2 chunk={chunk} random={random}");
        }
    }
}

#[test]
fn rw2_parser_params_match_ffmpeg() {
    let dir = format!("{}/tests/rw2", env!("CARGO_MANIFEST_DIR"));
    for line in fixture_str("rw2_parser/params.txt").lines() {
        let mut it = line.split_whitespace();
        let Some(name) = it.next() else { continue };
        let fields: Vec<&str> = it.next().unwrap().split(',').collect();
        let w: i32 = fields[0].parse().unwrap();
        let h: i32 = fields[1].parse().unwrap();
        let pix: &str = fields[2];
        let trc: &str = fields[3];
        let bpp: i32 = fields[4].parse().unwrap();
        let data = std::fs::read(format!("{dir}/{name}")).unwrap();
        let mut p = Rw2Parser::new();
        let (_consumed, _pkt) = p.parse(&data).unwrap();
        let expected = Rw2ParserParams {
            width: w,
            height: h,
            format: format_of(pix),
            color_trc: if trc == "linear" { 8 } else { 2 },
            bits_per_raw_sample: bpp,
        };
        assert_eq!(p.params, expected, "{name}");
    }
}

fn format_of(name: &str) -> i32 {
    match name {
        "bayer_rggb16le" => 145,
        "bayer_grbg16le" => 149,
        "bayer_gbrg16le" => 147,
        "bayer_bggr16le" => 143,
        other => panic!("unmapped pix_fmt {other}"),
    }
}

#[test]
fn parsers_truncation_never_panics() {
    for (dir, ext) in [("cri", ".cri"), ("rw2", ".rw2")] {
        let data = concat(dir, ext);
        for cut in 0..data.len().min(400) {
            let mut p = CriParser::new();
            let _ = p.parse(&data[..cut]);
            let mut p = Rw2Parser::new();
            let _ = p.parse(&data[..cut]);
            let mut p = CriParser::new();
            let _ = p.parse(&[]);
        }
    }
}

// ------------------------------------------------------------------- misc

#[test]
fn entry_kind_is_documented() {
    // Guard against silent enum drift in the public EXIF value type.
    let e = AvExifEntry::default();
    assert_eq!(e.value, ExifValue::None);
}
