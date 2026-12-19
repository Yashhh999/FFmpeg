//! Oracle batch 16: self-contained `libavcodec` video helper modules.
//!
//! Golden data was produced by compiling the FFmpeg release/9.1 C sources
//! (`h264_levels.c`, `h265_profile_level.c`, `atsc_a53.c`) with gcc 15.2.0 and
//! running deterministic harnesses over boundary inputs and pseudo-random
//! parameter sweeps. The committed tests never invoke C or ffmpeg: they
//! replay the embedded vectors against the Rust ports.
//!
//! File formats (one case per line):
//!
//! - `tests/h264_levels/h264_levels_golden.txt`:
//!   `p= br= fps= w= h= dpb= | NULL` or
//!   `... | name level_idc cs3f max_mbps max_fs max_dpb_mbs max_br max_cpb max_v_mv_r min_cr max_mvs_per_2mb`.
//! - `tests/h265_profile_level/h265_profile_level_golden.txt`:
//!   `sp= idc= tier= fl= cf= m= br= w= h= seg= tr= tc= dpb= | P=<name|NULL> L=<NULL|name ...>`,
//!   where `sp=NULL` denotes the NULL ptl, `cf` carries compatibility flags
//!   0..2 as bits and `m` carries the ten constraint flags in the order
//!   14bit,12bit,10bit,8bit,422,420,mono,intra,one_picture_only.
//! - `tests/atsc_a53/atsc_a53_golden.txt`: `parse size= rep= data=<hex>:`
//!   followed by one return code per repetition and `bufsz=<n> <hex>` or
//!   `buf=NULL`; and `sei n= pre= ret= sei= out=<hex|NULL>` from
//!   `ff_alloc_a53_sei`, where the frame side data (when `n >= 0`) is `n`
//!   bytes `0xa0, 0xa1, ...`.

// Golden values are unsigned bit patterns / int conversions compared as text.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::format_collect)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::doc_markdown)]

use rustmpeg_codecs_video::atsc_a53::{ff_alloc_a53_sei, ff_parse_a53_cc};
use rustmpeg_codecs_video::h264_levels::ff_h264_guess_level;
use rustmpeg_codecs_video::h265_profile_level::{
    ff_h265_get_profile, ff_h265_guess_level, H265RawProfileTierLevel, H265_LEVELS, H265_PROFILES,
};
use rustmpeg_util::frame::{
    av_frame_get_side_data, av_frame_new_side_data, frame_side_data, AVFrame,
};

fn asset(dir: &str, name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert!(b.len() % 2 == 0, "odd hex string {s}");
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

fn field<'a>(toks: &[&'a str], key: &str) -> &'a str {
    toks.iter()
        .find_map(|t| t.split_once('=').filter(|(k, _)| *k == key).map(|(_, v)| v))
        .unwrap_or_else(|| panic!("missing field {key}"))
}

// --------------------------------------------------------------- h264_levels

#[test]
fn h264_levels_matches_c() {
    let txt = asset("h264_levels", "h264_levels_golden.txt");
    let mut cases = 0usize;
    let mut table_lines = 0usize;
    for line in txt.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("T ") {
            // Direct C table dump: all fields of h264_levels[i].
            let toks: Vec<&str> = rest.split(' ').collect();
            let idx: usize = toks[0].parse().unwrap();
            let l = &rustmpeg_codecs_video::h264_levels::H264_LEVELS[idx];
            let got = format!(
                "T {idx} {} {} {} {} {} {} {} {} {} {} {}",
                l.name,
                l.level_idc,
                l.constraint_set3_flag,
                l.max_mbps,
                l.max_fs,
                l.max_dpb_mbs,
                l.max_br,
                l.max_cpb,
                l.max_v_mv_r,
                l.min_cr,
                l.max_mvs_per_2mb
            );
            assert_eq!(got, line, "h264 table entry");
            table_lines += 1;
            continue;
        }
        let (input, output) = line.split_once(" | ").expect("separator");
        let toks: Vec<&str> = input.split(' ').collect();
        let p: i32 = field(&toks, "p").parse().unwrap();
        let br: i64 = field(&toks, "br").parse().unwrap();
        let fps: i32 = field(&toks, "fps").parse().unwrap();
        let w: i32 = field(&toks, "w").parse().unwrap();
        let h: i32 = field(&toks, "h").parse().unwrap();
        let dpb: i32 = field(&toks, "dpb").parse().unwrap();

        let got = match ff_h264_guess_level(p, br, fps, w, h, dpb) {
            None => "NULL".to_string(),
            Some(l) => format!(
                "{} {} {} {} {} {} {} {} {} {} {}",
                l.name,
                l.level_idc,
                l.constraint_set3_flag,
                l.max_mbps,
                l.max_fs,
                l.max_dpb_mbs,
                l.max_br,
                l.max_cpb,
                l.max_v_mv_r,
                l.min_cr,
                l.max_mvs_per_2mb
            ),
        };
        assert_eq!(got, output, "h264 case: {line}");
        cases += 1;
    }
    assert_eq!(table_lines, 21, "h264 level table entries");
    assert!(cases > 4000, "only {cases} h264 cases");
}

// -------------------------------------------------------- h265_profile_level

fn ptl_from_fields(toks: &[&str]) -> Option<H265RawProfileTierLevel> {
    if field(toks, "sp") == "NULL" {
        return None;
    }
    let sp: u8 = field(toks, "sp").parse().unwrap();
    let idc: u8 = field(toks, "idc").parse().unwrap();
    let tier: u8 = field(toks, "tier").parse().unwrap();
    let fl: u8 = field(toks, "fl").parse().unwrap();
    let cf: u8 = field(toks, "cf").parse().unwrap();
    let m: u16 = field(toks, "m").parse().unwrap();

    let mut flags = [0u8; 32];
    flags[0] = cf & 1;
    flags[1] = (cf >> 1) & 1;
    flags[2] = (cf >> 2) & 1;

    Some(H265RawProfileTierLevel {
        general_profile_space: sp,
        general_tier_flag: tier,
        general_profile_idc: idc,
        general_profile_compatibility_flag: flags,
        general_max_14bit_constraint_flag: (m & 1) as u8,
        general_max_12bit_constraint_flag: ((m >> 1) & 1) as u8,
        general_max_10bit_constraint_flag: ((m >> 2) & 1) as u8,
        general_max_8bit_constraint_flag: ((m >> 3) & 1) as u8,
        general_max_422chroma_constraint_flag: ((m >> 4) & 1) as u8,
        general_max_420chroma_constraint_flag: ((m >> 5) & 1) as u8,
        general_max_monochrome_constraint_flag: ((m >> 6) & 1) as u8,
        general_intra_constraint_flag: ((m >> 7) & 1) as u8,
        general_one_picture_only_constraint_flag: ((m >> 8) & 1) as u8,
        general_lower_bit_rate_constraint_flag: fl,
    })
}

#[test]
fn h265_profile_level_matches_c() {
    let txt = asset("h265_profile_level", "h265_profile_level_golden.txt");
    let mut cases = 0usize;
    let mut table_lines = 0usize;
    for line in txt.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("TL ") {
            let toks: Vec<&str> = rest.split(' ').collect();
            let idx: usize = toks[0].parse().unwrap();
            let l = &H265_LEVELS[idx];
            let got = format!(
                "TL {idx} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                l.name,
                l.level_idc,
                l.max_luma_ps,
                l.max_cpb_main,
                l.max_cpb_high,
                l.max_slice_segments_per_picture,
                l.max_tile_rows,
                l.max_tile_cols,
                l.max_luma_sr,
                l.max_br_main,
                l.max_br_high,
                l.min_cr_base_main,
                l.min_cr_base_high
            );
            assert_eq!(got, line, "h265 level table entry");
            table_lines += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("TP ") {
            // `TP idx profile ht max14 max12 max10 max8 422 420 mono intra
            //  onepic lower cpbvcl cpbnal fcf mincr maxdpb name` (name last).
            let toks: Vec<&str> = rest.splitn(19, ' ').collect();
            let idx: usize = toks[0].parse().unwrap();
            let d = &H265_PROFILES[idx];
            let got = format!(
                "TP {idx} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {:08x} {:08x} {} {}",
                d.profile_idc,
                d.high_throughput,
                d.max_14bit,
                d.max_12bit,
                d.max_10bit,
                d.max_8bit,
                d.max_422chroma,
                d.max_420chroma,
                d.max_monochrome,
                d.intra,
                d.one_picture_only,
                d.lower_bit_rate,
                d.cpb_vcl_factor,
                d.cpb_nal_factor,
                d.format_capability_factor.to_bits(),
                d.min_cr_scale_factor.to_bits(),
                d.max_dpb_pic_buf,
                d.name
            );
            assert_eq!(got, line, "h265 profile table entry");
            table_lines += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("PR ") {
            let toks: Vec<&str> = rest.split(' ').collect();
            let idx: usize = toks[0].parse().unwrap();
            let want: i32 = toks[1].parse().unwrap();
            let d = &H265_PROFILES[idx];
            let mut p = H265RawProfileTierLevel {
                general_profile_space: 0,
                general_tier_flag: 0,
                general_profile_idc: d.profile_idc,
                general_profile_compatibility_flag: [0; 32],
                general_max_14bit_constraint_flag: 0,
                general_max_12bit_constraint_flag: 0,
                general_max_10bit_constraint_flag: 0,
                general_max_8bit_constraint_flag: 0,
                general_max_422chroma_constraint_flag: 0,
                general_max_420chroma_constraint_flag: 0,
                general_max_monochrome_constraint_flag: 0,
                general_intra_constraint_flag: 0,
                general_one_picture_only_constraint_flag: 0,
                general_lower_bit_rate_constraint_flag: 0,
            };
            p.general_profile_compatibility_flag[d.profile_idc as usize] = 1;
            p.general_max_14bit_constraint_flag = if d.max_14bit < 2 { d.max_14bit } else { 0 };
            p.general_max_12bit_constraint_flag = if d.max_12bit < 2 { d.max_12bit } else { 0 };
            p.general_max_10bit_constraint_flag = if d.max_10bit < 2 { d.max_10bit } else { 0 };
            p.general_max_8bit_constraint_flag = if d.max_8bit < 2 { d.max_8bit } else { 0 };
            p.general_max_422chroma_constraint_flag = if d.max_422chroma < 2 {
                d.max_422chroma
            } else {
                0
            };
            p.general_max_420chroma_constraint_flag = if d.max_420chroma < 2 {
                d.max_420chroma
            } else {
                0
            };
            p.general_max_monochrome_constraint_flag = if d.max_monochrome < 2 {
                d.max_monochrome
            } else {
                0
            };
            p.general_intra_constraint_flag = if d.intra < 2 { d.intra } else { 0 };
            p.general_one_picture_only_constraint_flag = if d.one_picture_only < 2 {
                d.one_picture_only
            } else {
                0
            };
            p.general_lower_bit_rate_constraint_flag = if d.lower_bit_rate < 2 {
                d.lower_bit_rate
            } else {
                0
            };

            let got = ff_h265_get_profile(&p)
                .and_then(|g| H265_PROFILES.iter().position(|x| std::ptr::eq(x, g)))
                .map_or(-1i32, |v| v as i32);
            assert_eq!(got, want, "h265 profile round-trip {idx}");
            table_lines += 1;
            continue;
        }
        let (input, output) = line.split_once(" | ").expect("separator");
        let toks: Vec<&str> = input.split(' ').collect();
        let ptl = ptl_from_fields(&toks);
        let br: i64 = field(&toks, "br").parse().unwrap();
        let w: i32 = field(&toks, "w").parse().unwrap();
        let h: i32 = field(&toks, "h").parse().unwrap();
        let seg: i32 = field(&toks, "seg").parse().unwrap();
        let tr: i32 = field(&toks, "tr").parse().unwrap();
        let tc: i32 = field(&toks, "tc").parse().unwrap();
        let dpb: i32 = field(&toks, "dpb").parse().unwrap();

        let prof = ptl.as_ref().and_then(ff_h265_get_profile);
        let lvl = ff_h265_guess_level(ptl.as_ref(), br, w, h, seg, tr, tc, dpb);

        let got_p = prof.map_or("NULL".to_string(), |p| p.name.to_string());
        let got_l = match lvl {
            None => "NULL".to_string(),
            Some(l) => format!(
                "{} {} {} {} {} {} {} {} {} {} {} {} {}",
                l.name,
                l.level_idc,
                l.max_luma_ps,
                l.max_cpb_main,
                l.max_cpb_high,
                l.max_slice_segments_per_picture,
                l.max_tile_rows,
                l.max_tile_cols,
                l.max_luma_sr,
                l.max_br_main,
                l.max_br_high,
                l.min_cr_base_main,
                l.min_cr_base_high
            ),
        };
        assert_eq!(format!("P={got_p} L={got_l}"), output, "h265 case: {line}");
        cases += 1;
    }
    assert_eq!(table_lines, 13 + 36 + 36, "h265 table/round-trip lines");
    assert!(cases > 4000, "only {cases} h265 cases");
}

// ------------------------------------------------------------------ atsc_a53

#[test]
fn atsc_a53_matches_c() {
    let txt = asset("atsc_a53", "atsc_a53_golden.txt");
    let mut parse_cases = 0usize;
    let mut sei_cases = 0usize;

    for line in txt.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("parse ") {
            let (head, tail) = rest.split_once(": ").expect("parse separator");
            let toks: Vec<&str> = head.split(' ').collect();
            let size: i32 = field(&toks, "size").parse().unwrap();
            let rep: usize = field(&toks, "rep").parse().unwrap();
            let data = unhex(field(&toks, "data"));

            // A negative C size means the pointer is not dereferenced: replay
            // with an empty slice (the port checks `data.len() < 3` first).
            let slice: &[u8] = if size < 0 {
                &[]
            } else {
                &data[..(size as usize).min(data.len())]
            };

            let tail_toks: Vec<&str> = tail.split(' ').collect();
            let expect_rets: Vec<i32> = tail_toks[..rep]
                .iter()
                .map(|t| t.parse().unwrap())
                .collect();

            let mut pbuf = None;
            let mut got_rets = Vec::with_capacity(rep);
            for _ in 0..rep {
                got_rets.push(ff_parse_a53_cc(&mut pbuf, slice));
            }
            assert_eq!(got_rets, expect_rets, "a53 rets: {line}");

            let expect_buf = if tail_toks[rep] == "buf=NULL" {
                None
            } else {
                let sz: usize = tail_toks[rep]
                    .strip_prefix("bufsz=")
                    .expect("bufsz")
                    .parse()
                    .unwrap();
                let bytes = unhex(tail_toks[rep + 1]);
                assert_eq!(bytes.len(), sz);
                Some(bytes)
            };
            match (&pbuf, expect_buf) {
                (None, None) => {}
                (Some(b), Some(e)) => assert_eq!(b.data(), &e[..], "a53 buffer: {line}"),
                _ => panic!("a53 buffer presence mismatch: {line}"),
            }
            parse_cases += 1;
        } else if let Some(rest) = line.strip_prefix("sei ") {
            let toks: Vec<&str> = rest.split(' ').collect();
            let n: i32 = field(&toks, "n").parse().unwrap();
            let pre: usize = field(&toks, "pre").parse().unwrap();
            let exp_ret: i32 = field(&toks, "ret").parse().unwrap();
            let exp_sei: usize = field(&toks, "sei").parse().unwrap();
            let exp_out = field(&toks, "out");

            let mut frame = AVFrame::new();
            if n >= 0 {
                let sd = av_frame_new_side_data(&mut frame, frame_side_data::A53_CC, n as usize)
                    .expect("side data");
                for (i, b) in sd.buf.as_mut_slice().iter_mut().enumerate() {
                    *b = 0xa0u8.wrapping_add(i as u8);
                }
                assert!(av_frame_get_side_data(&frame, frame_side_data::A53_CC).is_some());
            }

            let mut out = None;
            // C initialises sei_size to 12345 and ff_alloc_a53_sei only writes
            // it when the frame carries side data.
            let mut sei = 12345usize;
            let ret = ff_alloc_a53_sei(
                if n >= 0 { Some(&frame) } else { None },
                pre,
                &mut out,
                &mut sei,
            );
            assert_eq!(ret, exp_ret, "sei ret: {line}");
            assert_eq!(sei, exp_sei, "sei size: {line}");
            match out {
                None => assert_eq!(exp_out, "NULL", "sei out: {line}"),
                Some(v) => assert_eq!(hex(&v), exp_out, "sei out: {line}"),
            }
            sei_cases += 1;
        } else {
            panic!("unrecognised golden line: {line}");
        }
    }
    assert!(parse_cases > 100, "only {parse_cases} a53 parse cases");
    assert!(sei_cases > 10, "only {sei_cases} a53 sei cases");
}

// ------------------------------------------------------------------ jrevdct

fn h16s(s: &str) -> Vec<i16> {
    s.split(' ')
        .map(|t| u16::from_str_radix(t, 16).unwrap() as i16)
        .collect()
}

fn block64(v: &[i16]) -> [i16; 64] {
    assert_eq!(v.len(), 64, "expected 64 values");
    let mut b = [0i16; 64];
    b.copy_from_slice(v);
    b
}

fn render16(b: &[i16]) -> String {
    b.iter()
        .map(|v| format!("{:04x}", *v as u16))
        .collect::<Vec<_>>()
        .join(" ")
}

fn bytes_from_words(words: &[i16]) -> Vec<u8> {
    // The C harness dumped a byte buffer as native little-endian int16 words.
    let mut out = Vec::with_capacity(words.len() * 2);
    for w in words {
        out.push((*w as u16 & 0xff) as u8);
        out.push((*w as u16 >> 8) as u8);
    }
    out
}

fn words_from_bytes(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]) as i16)
        .collect()
}

#[test]
fn jrevdct_matches_c() {
    use rustmpeg_codecs_video::jrevdct::{
        ff_j_rev_dct, ff_j_rev_dct1, ff_j_rev_dct2, ff_j_rev_dct4, ff_jref_idct_add,
        ff_jref_idct_put,
    };

    let txt = asset("jrevdct", "jrevdct_golden.txt");
    let lines: Vec<&str> = txt.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(lines.len() % 9, 0);
    let mut cases = 0usize;

    for case in lines.chunks(9) {
        let (tag_in, vals_in) = case[0].split_once(' ').unwrap();
        let (tag_dst, vals_dst) = case[1].split_once(' ').unwrap();
        assert_eq!(tag_in, "in");
        assert_eq!(tag_dst, "dst");
        let input = block64(&h16s(vals_in));
        let dst = bytes_from_words(&h16s(vals_dst));
        assert_eq!(dst.len(), 128);

        let mut block = input;
        ff_j_rev_dct(&mut block);
        assert_eq!(case[2], format!("dct {}", render16(&block)), "ff_j_rev_dct");

        let mut block = input;
        ff_j_rev_dct4(&mut block);
        assert_eq!(
            case[3],
            format!("dct4 {}", render16(&block)),
            "ff_j_rev_dct4"
        );

        let mut block = input;
        ff_j_rev_dct2(&mut block);
        assert_eq!(
            case[4],
            format!("dct2 {}", render16(&block)),
            "ff_j_rev_dct2"
        );

        let mut block = input;
        ff_j_rev_dct1(&mut block);
        assert_eq!(
            case[5],
            format!("dct1 {}", render16(&block)),
            "ff_j_rev_dct1"
        );

        let (tag, _vals) = case[6].split_once(' ').unwrap();
        assert_eq!(tag, "put");
        let mut block = input;
        let mut dest = dst.clone();
        ff_jref_idct_put(&mut dest, 16, &mut block);
        assert_eq!(
            format!("put {}", render16(&words_from_bytes(&dest))),
            case[6],
            "{tag} dest"
        );
        assert_eq!(case[7], format!("putblk {}", render16(&block)), "put block");

        let (tag, _) = case[8].split_once(' ').unwrap();
        assert_eq!(tag, "add");
        let mut block = input;
        let mut dest = dst.clone();
        ff_jref_idct_add(&mut dest, 16, &mut block);
        assert_eq!(
            format!("add {}", render16(&words_from_bytes(&dest))),
            case[8],
            "add dest"
        );

        cases += 1;
    }
    assert!(cases > 150, "only {cases} jrevdct cases");
}

// ------------------------------------------------------- truncation / fuzz

#[test]
fn never_panics_on_arbitrary_input() {
    use rustmpeg_codecs_video::h264_levels::ff_h264_guess_level;
    use rustmpeg_codecs_video::h265_profile_level::ff_h265_guess_level;

    // Level guessers with extreme parameters (division/overflow corners).
    for &(w, h) in &[
        (i32::MIN, i32::MIN),
        (i32::MAX, i32::MAX),
        (i32::MIN, i32::MAX),
        (65_536 * 16, 65_536 * 16),
        (-1, -1),
    ] {
        for &p in &[0, 66, 100, 255] {
            let _ = ff_h264_guess_level(p, i64::MIN, i32::MIN, w, h, i32::MAX);
            let _ = ff_h264_guess_level(p, i64::MAX, i32::MAX, w, h, i32::MIN);
        }
        let _ = ff_h265_guess_level(None, i64::MIN, w, h, i32::MAX, i32::MAX, i32::MAX, i32::MAX);
        let _ = ff_h265_guess_level(None, i64::MAX, w, h, i32::MIN, i32::MIN, i32::MIN, i32::MIN);
    }

    // ff_parse_a53_cc over every truncation of a valid payload and over
    // arbitrary bytes: never panic, never read past the slice.
    let mut st = 0x1234_5678u32;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    let mut pbuf = None;
    for len in 0..64usize {
        let buf: Vec<u8> = (0..len).map(|_| (rnd() >> 24) as u8).collect();
        let _ = ff_parse_a53_cc(&mut pbuf, &buf);
        // truncation of a structurally valid header
        let mut valid = vec![0x03, 0x45, 0xff];
        valid.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xff]);
        let _ = ff_parse_a53_cc(&mut pbuf, &valid[..len.min(valid.len())]);
    }

    // ff_alloc_a53_sei with side data of every small size and prefix.
    for n in 0..40usize {
        let mut frame = AVFrame::new();
        let sd = av_frame_new_side_data(&mut frame, frame_side_data::A53_CC, n).unwrap();
        for (i, b) in sd.buf.as_mut_slice().iter_mut().enumerate() {
            *b = (i * 37) as u8;
        }
        for pre in 0..8usize {
            let mut out = None;
            let mut sei = 0usize;
            assert_eq!(ff_alloc_a53_sei(Some(&frame), pre, &mut out, &mut sei), 0);
            assert_eq!(out.unwrap().len(), pre + sei);
        }
    }
}

