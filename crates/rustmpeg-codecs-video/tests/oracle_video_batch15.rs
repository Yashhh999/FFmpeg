//! Oracle batch 15: self-contained `libavcodec` video transform/util modules.
//!
//! Golden data was produced by compiling the FFmpeg release/9.1 C sources
//! (`av1_levels.c`, `dctref.c`, `faandct.c`, `faanidct.c`) with gcc 16
//! (x86-64) and running deterministic harnesses over pseudo-random and
//! boundary inputs. The committed tests never invoke C or ffmpeg: they replay
//! the embedded vectors against the Rust ports.
//!
//! File formats (one record per line, whitespace separated):
//!
//! - `tests/av1_levels/levels_golden.txt`:
//!   - `T name idx pic h v display decode header main high main_cr high_cr tiles cols`
//!     (floats as `%08x` bit patterns).
//!   - `G bitrate_hi bitrate_lo tier w h tiles cols fps_bits name`
//!   - `E table_idx tier bitrate w h result_idx result_tiles name`
//! - `tests/dctref/dctref_golden.txt`:
//!   - `C` followed by 64 `%016llx` coefficient bit patterns;
//!   - `IN|FD|ID|FI` followed by 64 `%04x` int16 values.
//! - `tests/faandct/faandct_golden.txt`:
//!   - `IN|D8|D2` followed by 64 `%04x` int16 values.
//! - `tests/faanidct/faanidct_golden.txt`: repeating
//!   `IN`, `ID`, `DE`, `AD`, `DE`, `PU` records; `IN`/`ID` are 64 int16
//!   values, `DE`/`AD`/`PU` are the visible 8x8 of a 16-byte-stride buffer.

// Golden values are int16/uint8 bit patterns compared as hex text.
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::doc_markdown)]

use rustmpeg_codecs_video::av1_levels::{AV1_LEVELS, ff_av1_guess_level};
use rustmpeg_codecs_video::dctref::{coefficients, ff_ref_dct_init, ff_ref_fdct, ff_ref_idct};
use rustmpeg_codecs_video::faandct::{ff_faandct, ff_faandct248};
use rustmpeg_codecs_video::faanidct::{ff_faanidct, ff_faanidct_add, ff_faanidct_put};

fn asset(dir: &str, name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    String::from_utf8(
        std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())),
    )
    .unwrap()
}

fn hex16(s: &str) -> i16 {
    u16::from_str_radix(s, 16).unwrap() as i16
}

fn hex8(s: &str) -> u8 {
    u8::from_str_radix(s, 16).unwrap()
}

fn block16(rec: &[&str]) -> [i16; 64] {
    assert_eq!(rec.len(), 65, "expected 64 values, got {}", rec.len() - 1);
    let mut out = [0i16; 64];
    for (i, v) in rec[1..].iter().enumerate() {
        out[i] = hex16(v);
    }
    out
}

fn block8(rec: &[&str]) -> [u8; 64] {
    assert_eq!(rec.len(), 65, "expected 64 values, got {}", rec.len() - 1);
    let mut out = [0u8; 64];
    for (i, v) in rec[1..].iter().enumerate() {
        out[i] = hex8(v);
    }
    out
}

fn render_block16(b: &[i16; 64]) -> String {
    b.iter()
        .map(|v| format!("{:04x}", *v as u16))
        .collect::<Vec<_>>()
        .join(" ")
}

fn render_block8(b: &[u8; 64]) -> String {
    b.iter()
        .map(|v| format!("{v:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn visible8(dest: &[u8], stride: usize) -> [u8; 64] {
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            out[y * 8 + x] = dest[y * stride + x];
        }
    }
    out
}

// ------------------------------------------------------------ av1_levels

#[test]
fn av1_levels_table_matches_upstream_c() {
    let txt = asset("av1_levels", "levels_golden.txt");
    let mut seen = 0usize;
    for line in txt.lines() {
        if !line.starts_with("T ") {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        // T name idx pic h v display decode header main high main_cr high_cr tiles cols
        assert_eq!(f.len(), 15, "bad T record: {line}");
        let l = &AV1_LEVELS[seen];
        assert_eq!(l.name, f[1], "entry {seen} name");
        assert_eq!(
            u32::from(l.level_idx),
            f[2].parse::<u32>().unwrap(),
            "entry {seen} level_idx"
        );
        assert_eq!(
            l.max_pic_size,
            f[3].parse::<u32>().unwrap(),
            "entry {seen} max_pic_size"
        );
        assert_eq!(
            l.max_h_size,
            f[4].parse::<u32>().unwrap(),
            "entry {seen} max_h_size"
        );
        assert_eq!(
            l.max_v_size,
            f[5].parse::<u32>().unwrap(),
            "entry {seen} max_v_size"
        );
        assert_eq!(
            l.max_display_rate,
            f[6].parse::<u64>().unwrap(),
            "entry {seen} max_display_rate"
        );
        assert_eq!(
            l.max_decode_rate,
            f[7].parse::<u64>().unwrap(),
            "entry {seen} max_decode_rate"
        );
        assert_eq!(
            l.max_header_rate,
            f[8].parse::<u32>().unwrap(),
            "entry {seen} max_header_rate"
        );
        assert_eq!(
            l.main_mbps.to_bits(),
            u32::from_str_radix(f[9], 16).unwrap(),
            "entry {seen} main_mbps"
        );
        assert_eq!(
            l.high_mbps.to_bits(),
            u32::from_str_radix(f[10], 16).unwrap(),
            "entry {seen} high_mbps"
        );
        assert_eq!(
            l.main_cr,
            f[11].parse::<u32>().unwrap(),
            "entry {seen} main_cr"
        );
        assert_eq!(
            l.high_cr,
            f[12].parse::<u32>().unwrap(),
            "entry {seen} high_cr"
        );
        assert_eq!(
            l.max_tiles,
            f[13].parse::<u32>().unwrap(),
            "entry {seen} max_tiles"
        );
        assert_eq!(
            l.max_tile_cols,
            f[14].parse::<u32>().unwrap(),
            "entry {seen} max_tile_cols"
        );
        seen += 1;
    }
    assert_eq!(seen, AV1_LEVELS.len(), "table entry count");
}

#[test]
fn av1_levels_guess_matches_upstream_c() {
    let txt = asset("av1_levels", "levels_golden.txt");
    let mut g = 0usize;
    let mut e = 0usize;
    for line in txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "G" => {
                // G bitrate_hi bitrate_lo tier w h tiles cols fps_bits name
                assert_eq!(f.len(), 10, "bad G record: {line}");
                let hi = f[1].parse::<i64>().unwrap();
                let lo = f[2].parse::<i64>().unwrap();
                let bitrate = (hi << 32) | (lo & 0xffff_ffff);
                let got = ff_av1_guess_level(
                    bitrate,
                    f[3].parse().unwrap(),
                    f[4].parse().unwrap(),
                    f[5].parse().unwrap(),
                    f[6].parse().unwrap(),
                    f[7].parse().unwrap(),
                    f32::from_bits(u32::from_str_radix(f[8], 16).unwrap()),
                );
                let want = f[9];
                let name = got.map_or("none", |l| l.name);
                assert_eq!(name, want, "G case {g}: {line}");
                g += 1;
            }
            "E" => {
                // E table_idx tier bitrate w h result_idx result_tiles name
                assert_eq!(f.len(), 9, "bad E record: {line}");
                let got = ff_av1_guess_level(
                    f[3].parse().unwrap(),
                    f[2].parse().unwrap(),
                    f[4].parse().unwrap(),
                    f[5].parse().unwrap(),
                    AV1_LEVELS[f[1].parse::<usize>().unwrap()].max_tiles as i32,
                    AV1_LEVELS[f[1].parse::<usize>().unwrap()].max_tile_cols as i32,
                    30.0,
                );
                let want_idx: i32 = f[6].parse().unwrap();
                assert_eq!(
                    got.map_or(-1, |l| i32::from(l.level_idx)),
                    want_idx,
                    "E case {e}: {line}"
                );
                let want_tiles: i32 = f[7].parse().unwrap();
                assert_eq!(
                    got.map_or(-1, |l| l.max_tiles as i32),
                    want_tiles,
                    "E case {e}: {line}"
                );
                let want_name = f[8];
                assert_eq!(
                    got.map_or("none", |l| l.name),
                    want_name,
                    "E case {e}: {line}"
                );
                e += 1;
            }
            _ => {}
        }
    }
    assert!(g > 1000, "expected many G cases, got {g}");
    assert!(e > 50, "expected many E cases, got {e}");
}

// ---------------------------------------------------------------- dctref

#[test]
fn dctref_matches_upstream_c() {
    let txt = asset("dctref", "dctref_golden.txt");
    ff_ref_dct_init();
    let mut cases = 0usize;
    for line in txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f[0] == "C" {
            let c = coefficients();
            for i in 0..64 {
                assert_eq!(
                    c[i].to_bits(),
                    u64::from_str_radix(f[1 + i], 16).unwrap(),
                    "coefficient {i}"
                );
            }
        }
    }
    // sequential pass: IN -> FD -> ID -> FI
    let mut pending: Option<[i16; 64]> = None;
    for line in txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "IN" => pending = Some(block16(&f)),
            "FD" => {
                let mut b = pending.unwrap();
                ff_ref_fdct(&mut b);
                assert_eq!(render_block16(&b), f[1..].join(" "), "FD mismatch");
            }
            "ID" => {
                let mut b = pending.unwrap();
                ff_ref_idct(&mut b);
                assert_eq!(render_block16(&b), f[1..].join(" "), "ID mismatch");
            }
            "FI" => {
                let mut b = pending.unwrap();
                ff_ref_fdct(&mut b);
                ff_ref_idct(&mut b);
                assert_eq!(render_block16(&b), f[1..].join(" "), "FI mismatch");
                pending = None;
                cases += 1;
            }
            _ => {}
        }
    }
    assert_eq!(cases, 24, "IN records");
}

// --------------------------------------------------------------- faandct

#[test]
fn faandct_matches_upstream_c() {
    let txt = asset("faandct", "faandct_golden.txt");
    let mut pending: Option<[i16; 64]> = None;
    let mut cases = 0usize;
    for line in txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "IN" => pending = Some(block16(&f)),
            "D8" => {
                let mut b = pending.unwrap();
                ff_faandct(&mut b);
                assert_eq!(render_block16(&b), f[1..].join(" "), "D8 mismatch");
            }
            "D2" => {
                let mut b = pending.unwrap();
                ff_faandct248(&mut b);
                assert_eq!(render_block16(&b), f[1..].join(" "), "D2 mismatch");
                pending = None;
                cases += 1;
            }
            _ => {}
        }
    }
    assert_eq!(cases, 24, "faandct cases");
}

// -------------------------------------------------------------- faanidct

#[test]
fn faanidct_matches_upstream_c() {
    let txt = asset("faanidct", "faanidct_golden.txt");
    let stride = 16usize;
    let mut block: Option<[i16; 64]> = None;
    let mut dest: Option<[u8; 128]> = None;
    let mut cases = 0usize;
    for line in txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "IN" => block = Some(block16(&f)),
            "ID" => {
                let mut b = block.unwrap();
                ff_faanidct(&mut b);
                assert_eq!(render_block16(&b), f[1..].join(" "), "ID mismatch");
            }
            "DE" => {
                let vis = block8(&f);
                let mut d = [0u8; 128];
                for y in 0..8 {
                    d[y * stride..y * stride + 8].copy_from_slice(&vis[y * 8..y * 8 + 8]);
                }
                dest = Some(d);
            }
            "AD" => {
                let mut d = dest.unwrap();
                let mut b = block.unwrap();
                ff_faanidct_add(&mut d, stride, &mut b);
                assert_eq!(
                    render_block8(&visible8(&d, stride)),
                    f[1..].join(" "),
                    "AD mismatch"
                );
            }
            "PU" => {
                let mut d = dest.unwrap();
                let mut b = block.unwrap();
                ff_faanidct_put(&mut d, stride, &mut b);
                assert_eq!(
                    render_block8(&visible8(&d, stride)),
                    f[1..].join(" "),
                    "PU mismatch"
                );
                cases += 1;
            }
            _ => {}
        }
    }
    assert_eq!(cases, 24, "faanidct cases");
}

// ------------------------------------------------------- never panics

#[test]
fn transforms_never_panic_on_extreme_input() {
    let mut state: u32 = 0xfeed_face;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    ff_ref_dct_init();
    for _ in 0..200 {
        let mut b = [0i16; 64];
        for v in &mut b {
            *v = next() as i16;
        }
        let mut d = b;
        ff_ref_fdct(&mut d);
        let mut d = b;
        ff_ref_idct(&mut d);

        let mut d = b;
        ff_faandct(&mut d);
        let mut d = b;
        ff_faandct248(&mut d);

        let mut d = b;
        ff_faanidct(&mut d);
        let mut dest = [0u8; 8 * 16];
        for v in &mut dest {
            *v = next() as u8;
        }
        let mut d = b;
        ff_faanidct_add(&mut dest, 16, &mut d);
        let mut d = b;
        ff_faanidct_put(&mut dest, 16, &mut d);
    }
    // extreme blocks
    let mut ext = [0i16; 64];
    for (i, v) in ext.iter_mut().enumerate() {
        *v = if i & 1 == 0 { i16::MAX } else { i16::MIN };
    }
    let mut d = ext;
    ff_ref_fdct(&mut d);
    let mut d = ext;
    ff_ref_idct(&mut d);
    let mut d = ext;
    ff_faandct(&mut d);
    let mut d = ext;
    ff_faandct248(&mut d);
    let mut d = ext;
    ff_faanidct(&mut d);
    let mut dest = [0xFFu8; 8 * 16];
    let mut d = ext;
    ff_faanidct_add(&mut dest, 16, &mut d);
    let mut d = ext;
    ff_faanidct_put(&mut dest, 16, &mut d);
}
