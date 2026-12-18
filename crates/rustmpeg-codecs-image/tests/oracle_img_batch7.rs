//! Oracle differential tests for the wave-90 image parser batch
//! (oracle_img_batch7): GIF, BMP, DPX and Radiance HDR parsers.
//!
//! The C parsers are driven by libavformat exactly like `parse_packet()`:
//! the image2pipe demuxer feeds `frame_size`-byte packets (4096 by default,
//! `-frame_size` overrides it), a parse call returning 0 is retried with the
//! same data, and the stream is flushed with an empty buffer at EOF. The
//! expected packet sizes for chunk sizes 1, 7, 100 and 4096 were captured
//! with system FFmpeg 9.1:
//!
//! `ffprobe -f <codec>_pipe -frame_size N -i X -show_entries packet=size`
//!
//! Each `X.csN.packets` fixture holds that output. The oracle packet sizes
//! partition the input for every fixture (sum == file size, checked by the
//! generator), so matching the size sequence and the packet concatenation
//! pins every packet byte. Chunking matters for parsers whose state machine
//! looks at `buf_size` (DPX/BMP remaining-size skips): e.g. `dpx_odd.dpx` is
//! one 4912-byte packet at frame_size 4096 but two 2456-byte packets at
//! frame_size 1 - both sequences are oracle-checked.
//!
//! Every parser additionally gets never-panic tests on truncated prefixes and
//! deterministic random junk.

use rustmpeg_codec_core::traits::Parser;
use rustmpeg_codecs_image::{BmpParser, DpxParser, GifParser, HdrParser};

/// Chunk sizes with captured oracle output.
const CHUNKS: &[usize] = &[1, 2, 3, 5, 7, 13, 64, 100, 255, 1024, 4096, 65536];

fn fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// Packet sizes from the saved ffprobe output (`-frame_size N`).
fn expected(dir: &str, name: &str, chunk: usize) -> Vec<usize> {
    let path = format!(
        "{}/tests/{dir}/{name}.cs{chunk}.packets",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    txt.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect()
}

/// Drive one parser like libavformat's `parse_packet()`: `chunk`-byte input
/// packets, retry on zero consumption, EOF flush.
fn run(parser: &mut dyn Parser, data: &[u8], chunk: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut guard = 0usize;
    while pos < data.len() {
        let end = (pos + chunk).min(data.len());
        let mut cur = pos;
        loop {
            guard += 1;
            assert!(guard < 50_000_000, "parser made no progress");
            let (consumed, pkt) = parser.parse(&data[cur..end]).expect("parser must not Err");
            if let Some(p) = pkt {
                out.push(p.data().to_vec());
            }
            if consumed > 0 {
                cur += consumed;
                assert!(cur <= end, "consumed {consumed} past slice end {end}");
            }
            if cur == end {
                break;
            }
        }
        pos = end;
    }
    loop {
        let (_consumed, pkt) = parser.parse(&[]).expect("flush must not Err");
        match pkt {
            Some(p) => out.push(p.data().to_vec()),
            None => break,
        }
    }
    out
}

fn check(dir: &str, name: &str, make: &dyn Fn() -> Box<dyn Parser>) {
    let data = fixture(dir, name);
    for &chunk in CHUNKS {
        let want = expected(dir, name, chunk);
        let mut p = make();
        let got = run(p.as_mut(), &data, chunk);
        let got_sizes: Vec<usize> = got.iter().map(Vec::len).collect();
        assert_eq!(
            got_sizes, want,
            "{name}: packet sizes differ from ffprobe (chunk={chunk})"
        );
        // ffprobe's packet sizes partition the input for every fixture (the
        // generator checks sum == file size), so matching sizes plus this
        // concatenation check pins every packet byte.
        let joined: Vec<u8> = got.into_iter().flatten().collect();
        assert_eq!(
            joined, data,
            "{name}: packets are not the input slices (chunk={chunk})"
        );
    }
}

// ---------------------------------------------------------------------------
// GIF (gif_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn gif_three_images() {
    // gifimage=1: three complete GIF images concatenated.
    check("gif_parser", "gif3.gif", &|| Box::new(GifParser::new()));
}

#[test]
fn gif_odd_bgr8() {
    check("gif_parser", "gif_odd.gif", &|| Box::new(GifParser::new()));
}

#[test]
fn gif_animated_is_one_packet() {
    // A single animated GIF never hits the split condition (the trailer
    // arrives before another image separator in state 0): one packet.
    check("gif_parser", "gif_anim.gif", &|| Box::new(GifParser::new()));
}

#[test]
fn gif_complete_frames() {
    let data = fixture("gif_parser", "gif3.gif");
    let mut p = GifParser::new().with_complete_frames(true);
    let (consumed, pkt) = p.parse(&data).unwrap();
    assert_eq!(consumed, data.len());
    assert_eq!(pkt.unwrap().data(), &data[..]);
    let (consumed, pkt) = p.parse(&[]).unwrap();
    assert_eq!(consumed, 0);
    assert!(pkt.is_none());
}

#[test]
fn gif_duration_from_gce_delay() {
    // s->duration = g->delay ? g->delay : 10.
    assert_eq!(GifParser::new().duration(), 10);
    let data = fixture("gif_parser", "gif3.gif");
    let mut p = GifParser::new();
    let mut pos = 0;
    while pos < data.len() {
        let (consumed, _) = p.parse(&data[pos..]).unwrap();
        if consumed == 0 {
            break;
        }
        pos += consumed;
    }
    // Delay comes from the last Graphic Control Extension seen.
    assert!(p.duration() > 0);
}

// ---------------------------------------------------------------------------
// BMP (bmp_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn bmp_three_frames() {
    check("bmp_parser", "bmp3.bmp", &|| Box::new(BmpParser::new()));
}

#[test]
fn bmp_odd_bgra() {
    check("bmp_parser", "bmp_odd.bmp", &|| Box::new(BmpParser::new()));
}

#[test]
fn bmp_pal8() {
    check("bmp_parser", "bmp_pal8.bmp", &|| Box::new(BmpParser::new()));
}

#[test]
fn bmp_bm_pattern_inside_payload() {
    // Two crafted 1000-byte BMPs whose pixel payload contains "BM": the
    // remaining-size counter must skip the payload instead of re-syncing.
    check("bmp_parser", "bmp_payload_bm.bmp", &|| {
        Box::new(BmpParser::new())
    });
}

#[test]
fn bmp_invalid_ihsize_resyncs() {
    // First header claims a 500-byte DIB header (> 200): the parser resets and
    // the emitted first packet is the junk header, then the valid frame.
    check("bmp_parser", "bmp_bad_ihsize.bmp", &|| {
        Box::new(BmpParser::new())
    });
}

// ---------------------------------------------------------------------------
// DPX (dpx_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn dpx_three_frames() {
    check("dpx_parser", "dpx3.dpx", &|| Box::new(DpxParser::new()));
}

#[test]
fn dpx_odd_chunk_dependent() {
    // frame_size 4096 => one packet (the whole file); frame_size 1 => two.
    check("dpx_parser", "dpx_odd.dpx", &|| Box::new(DpxParser::new()));
}

#[test]
fn dpx_little_endian_magic() {
    // Crafted "XPDS" (little-endian) frames; file size is read LE.
    check("dpx_parser", "dpx_le.dpx", &|| Box::new(DpxParser::new()));
}

#[test]
fn dpx_small_fsize_is_rejected() {
    // fsize <= 1664 resets the state machine; the rest is buffered.
    check("dpx_parser", "dpx_small_fsize.dpx", &|| {
        Box::new(DpxParser::new())
    });
}

// ---------------------------------------------------------------------------
// HDR (hdr_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn hdr_three_frames() {
    check("hdr_parser", "hdr3.hdr", &|| Box::new(HdrParser::new()));
}

#[test]
fn hdr_odd() {
    check("hdr_parser", "hdr_odd.hdr", &|| Box::new(HdrParser::new()));
}

#[test]
fn hdr_complete_frames() {
    let data = fixture("hdr_parser", "hdr3.hdr");
    let mut p = HdrParser::new().with_complete_frames(true);
    let (consumed, pkt) = p.parse(&data).unwrap();
    assert_eq!(consumed, data.len());
    assert_eq!(pkt.unwrap().data(), &data[..]);
}

// ---------------------------------------------------------------------------
// Never-panic: truncated prefixes, junk and mutations
// ---------------------------------------------------------------------------

fn drain(parser: &mut dyn Parser, data: &[u8]) {
    // Bounded drain; a panic (slice OOB, arithmetic overflow) fails the test.
    let mut pos = 0usize;
    let mut guard = 0usize;
    while pos < data.len() {
        guard += 1;
        assert!(guard < 1_000_000, "no progress");
        let end = (pos + 13).min(data.len());
        let (consumed, _) = parser.parse(&data[pos..end]).expect("no Err");
        if consumed > 0 {
            pos += consumed;
            assert!(pos <= end);
        } else {
            pos = end;
        }
    }
    for _ in 0..16 {
        let (_consumed, pkt) = parser.parse(&[]).expect("no Err");
        if pkt.is_none() {
            break;
        }
    }
}

#[test]
fn parsers_never_panic_on_truncated_prefixes() {
    let cases: [(&str, &str, &dyn Fn() -> Box<dyn Parser>); 4] = [
        ("gif_parser", "gif3.gif", &|| Box::new(GifParser::new())),
        ("bmp_parser", "bmp3.bmp", &|| Box::new(BmpParser::new())),
        ("dpx_parser", "dpx3.dpx", &|| Box::new(DpxParser::new())),
        ("hdr_parser", "hdr3.hdr", &|| Box::new(HdrParser::new())),
    ];
    for (dir, name, make) in cases {
        let data = fixture(dir, name);
        for &cut in &[
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 31, 32, 33,
            63, 64, 65, 100, 127, 128, 255, 256, 257, 1000, 4095, 4096, 4097,
        ] {
            if cut > data.len() {
                continue;
            }
            let mut p = make();
            drain(p.as_mut(), &data[..cut]);
        }
        // Every prefix of the first frame boundary region.
        for cut in 0..data.len().min(64) {
            let mut p = make();
            drain(p.as_mut(), &data[..cut]);
        }
    }
}

#[test]
fn parsers_never_panic_on_junk() {
    let mut seed = 0xdead_beefu32;
    for _case in 0..48 {
        let mut data = Vec::with_capacity(1024);
        for _ in 0..1024 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((seed >> 16) as u8);
        }
        let parsers: [Box<dyn Parser>; 4] = [
            Box::new(GifParser::new()),
            Box::new(BmpParser::new()),
            Box::new(DpxParser::new()),
            Box::new(HdrParser::new()),
        ];
        for mut p in parsers {
            drain(p.as_mut(), &data);
        }
    }
}

#[test]
fn parsers_never_panic_on_mutated_fixtures() {
    let cases: [(&str, &str, &dyn Fn() -> Box<dyn Parser>); 4] = [
        ("gif_parser", "gif3.gif", &|| Box::new(GifParser::new())),
        ("bmp_parser", "bmp_odd.bmp", &|| Box::new(BmpParser::new())),
        ("dpx_parser", "dpx_odd.dpx", &|| Box::new(DpxParser::new())),
        ("hdr_parser", "hdr_odd.hdr", &|| Box::new(HdrParser::new())),
    ];
    let mut seed = 0x1234_5678u32;
    for (dir, name, make) in cases {
        let data = fixture(dir, name);
        for _round in 0..8 {
            let mut mutated = data.clone();
            for _ in 0..64 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let pos = (seed as usize >> 8) % mutated.len();
                mutated[pos] ^= (seed >> 24) as u8;
            }
            let mut p = make();
            drain(p.as_mut(), &mutated);
        }
    }
}
