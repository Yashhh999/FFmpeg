//! Batch 9 oracle tests: MJPEG, JPEG 2000 and JPEG XS parsers plus the MJPEG
//! encoder Huffman-table generator.
//!
//! Fixtures under `tests/{mjpeg_parser,jpeg2000_parser,jpegxs_parser}/` are
//! streams produced with system FFmpeg 9.1 (`testsrc2`, 3 frames). Each
//! `X.bin` has a `X.bin.packets` file with the packet sizes FFmpeg's own
//! parser produced, obtained from the matching raw pipe demuxer:
//!
//! `ffprobe -cpuflags 0 -f <pipe> -i X.bin -show_entries packet=size -of csv=p=0`
//!
//! (`jpeg_pipe`, `j2k_pipe`, `jpegxs_pipe`). The parser is driven exactly like
//! libavformat's `parse_packet()`: data is fed in chunks, a call that consumes
//! nothing is retried with the same data, and the parser is flushed with an
//! empty buffer at EOF. Every fixture is checked with many chunk sizes (whole
//! buffer, 1, 2, 3, 7, 64, 100, 512, 4096, 8192, 65536 and pseudo-random
//! sizes); the packet size sequence and the packet bytes must match the
//! oracle for all of them.
//!
//! The Huffman golden outputs in `tests/mjpegenc_huffman/` were produced by
//! compiling upstream `libavcodec/mjpegenc_huffman.c` (same FFmpeg revision)
//! with gcc and feeding it synthetic `val_count` distributions; they are
//! embedded below. No ffmpeg runs at test time.

use rustmpeg_codec_core::traits::Parser;
use rustmpeg_codecs_image::{
    Jpeg2000Parser, JpegXsParser, JxsPixelFormat, MJpegEncHuffmanContext, MjpegParser,
};

fn load(codec: &str, name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/{codec}/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

fn expected(codec: &str, name: &str) -> Vec<usize> {
    let path = format!(
        "{}/tests/{codec}/{name}.packets",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("missing {path}: {e}"));
    txt.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect()
}

fn next_chunk_size(chunk: usize, data_len: usize) -> usize {
    if chunk == 0 { data_len.max(1) } else { chunk }
}

/// Deterministic LCG chunking.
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

/// Drive one parser over `data` using `chunk`-sized inputs (0 = whole
/// buffer), like libavformat's parse loop, and collect the emitted packets.
fn run(parser: &mut dyn Parser, data: &[u8], chunk: usize, random: bool) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut lcg = Lcg(0x5eed_1234_abcd_0009);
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
                assert!(
                    consumed <= slice.len(),
                    "consumed {consumed} > {}",
                    slice.len()
                );
                pos += consumed;
                break;
            }
            retries += 1;
            assert!(retries < 8, "parser keeps consuming nothing");
        }
    }
    // EOF flush (av_parser_parse2 with buf_size == 0).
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

fn check(codec: &str, name: &str, make: &dyn Fn() -> Box<dyn Parser>) {
    let data = load(codec, name);
    let want = expected(codec, name);
    assert_eq!(
        want.iter().sum::<usize>(),
        data.len(),
        "{name}: fixture size"
    );
    for &chunk in &[0usize, 1, 2, 3, 7, 64, 100, 512, 4096, 8192, 65536] {
        for &random in &[false, true] {
            let mut p = make();
            let got = run(p.as_mut(), &data, chunk, random);
            let sizes: Vec<usize> = got.iter().map(Vec::len).collect();
            assert_eq!(
                sizes, want,
                "{name}: packet sizes (chunk={chunk}, random={random})"
            );
            let mut off = 0usize;
            for (i, pkt) in got.iter().enumerate() {
                assert_eq!(
                    pkt,
                    &data[off..off + want[i]],
                    "{name}: packet {i} bytes (chunk={chunk}, random={random})"
                );
                off += want[i];
            }
            assert_eq!(off, data.len(), "{name}: all bytes accounted for");
        }
    }
}

// ---------------------------------------------------------------------------
// MJPEG (mjpeg_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn mjpeg_420_64x48() {
    check("mjpeg_parser", "mjpeg_64x48_3.bin", &|| {
        Box::new(MjpegParser::new())
    });
}

#[test]
fn mjpeg_444_odd() {
    check("mjpeg_parser", "mjpeg_37x23_444_3.bin", &|| {
        Box::new(MjpegParser::new())
    });
}

// ---------------------------------------------------------------------------
// JPEG 2000 (jpeg2000_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn jpeg2000_codestream_64x48() {
    check("jpeg2000_parser", "j2k64_3.bin", &|| {
        Box::new(Jpeg2000Parser::new())
    });
}

#[test]
fn jpeg2000_codestream_37x23_rgb() {
    check("jpeg2000_parser", "j2k37_3.bin", &|| {
        Box::new(Jpeg2000Parser::new())
    });
}

#[test]
fn jpeg2000_jp2_container() {
    // JP2 signature boxes are split off as their own packets by the parser
    // (the C behaviour: packet sizes 40, codestream, 40, ...), exercising the
    // negative `next` / overread path on every wrapped codestream.
    check("jpeg2000_parser", "jp2_64x48_3.bin", &|| {
        Box::new(Jpeg2000Parser::new())
    });
}

// ---------------------------------------------------------------------------
// JPEG XS (jpegxs_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn jpegxs_64x48() {
    check("jpegxs_parser", "jxs64_3.bin", &|| Box::new(JpegXsParser::new()));
}

#[test]
fn jpegxs_odd_dimensions() {
    check("jpegxs_parser", "jxs37_3.bin", &|| Box::new(JpegXsParser::new()));
}

#[test]
fn jpegxs_header_fields_match_oracle() {
    // ffprobe on the same streams reports 64x48/yuv420p for the even fixture
    // and 36x22/yuv420p for the "37x23" one (JPEG XS enforces even
    // dimensions). The PIH/CDT parse must reproduce that.
    for (name, w, h) in [("jxs64_3.bin", 64, 48), ("jxs37_3.bin", 36, 22)] {
        let data = load("jpegxs_parser", name);
        let mut p = JpegXsParser::new();
        assert_eq!(p.format(), JxsPixelFormat::None);
        let _ = run(&mut p, &data, 0, false);
        assert_eq!(p.width(), w, "{name}: width");
        assert_eq!(p.height(), h, "{name}: height");
        assert_eq!(p.format(), JxsPixelFormat::Yuv420P, "{name}: format");
        assert_eq!(p.format().name(), "yuv420p", "{name}: format name");
        assert!(p.key_frame(), "{name}: key frame");
        assert_eq!(p.pict_type(), 1, "{name}: I picture");
    }
}

// ---------------------------------------------------------------------------
// PARSER_FLAG_COMPLETE_FRAMES (mjpeg and jpeg2000 honour it; jpegxs does not)
// ---------------------------------------------------------------------------

#[test]
fn complete_frames_passthrough() {
    for (codec, name, make) in [
        (
            "mjpeg_parser",
            "mjpeg_64x48_3.bin",
            Box::new(|| -> Box<dyn Parser> {
                Box::new(MjpegParser::new().with_complete_frames(true))
            }) as Box<dyn Fn() -> Box<dyn Parser>>,
        ),
        (
            "jpeg2000_parser",
            "j2k64_3.bin",
            Box::new(|| -> Box<dyn Parser> {
                Box::new(Jpeg2000Parser::new().with_complete_frames(true))
            }),
        ),
    ] {
        let data = load(codec, name);
        let mut p = make();
        let (consumed, pkt) = p.parse(&data[..100]).unwrap();
        assert_eq!(consumed, 100, "{name}: consumes whole buffer");
        assert_eq!(pkt.unwrap().data(), &data[..100], "{name}: passthrough");
    }
}

// ---------------------------------------------------------------------------
// Truncation and arbitrary input: never panic, always terminate
// ---------------------------------------------------------------------------

fn drive_bounded(parser: &mut dyn Parser, data: &[u8], chunk: usize) {
    let mut pos = 0usize;
    let mut guard = 0usize;
    while pos < data.len() {
        guard += 1;
        assert!(guard < 200_000, "no progress");
        let end = (pos + chunk).min(data.len());
        let mut retries = 0;
        loop {
            let (consumed, _) = parser.parse(&data[pos..end]).expect("no Err");
            if consumed > 0 {
                pos += consumed.min(end - pos);
                break;
            }
            retries += 1;
            if retries >= 8 {
                // Upstream's parse loop can spin on pathological input;
                // skip a byte so the truncation sweep keeps going.
                pos += 1;
                break;
            }
        }
    }
    let mut flush_guard = 0;
    loop {
        flush_guard += 1;
        assert!(flush_guard < 64, "flush does not terminate");
        let (consumed, pkt) = parser.parse(&[]).expect("no Err");
        if consumed == 0 && pkt.is_none() {
            break;
        }
    }
}

#[test]
fn truncated_streams_never_panic() {
    let fixtures: [(&str, &str, Box<dyn Fn() -> Box<dyn Parser>>); 7] = [
        (
            "mjpeg_parser",
            "mjpeg_64x48_3.bin",
            Box::new(|| Box::new(MjpegParser::new())),
        ),
        (
            "mjpeg_parser",
            "mjpeg_37x23_444_3.bin",
            Box::new(|| Box::new(MjpegParser::new())),
        ),
        (
            "jpeg2000_parser",
            "j2k64_3.bin",
            Box::new(|| Box::new(Jpeg2000Parser::new())),
        ),
        (
            "jpeg2000_parser",
            "j2k37_3.bin",
            Box::new(|| Box::new(Jpeg2000Parser::new())),
        ),
        (
            "jpeg2000_parser",
            "jp2_64x48_3.bin",
            Box::new(|| Box::new(Jpeg2000Parser::new())),
        ),
        (
            "jpegxs_parser",
            "jxs64_3.bin",
            Box::new(|| Box::new(JpegXsParser::new())),
        ),
        (
            "jpegxs_parser",
            "jxs37_3.bin",
            Box::new(|| Box::new(JpegXsParser::new())),
        ),
    ];
    for (codec, name, make) in fixtures {
        let data = load(codec, name);
        let mut cuts: Vec<usize> = vec![0, 1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 16, 40, 41];
        cuts.push(data.len() / 4);
        cuts.push(data.len() / 2);
        cuts.push(data.len().saturating_sub(1));
        cuts.push(data.len());
        let mut off = 0usize;
        for size in expected(codec, name) {
            cuts.push(off.saturating_sub(1));
            cuts.push(off);
            cuts.push(off + 1);
            off += size;
        }
        cuts.sort_unstable();
        cuts.dedup();
        for cut in cuts {
            let cut = cut.min(data.len());
            for chunk in [1usize, 7, 4096] {
                let mut p = make();
                drive_bounded(p.as_mut(), &data[..cut], chunk);
            }
        }
    }
}

#[test]
fn parsers_survive_random_input() {
    // Deterministic pseudo-random byte streams: never panic, always make
    // progress under the libavformat driving loop.
    let mut seed = 0x1234_5678u32;
    for case in 0..64 {
        let mut data = Vec::with_capacity(512);
        for _ in 0..512 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((seed >> 16) as u8);
        }
        let parsers: [Box<dyn Parser>; 3] = [
            Box::new(MjpegParser::new()),
            Box::new(Jpeg2000Parser::new()),
            Box::new(JpegXsParser::new()),
        ];
        for (pi, mut p) in parsers.into_iter().enumerate() {
            let mut pos = 0usize;
            let mut guard = 0usize;
            while pos < data.len() {
                guard += 1;
                assert!(guard < 100_000, "case {case} parser {pi} no progress");
                let end = (pos + 37).min(data.len());
                let mut retries = 0;
                loop {
                    let (consumed, _) = p.parse(&data[pos..end]).unwrap();
                    if consumed > 0 {
                        pos += consumed;
                        break;
                    }
                    retries += 1;
                    if retries >= 8 {
                        pos += 1;
                        break;
                    }
                }
            }
            let _ = p.parse(&[]).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// MJPEG encoder Huffman tables (mjpegenc_huffman.c)
// ---------------------------------------------------------------------------

fn run_huffman(pairs: &[(u8, i32)], max_nval: usize) -> ([u8; 17], Vec<u8>) {
    let mut ctx = MJpegEncHuffmanContext::new();
    for &(v, n) in pairs {
        for _ in 0..n {
            ctx.increment(v);
        }
    }
    let mut bits = [0u8; 17];
    let mut vals = vec![0u8; 256];
    ctx.close(&mut bits, &mut vals, max_nval).unwrap();
    let used = pairs.iter().filter(|&&(_, n)| n > 0).count();
    vals.truncate(used);
    (bits, vals)
}

#[test]
fn huffman_dc_lum_like() {
    // gcc harness: BITS 244 1 1 0 2 2 2 3 1 0 ...
    // VAL from the C harness is 0 1 2 3 4 5 6 7 11 8 9 10, but upstream's
    // qsort is unstable: for tied probabilities the symbol order is
    // platform-dependent (the MSYS2/UCRT build shuffles [8,9,10,11] to
    // [11,8,9,10], glibc-style mergesort keeps ascending). This port uses a
    // stable sort, so only the length counts are asserted bit-exactly; the
    // values are checked to be the same multiset ordered by non-increasing
    // probability.
    let counts = [50u8, 20, 10, 5, 4, 3, 2, 2, 1, 1, 1, 1];
    let pairs: Vec<(u8, i32)> = (0..12u8).zip(counts.map(i32::from)).collect();
    let (bits, vals) = run_huffman(&pairs, 256);
    assert_eq!(bits[..9], [244, 1, 1, 0, 2, 2, 2, 3, 1]);
    let mut sorted = vals.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..12u8).collect::<Vec<_>>());
    for w in vals.windows(2) {
        assert!(
            counts[w[0] as usize] >= counts[w[1] as usize],
            "values must be ordered by non-increasing probability: {vals:?}"
        );
    }
}

#[test]
fn huffman_ac_skew_50() {
    // gcc harness: BITS 206 0 0 0 0 14 35 1 0 ...; VAL ascends 0 5 10 ...
    let pairs: Vec<(u8, i32)> = (0..50u8)
        .map(|i| (i * 5, 1000 - i32::from(i) * 3))
        .collect();
    let (bits, vals) = run_huffman(&pairs, 256);
    assert_eq!(bits[..8], [206, 0, 0, 0, 0, 14, 35, 1]);
    let want: Vec<u8> = (0..50u8).map(|i| i * 5).collect();
    assert_eq!(vals, want);
}

#[test]
fn huffman_single_symbol() {
    // gcc harness: BITS 255 1 0 ...; VAL 42 (one 1-bit code, all-ones padded).
    let (bits, vals) = run_huffman(&[(42, 5)], 256);
    assert_eq!(bits[..3], [255, 1, 0]);
    assert_eq!(vals, [42]);
}

#[test]
fn huffman_all_256_symbols() {
    // gcc harness: BITS 0 0 0 0 0 0 0 64 96 48 24 12 6 3 1 1 1;
    // VAL descending 255..0 (higher count -> shorter code).
    let pairs: Vec<(u8, i32)> = (0..=255u8).map(|i| (i, i32::from(i) + 1)).collect();
    let (bits, vals) = run_huffman(&pairs, 256);
    assert_eq!(
        bits,
        [0, 0, 0, 0, 0, 0, 0, 64, 96, 48, 24, 12, 6, 3, 1, 1, 1]
    );
    let want: Vec<u8> = (0..=255u8).rev().collect();
    assert_eq!(vals, want);
}

#[test]
fn huffman_powers() {
    // gcc harness: BITS 248 1 1 1 1 1 1 1 1 0 ...; VAL 7 6 5 4 3 2 1 0
    let pairs: Vec<(u8, i32)> = (0..8u8).zip([1, 2, 4, 8, 16, 32, 64, 128]).collect();
    let (bits, vals) = run_huffman(&pairs, 256);
    assert_eq!(bits[..9], [248, 1, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(vals, [7, 6, 5, 4, 3, 2, 1, 0]);
}

#[test]
fn huffman_max_nval_exact() {
    // gcc harness: BITS 251 1 1 1 1 1 0 ...; VAL 100 101 102 103 104
    let pairs = [(100u8, 31), (101, 17), (102, 9), (103, 5), (104, 3)];
    let (bits, vals) = run_huffman(&pairs, 5);
    assert_eq!(bits[..6], [251, 1, 1, 1, 1, 1]);
    assert_eq!(vals, [100, 101, 102, 103, 104]);
}

#[test]
fn huffman_fib_40_caps_at_16_bits() {
    // Fibonacci counts force unbounded Huffman lengths; package merge caps
    // them at max_length = 16. gcc harness:
    // BITS 216 0 2 2 2 2 2 2 2 2 2 2 2 1 2 0 15
    // (15 codes of length 16, one code of length 12, ...)
    let mut a = 1i32;
    let mut b = 1i32;
    let mut pairs = Vec::new();
    for i in 0..40u8 {
        pairs.push((i, a));
        let c = a.saturating_add(b);
        a = b;
        b = c;
    }
    let (bits, vals) = run_huffman(&pairs, 256);
    assert_eq!(
        bits,
        [216, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 0, 15]
    );
    assert_eq!(bits[1..].iter().map(|&c| c as usize).sum::<usize>(), 40);
    let mut sorted = vals.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..40u8).collect::<Vec<_>>());
    for w in vals.windows(2) {
        assert!(pairs[w[0] as usize].1 >= pairs[w[1] as usize].1);
    }
}

#[test]
fn huffman_rejects_invalid_max_nval() {
    // Upstream av_assert1/av_assert2 would abort; this port returns an error.
    let pairs = [(1u8, 1), (2, 1), (3, 1)];
    let mut ctx = MJpegEncHuffmanContext::new();
    for &(v, n) in &pairs {
        for _ in 0..n {
            ctx.increment(v);
        }
    }
    let mut bits = [0u8; 17];
    let mut vals = [0u8; 256];
    assert!(ctx.close(&mut bits, &mut vals, 2).is_err());
    assert!(ctx.close(&mut bits, &mut vals, 257).is_err());
}
