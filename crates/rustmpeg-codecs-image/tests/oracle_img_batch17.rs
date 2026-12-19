//! Batch 17 oracle tests: RLE helpers (`rle.c`), HAP container utilities
//! (`hap.c`), MQ-coder common tables (`mqc.c`) and the MQ encoder
//! (`mqcenc.c`).
//!
//! Fixtures live under `tests/<codec>/`:
//! * `rle/` - a 64x48 BGR24 frame, FFmpeg 9.1's RLE TGA encoding of it and
//!   FFmpeg's decode of that TGA, plus a differential vector file produced by
//!   compiling the pinned upstream `rle.c` with gcc and exercising both
//!   functions over 200 random count / 200 random encode cases.
//! * `hap/` - the first video packet of three FFmpeg 9.1 HAP encodes
//!   (Hap1 no compressor, Hap1 snappy with 4 chunks, Hap Alpha snappy with
//!   2 chunks), extracted from the AVI container.
//! * `mqc/` - the MQ probability tables and encoder vectors produced by
//!   compiling the pinned upstream `mqc.c` + `mqcenc.c` with gcc.
//!
//! FFmpeg 9.1 was run with `-cpuflags 0`; the TGA/HAP fixtures are decoded
//! with the system oracle.

// Fixture geometry comes from the C-style int fields used by the codecs.
#![allow(
    clippy::assert_is_empty,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_codecs_image::hap_common::{
    ff_hap_parse_section_header, ff_hap_set_chunk_count, GetByteContext, HapContext,
    HAP_COMP_COMPLEX, HAP_ST_COMPRESSOR_TABLE, HAP_ST_DECODE_INSTRUCTIONS, HAP_ST_OFFSET_TABLE,
    HAP_ST_SIZE_TABLE,
};
use rustmpeg_codecs_image::mqc::{MqcState, FF_MQC_NLPS, FF_MQC_NMPS, FF_MQC_QE};
use rustmpeg_codecs_image::mqcenc::MqcEncoder;
use rustmpeg_codecs_image::rle::{ff_rle_count_pixels, ff_rle_encode};
use rustmpeg_util::AVERROR_INVALIDDATA;

fn fixture(path: &str) -> Vec<u8> {
    let p = format!("{}/tests/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("read {p}: {e}"))
}

fn parse_hex(token: &str) -> u8 {
    u8::from_str_radix(token, 16).unwrap_or_else(|e| panic!("bad hex {token}: {e}"))
}

// ------------------------------------------------------------------- RLE

/// `libavcodec/rle.c` differential vectors against the upstream C code.
#[test]
fn rle_matches_upstream_c() {
    let text = String::from_utf8(fixture("rle/rle_vectors.txt")).unwrap();
    let mut pending_in: Option<Vec<u8>> = None;
    let (mut n_count, mut n_enc) = (0usize, 0usize);

    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("count") => {
                let bpp: i32 = it.next().unwrap().parse().unwrap();
                let len: i32 = it.next().unwrap().parse().unwrap();
                let same: i32 = it.next().unwrap().parse().unwrap();
                let expected: i32 = it.next().unwrap().parse().unwrap();
                let buf: Vec<u8> = it.map(parse_hex).collect();
                let got = ff_rle_count_pixels(&buf, len, bpp, same != 0);
                assert_eq!(got, expected, "count bpp={bpp} len={len} same={same}");
                n_count += 1;
            }
            Some("in") => {
                pending_in = Some(it.map(parse_hex).collect());
            }
            Some("enc") => {
                let bpp: i32 = it.next().unwrap().parse().unwrap();
                let w: i32 = it.next().unwrap().parse().unwrap();
                let add_rep: i32 = it.next().unwrap().parse().unwrap();
                let xor_rep: i32 = it.next().unwrap().parse().unwrap();
                let add_raw: i32 = it.next().unwrap().parse().unwrap();
                let xor_raw: i32 = it.next().unwrap().parse().unwrap();
                let out_size: usize = it.next().unwrap().parse().unwrap();
                let expected: i32 = it.next().unwrap().parse().unwrap();
                let expected_bytes: Vec<u8> = it.map(parse_hex).collect();
                let inbuf = pending_in.take().unwrap();
                let mut out = vec![0xAAu8; 2048];
                let ret = ff_rle_encode(
                    &mut out[..out_size],
                    &inbuf,
                    bpp,
                    w,
                    add_rep,
                    xor_rep,
                    add_raw,
                    xor_raw,
                );
                assert_eq!(ret, expected, "enc bpp={bpp} w={w} out_size={out_size}");
                if ret > 0 {
                    assert_eq!(&out[..ret as usize], expected_bytes.as_slice());
                    // Bytes past the returned length must stay untouched.
                    assert!(out[ret as usize..].iter().all(|&b| b == 0xAA));
                }
                n_enc += 1;
            }
            other => panic!("bad vector line {other:?}"),
        }
    }
    assert_eq!(n_count, 200);
    assert_eq!(n_enc, 200);
}

/// FFmpeg 9.1 encodes RLE TGA rows with
/// `ff_rle_encode(..., bpp, w, 0x7f, 0, -1, 0)`; reproduce its payload
/// byte-for-byte from the decoded frame.
#[test]
fn tga_rle_payload_byte_identical() {
    let tga = fixture("rle/tga64x48.tga");
    let dec = fixture("rle/dec64x48.bgr");
    let (w, h) = (64usize, 48usize);
    assert_eq!(dec.len(), w * h * 3);
    assert_eq!(tga[2], 10, "TGA true-color RLE packet");

    // 18-byte header, 26-byte footer (TRUEVISION-XFILE).
    let payload = &tga[18..tga.len() - 26];
    let mut out = vec![0u8; w * h * 3]; // av_image_get_buffer_size(..., 1)
    let mut written = 0usize;
    for y in 0..h {
        let row = &dec[y * w * 3..(y + 1) * w * 3];
        let ret = ff_rle_encode(&mut out[written..], row, 3, w as i32, 0x7f, 0, -1, 0);
        assert!(ret > 0, "row {y} did not fit");
        written += ret as usize;
    }
    assert_eq!(written, payload.len());
    assert_eq!(&out[..written], payload);
}

/// Truncated rows never panic (the C code would read out of bounds).
#[test]
fn rle_truncated_never_panics() {
    for len in 0..64 {
        for cut in 0..len * 4 {
            let buf = vec![0x55u8; cut];
            let _ = ff_rle_count_pixels(&buf, len as i32, 4, true);
            let _ = ff_rle_count_pixels(&buf, len as i32, 4, false);
            let _ = ff_rle_count_pixels(&buf, len as i32, 1, false);
        }
    }
    let mut out = [0u8; 64];
    assert_eq!(ff_rle_encode(&mut out, &[], 3, 10, 0, 0, 0, 0), -1);
    assert_eq!(ff_rle_encode(&mut out, &[1, 2, 3], 0, 10, 0, 0, 0, 0), -1);
    assert_eq!(ff_rle_encode(&mut out, &[1, 2, 3], 3, 0, 0, 0, 0, 0), 0);
}

// ------------------------------------------------------------------- HAP

#[derive(Debug, Default)]
struct HapLayout {
    texture_section_size: i32,
    texture_type: u8,
    chunk_count: i32,
    compressors: Vec<u8>,
    sizes: Vec<u32>,
    offsets: Vec<u32>,
}

/// Walk a HAP packet the way `hapdec.c` does, using only the ported helpers.
fn parse_hap_packet(pkt: &[u8]) -> Result<HapLayout, i32> {
    let mut gb = GetByteContext::new(pkt);
    let mut section_size = 0i32;
    let mut section_type = 0u8;
    let ret = ff_hap_parse_section_header(&mut gb, &mut section_size, &mut section_type);
    if ret < 0 {
        return Err(ret);
    }

    let mut layout = HapLayout {
        texture_section_size: section_size,
        texture_type: section_type,
        chunk_count: 1,
        ..Default::default()
    };

    if section_type & 0xF0 == HAP_COMP_COMPLEX {
        let ret = ff_hap_parse_section_header(&mut gb, &mut section_size, &mut section_type);
        if ret < 0 {
            return Err(ret);
        }
        if section_type != HAP_ST_DECODE_INSTRUCTIONS {
            return Err(AVERROR_INVALIDDATA);
        }
        let end = gb.position() + section_size as usize;
        let mut ctx = HapContext::new();
        let mut first = 1i32;
        while gb.position() < end {
            let ret = ff_hap_parse_section_header(&mut gb, &mut section_size, &mut section_type);
            if ret < 0 {
                return Err(ret);
            }
            match section_type {
                HAP_ST_COMPRESSOR_TABLE => {
                    let ret = ff_hap_set_chunk_count(&mut ctx, section_size, first);
                    if ret < 0 {
                        return Err(ret);
                    }
                    for _ in 0..section_size {
                        layout.compressors.push(gb.get_byte() << 4);
                    }
                    first = 0;
                }
                HAP_ST_SIZE_TABLE => {
                    let count = section_size / 4;
                    let ret = ff_hap_set_chunk_count(&mut ctx, count, first);
                    if ret < 0 {
                        return Err(ret);
                    }
                    for _ in 0..count {
                        layout.sizes.push(gb.get_le32());
                    }
                    first = 0;
                }
                HAP_ST_OFFSET_TABLE => {
                    let count = section_size / 4;
                    let ret = ff_hap_set_chunk_count(&mut ctx, count, first);
                    if ret < 0 {
                        return Err(ret);
                    }
                    for _ in 0..count {
                        layout.offsets.push(gb.get_le32());
                    }
                    first = 0;
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        layout.chunk_count = ctx.chunk_count;
    } else {
        layout.sizes.push(section_size as u32);
        layout.offsets.push(0);
    }
    Ok(layout)
}

#[test]
fn hap_sections_match_ffmpeg_packets() {
    // Hap1, no compressor, one chunk.
    let pkt = fixture("hap/hap1none_chunk0.bin");
    let l = parse_hap_packet(&pkt).unwrap();
    assert_eq!(l.texture_type, 0xAB); // HAP_FMT_RGBDXT1 | HAP_COMP_NONE
    assert_eq!(l.chunk_count, 1);
    assert_eq!(l.texture_section_size as usize, pkt.len() - 8);
    assert_eq!(l.sizes, vec![l.texture_section_size as u32]);
    assert_eq!(gb_left_after_header(&pkt), 0);

    // Hap1 + snappy, four chunks (complex container).
    let pkt = fixture("hap/hap4_chunk0.bin");
    let l = parse_hap_packet(&pkt).unwrap();
    assert_eq!(l.texture_type, 0xCB); // HAP_FMT_RGBDXT1 | HAP_COMP_COMPLEX
    assert_eq!(l.chunk_count, 4);
    assert_eq!(l.compressors, vec![0xB0, 0xB0, 0xB0, 0xB0]);
    assert_eq!(l.sizes, vec![288, 191, 95, 159]);
    assert!(l.offsets.is_empty());
    assert_eq!(l.sizes.iter().sum::<u32>() as usize, pkt.len() - 40);

    // Hap Alpha + snappy, two chunks.
    let pkt = fixture("hap/hapalpha_chunk0.bin");
    let l = parse_hap_packet(&pkt).unwrap();
    assert_eq!(l.texture_type, 0xCE); // HAP_FMT_RGBADXT5 | HAP_COMP_COMPLEX
    assert_eq!(l.chunk_count, 2);
    assert_eq!(l.compressors, vec![0xB0, 0xB0]);
    assert_eq!(l.sizes, vec![542, 313]);
    assert_eq!(l.sizes.iter().sum::<u32>() as usize, pkt.len() - 30);
}

/// Number of bytes left in the packet after the top-level section header.
fn gb_left_after_header(pkt: &[u8]) -> usize {
    let mut gb = GetByteContext::new(pkt);
    let mut size = 0i32;
    let mut ty = 0u8;
    assert_eq!(ff_hap_parse_section_header(&mut gb, &mut size, &mut ty), 0);
    pkt.len() - gb.position() - size as usize
}

#[test]
fn hap_set_chunk_count_first_and_mismatch() {
    let mut ctx = HapContext::new();
    assert_eq!(ff_hap_set_chunk_count(&mut ctx, 4, 1), 0);
    assert_eq!(ctx.chunk_count, 4);
    assert_eq!(ctx.chunks.len(), 4);
    assert_eq!(ctx.chunk_results.len(), 4);
    // Same count later in the frame is accepted.
    assert_eq!(ff_hap_set_chunk_count(&mut ctx, 4, 0), 0);
    // A different count is rejected.
    assert_eq!(
        ff_hap_set_chunk_count(&mut ctx, 3, 0),
        AVERROR_INVALIDDATA
    );
    // A new first-in-frame table may resize.
    assert_eq!(ff_hap_set_chunk_count(&mut ctx, 3, 1), 0);
    assert_eq!(ctx.chunk_count, 3);
    assert_eq!(ctx.chunks.len(), 3);
    // Negative counts are rejected without panicking.
    assert_eq!(
        ff_hap_set_chunk_count(&mut ctx, -1, 1),
        AVERROR_INVALIDDATA
    );
    assert_eq!(ctx.chunk_count, 0);
}

/// Build a complex HAP packet with an explicit offset table and check it is
/// parsed (the FFmpeg-encoded fixtures omit the offset table).
#[test]
fn hap_offset_table_synthetic() {
    let compressors = [0xB0u8, 0xB0, 0xB0];
    let sizes = [10u32, 20, 30];
    let offsets = [0u32, 10, 30];
    let mut di: Vec<u8> = Vec::new();
    di.extend_from_slice(&[3, 0, 0, HAP_ST_COMPRESSOR_TABLE]);
    di.extend_from_slice(&compressors);
    di.extend_from_slice(&[12, 0, 0, HAP_ST_SIZE_TABLE]);
    for s in sizes {
        di.extend_from_slice(&s.to_le_bytes());
    }
    di.extend_from_slice(&[12, 0, 0, HAP_ST_OFFSET_TABLE]);
    for o in offsets {
        di.extend_from_slice(&o.to_le_bytes());
    }

    let mut content: Vec<u8> = Vec::new();
    content.extend_from_slice(&[di.len() as u8, 0, 0, HAP_ST_DECODE_INSTRUCTIONS]);
    content.extend_from_slice(&di);
    content.extend_from_slice(&[0xAA; 60]);

    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&[0, 0, 0, 0xCB]);
    pkt.extend_from_slice(&(content.len() as u32).to_le_bytes());
    pkt.extend_from_slice(&content);

    let l = parse_hap_packet(&pkt).unwrap();
    assert_eq!(l.chunk_count, 3);
    assert_eq!(l.sizes, sizes.to_vec());
    assert_eq!(l.offsets, offsets.to_vec());
}

/// Every prefix (and garbage) must be rejected gracefully, never panic.
#[test]
fn hap_truncation_never_panics() {
    for name in [
        "hap/hap1none_chunk0.bin",
        "hap/hap4_chunk0.bin",
        "hap/hapalpha_chunk0.bin",
    ] {
        let pkt = fixture(name);
        for cut in 0..=pkt.len() {
            let _ = parse_hap_packet(&pkt[..cut]);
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
        let _ = parse_hap_packet(&buf);
    }
}

// ------------------------------------------------------------------- MQC

/// `libavcodec/mqc.c`: tables and context initialisation must match the C
/// dumps exactly.
#[test]
fn mqc_tables_and_contexts_match_upstream() {
    let text = String::from_utf8(fixture("mqc/mqc_vectors.txt")).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("tables"));

    let qe: Vec<u16> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|t| u16::from_str_radix(t, 16).unwrap())
        .collect();
    let nlps: Vec<u8> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    let nmps: Vec<u8> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    assert_eq!(qe, FF_MQC_QE.to_vec());
    assert_eq!(nlps, FF_MQC_NLPS.to_vec());
    assert_eq!(nmps, FF_MQC_NMPS.to_vec());

    let init: Vec<u8> = lines
        .next()
        .unwrap()
        .strip_prefix("initctx ")
        .unwrap()
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    let mut st = MqcState::new();
    st.init_contexts();
    assert_eq!(init, st.cx_states.to_vec());
    assert_eq!(st.cx_states[17], 92);
    assert_eq!(st.cx_states[18], 6);
    assert_eq!(st.cx_states[0], 8);

    // The tables are in-range for every context state.
    for cx in 0u8..94 {
        assert!((FF_MQC_NLPS[cx as usize] as usize) < 94);
        assert!((FF_MQC_NMPS[cx as usize] as usize) < 94);
    }
}

/// `libavcodec/mqcenc.c`: encoder output must be byte-identical to the C
/// encoder for the recorded symbol streams.
#[test]
fn mqcenc_matches_upstream_c() {
    let text = String::from_utf8(fixture("mqc/mqc_vectors.txt")).unwrap();
    let mut lines = text.lines();
    // tables, qe, nlps, nmps, initctx
    for _ in 0..5 {
        lines.next();
    }

    let mut cases = 0usize;
    while let Some(enc_line) = lines.next() {
        let sym_line = lines.next().unwrap();
        let mut it = enc_line.split_whitespace();
        assert_eq!(it.next(), Some("enc"));
        let pre: u8 = it.next().unwrap().parse::<i32>().unwrap() as u8;
        let k: usize = it.next().unwrap().parse().unwrap();
        let rate: i32 = it.next().unwrap().parse().unwrap();
        let dst_len: i32 = it.next().unwrap().parse().unwrap();
        let golden: Vec<u8> = it.map(parse_hex).collect();
        assert_eq!(golden.len(), dst_len as usize);

        let syms: Vec<(usize, i32)> = sym_line
            .split_whitespace()
            .skip(1)
            .map(|s| {
                let (cx, bit) = s.split_once(':').unwrap();
                (cx.parse().unwrap(), bit.parse().unwrap())
            })
            .collect();
        assert_eq!(syms.len(), k);

        let mut enc = MqcEncoder::new(pre);
        for &(cx, bit) in &syms {
            enc.encode(cx, bit);
        }
        let mut dst = vec![0u8; 8192];
        let (got_rate, got_len) = enc.flush_to(&mut dst);
        assert_eq!(got_rate, rate, "case {cases}: rate");
        assert_eq!(got_len, dst_len, "case {cases}: dst_len");
        assert_eq!(&dst[..got_len as usize], golden.as_slice(), "case {cases}");
        cases += 1;
    }
    assert_eq!(cases, 40);
}

/// The MQ encoder tolerates empty output buffers, invalid contexts and
/// repeated flushes without panicking.
#[test]
fn mqcenc_edge_cases_never_panic() {
    let mut enc = MqcEncoder::new(0);
    enc.encode(0, 1);
    enc.encode(999, 1); // out of range: ignored, never panics
    let mut empty: [u8; 0] = [];
    let (_, len) = enc.flush_to(&mut empty);
    assert!(len >= 0);
    // Flushing again keeps working.
    let mut dst = [0u8; 64];
    let _ = enc.flush_to(&mut dst);

    // 0xff pre-byte exercises the ct = 13 / carry paths.
    let mut enc = MqcEncoder::new(0xff);
    for i in 0..1000 {
        enc.encode(i % 19, (i & 1) as i32);
    }
    let mut dst = vec![0u8; 512];
    let (rate, len) = enc.flush_to(&mut dst);
    assert!(rate >= len);
}
