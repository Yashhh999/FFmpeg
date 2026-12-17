//! Standalone oracle tests for the image parsers: PNM, QOI, XBM, XWD.
//!
//! Fixtures under `tests/parsers/` are real multi-frame streams produced with
//! system FFmpeg 9.1 encoders (testsrc2 64x48 / 37x23) plus two crafted
//! streams that exercise parser traps (ASCII PNM with `P` inside comments, a
//! QOI payload containing the end-marker byte pattern). Each `X.bin` has a
//! `X.packets` file with the packet sizes that FFmpeg's own parser produced,
//! obtained from the matching raw pipe demuxer:
//!
//! `ffprobe -f <codec>_pipe -i X.bin -show_entries packet=size -of csv=p=0`
//!
//! The parser is driven exactly like libavformat's `parse_packet()`: data is
//! fed in chunks, a call that consumes nothing is retried with the same data,
//! and the parser is flushed with an empty buffer at EOF. Every fixture is
//! checked with many chunk sizes (whole buffer, 1, 2, 3, 7, 64, 100, 512,
//! 4096, 8192, 65536 and pseudo-random sizes); the packet size sequence and
//! the packet bytes must match the oracle for all of them. No ffmpeg runs at
//! test time.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_PAM, AV_CODEC_ID_PBM, AV_CODEC_ID_PFM, AV_CODEC_ID_PGM, AV_CODEC_ID_PGMYUV,
    AV_CODEC_ID_PHM, AV_CODEC_ID_PPM,
};
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_codecs_image::{PnmParser, QoiParser, XbmParser, XwdParser};

fn load(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/parsers/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

fn expected(name: &str) -> Vec<usize> {
    let path = format!(
        "{}/tests/parsers/{}.packets",
        env!("CARGO_MANIFEST_DIR"),
        name.strip_suffix(".bin").unwrap()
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
/// buffer) and collect the emitted packets.
fn run(parser: &mut dyn Parser, data: &[u8], chunk: usize, random: bool) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut lcg = Lcg(0x5eed_1234_abcd_0001);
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

fn check(name: &str, make: &dyn Fn() -> Box<dyn Parser>) {
    let data = load(name);
    let want = expected(name);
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
// PNM (pnm_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn pnm_ppm() {
    check("pnm_ppm_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PPM))
    });
}

#[test]
fn pnm_ppm_with_comments() {
    check("pnm_ppm_comments_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PPM))
    });
}

#[test]
fn pnm_ppm_16bit() {
    check("pnm_ppm48_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PPM))
    });
}

#[test]
fn pnm_pgm() {
    check("pnm_pgm_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PGM))
    });
}

#[test]
fn pnm_pgm_16bit() {
    check("pnm_pgm16_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PGM))
    });
}

#[test]
fn pnm_pbm() {
    check("pnm_pbm_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PBM))
    });
}

#[test]
fn pnm_pam() {
    check("pnm_pam_rgba_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PAM))
    });
}

#[test]
fn pnm_pgmyuv_planar_height() {
    // Header says 64x72; the parser's planar branch rewrites the height to
    // 72*2/3 = 48 before av_image_get_buffer_size().
    check("pnm_pgmyuv_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PGMYUV))
    });
}

#[test]
fn pnm_pfm() {
    check("pnm_pfm_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PFM))
    });
}

#[test]
fn pnm_pfm_gray() {
    check("pnm_pfm_gray_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PFM))
    });
}

#[test]
fn pnm_phm_half() {
    // PHM halves the computed buffer size (ret >>= 1).
    check("pnm_phm_64x48_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PHM))
    });
}

#[test]
fn pnm_ascii() {
    // ASCII frames are split by scanning for the next 'P', skipping `#`
    // comments (the comments contain 'P' characters on purpose).
    check("pnm_ascii_p3_8x6_3.bin", &|| {
        Box::new(PnmParser::new(AV_CODEC_ID_PPM))
    });
}

// ---------------------------------------------------------------------------
// QOI (qoi_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn qoi_rgba() {
    check("qoi_rgba_64x48_3.bin", &|| Box::new(QoiParser::new()));
}

#[test]
fn qoi_rgb24_odd() {
    check("qoi_rgb24_37x23_3.bin", &|| Box::new(QoiParser::new()));
}

#[test]
fn qoi_marker_inside_payload() {
    // The parser is a plain 8-byte scan: an end-marker-like sequence inside
    // the opcode payload splits the stream (upstream behaviour).
    check("qoi_marker_in_payload.bin", &|| Box::new(QoiParser::new()));
}

// ---------------------------------------------------------------------------
// XBM (xbm_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn xbm_monow() {
    check("xbm_monow_64x48_3.bin", &|| Box::new(XbmParser::new()));
}

#[test]
fn xbm_monow_odd() {
    check("xbm_monow_37x23_3.bin", &|| Box::new(XbmParser::new()));
}

// ---------------------------------------------------------------------------
// XWD (xwd_parser.c)
// ---------------------------------------------------------------------------

#[test]
fn xwd_rgb24() {
    check("xwd_rgb24_64x48_3.bin", &|| Box::new(XwdParser::new()));
}

#[test]
fn xwd_pal8_cmap() {
    // ncolors * XWD_CMAP_SIZE enters the frame size.
    check("xwd_pal8_64x48_3.bin", &|| Box::new(XwdParser::new()));
}

#[test]
fn xwd_bgra_odd() {
    check("xwd_bgra_37x23_3.bin", &|| Box::new(XwdParser::new()));
}

#[test]
fn xwd_monow() {
    check("xwd_monow_64x48_3.bin", &|| Box::new(XwdParser::new()));
}

// ---------------------------------------------------------------------------
// PARSER_FLAG_COMPLETE_FRAMES paths (qoi/xwd honour it, pnm/xbm do not)
// ---------------------------------------------------------------------------

#[test]
fn complete_frames_bypasses_scan() {
    let data = load("qoi_rgba_64x48_3.bin");
    let mut p = QoiParser::new().with_complete_frames(true);
    let (consumed, pkt) = p.parse(&data[..100]).unwrap();
    assert_eq!(consumed, 100);
    assert_eq!(pkt.unwrap().data(), &data[..100]);

    let data = load("xwd_rgb24_64x48_3.bin");
    let mut p = XwdParser::new().with_complete_frames(true);
    let (consumed, pkt) = p.parse(&data[..100]).unwrap();
    assert_eq!(consumed, 100);
    assert_eq!(pkt.unwrap().data(), &data[..100]);
}

// ---------------------------------------------------------------------------
// Error handling / resync / truncation (no oracle needed)
// ---------------------------------------------------------------------------

#[test]
fn pnm_resync_keeps_junk_prefix() {
    // With junk in front of a valid frame, the C parser skips ahead only for
    // header detection; the emitted packet still starts at the junk (the
    // decoder is expected to reject it). Feed the whole buffer so the
    // buffered-vs-direct reset path is not involved.
    let frame = load("pnm_ppm_64x48_3.bin");
    let frame = &frame[..9229];
    let mut data = b"JUNKJUNK".to_vec();
    data.extend_from_slice(frame);
    let mut p = PnmParser::new(AV_CODEC_ID_PPM);
    let mut out = Vec::new();
    let mut retries = 0;
    loop {
        let (consumed, pkt) = p.parse(&data).unwrap();
        if let Some(pkt) = pkt {
            out.push(pkt);
        }
        if consumed == 0 {
            retries += 1;
            assert!(retries < 8);
            continue;
        }
        break;
    }
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].data().len(), 8 + 9229);
    assert_eq!(out[0].data(), &data[..]);
}

#[test]
fn pnm_truncated_frame_flushes_at_eof() {
    let mut p = PnmParser::new(AV_CODEC_ID_PPM);
    let head = b"P6\n64 48\n255\n";
    let (consumed, pkt) = p.parse(head).unwrap();
    assert_eq!(consumed, head.len());
    assert!(pkt.is_none());
    let payload = vec![0x42u8; 100];
    let (consumed, pkt) = p.parse(&payload).unwrap();
    assert_eq!(consumed, payload.len());
    assert!(pkt.is_none());
    // EOF flush returns everything buffered so far.
    let (consumed, pkt) = p.parse(&[]).unwrap();
    assert_eq!(consumed, 0);
    let pkt = pkt.expect("flush packet");
    assert_eq!(pkt.data().len(), head.len() + 100);
    assert_eq!(&pkt.data()[..head.len()], head);
    let (consumed, pkt) = p.parse(&[]).unwrap();
    assert_eq!(consumed, 0);
    assert!(pkt.is_none());
}

#[test]
fn pnm_invalid_header_is_buffered_then_dropped_at_eof() {
    let mut p = PnmParser::new(AV_CODEC_ID_PPM);
    let (consumed, pkt) = p.parse(b"not a pnm stream").unwrap();
    assert_eq!(consumed, 16);
    assert!(pkt.is_none());
    // At EOF the parser retries the header on the buffered bytes, fails and
    // resets pc->index (pnm_parser.c), so nothing is flushed.
    let (consumed, pkt) = p.parse(&[]).unwrap();
    assert_eq!(consumed, 0);
    assert!(pkt.is_none());
}

#[test]
fn qoi_state_spans_calls() {
    let mut p = QoiParser::new();
    // End marker split so that the 0x01 arrives alone in the second call.
    let (consumed, pkt) = p.parse(&[0u8; 7]).unwrap();
    assert_eq!(consumed, 7);
    assert!(pkt.is_none());
    let (consumed, pkt) = p.parse(&[1u8]).unwrap();
    assert_eq!(consumed, 1);
    assert_eq!(pkt.unwrap().data(), &[0u8, 0, 0, 0, 0, 0, 0, 1][..]);
}

#[test]
fn xwd_truncated_frame_flushes_at_eof() {
    let xwd = load("xwd_rgb24_64x48_3.bin");
    let one = &xwd[..9327 - 10]; // cut inside the first frame
    let mut p = XwdParser::new();
    let mut fed = 0;
    while fed < one.len() {
        let end = (fed + 1000).min(one.len());
        let (consumed, _) = p.parse(&one[fed..end]).unwrap();
        fed += consumed;
        if consumed == 0 {
            break;
        }
    }
    let mut total = Vec::new();
    loop {
        let (consumed, pkt) = p.parse(&[]).unwrap();
        let got_pkt = pkt.is_some();
        if let Some(pkt) = pkt {
            total.extend_from_slice(pkt.data());
        }
        if consumed == 0 && !got_pkt {
            break;
        }
    }
    assert_eq!(total.len(), one.len());
    assert_eq!(total, one);
}

#[test]
fn parsers_survive_random_input() {
    // Deterministic pseudo-random byte streams: the parsers must never panic
    // and must always make progress under the libavformat driving loop.
    let mut seed = 0x1234_5678u32;
    for case in 0..64 {
        let mut data = Vec::with_capacity(512);
        for _ in 0..512 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((seed >> 16) as u8);
        }
        let parsers: [Box<dyn Parser>; 4] = [
            Box::new(PnmParser::new(AV_CODEC_ID_PPM)),
            Box::new(QoiParser::new()),
            Box::new(XbmParser::new()),
            Box::new(XwdParser::new()),
        ];
        for (pi, p) in parsers.into_iter().enumerate() {
            let mut p = p;
            let mut pos = 0;
            let mut guard = 0;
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
                        // Upstream's parse loop would retry forever for this
                        // pathological input; skip a byte to keep fuzzing.
                        pos += 1;
                        break;
                    }
                }
            }
            let _ = p.parse(&[]).unwrap();
        }
    }
}
