//! Oracle differential tests for the WebP decoder/parser.
//!
//! Fixtures under `tests/webp/` are generated with system FFmpeg 9.1
//! (libwebp encoder for the bitstreams, the FFmpeg `webp` / `webp_anim`
//! decoders for the raw references). Every decoded plane must be byte-exact
//! against the oracle output.
//!
//! Fixture matrix (all `.raw` files are the oracle's `-f rawvideo` output in
//! the decoder's native pixel format):
//!
//! | fixture                 | oracle pix_fmt | covers                                  |
//! |-------------------------|----------------|-----------------------------------------|
//! | lossy.webp              | yuv420p        | VP8 chunk, no alpha                     |
//! | lossless.webp           | argb           | VP8L, no transforms                     |
//! | alpha_lossy.webp        | yuva420p       | ALPH (VP8L compressed), VP8             |
//! | alpha_lossless.webp     | argb           | VP8L with alpha, predictor transform    |
//! | odd_lossy.webp          | yuv420p        | odd 37x23 VP8                           |
//! | odd_lossless.webp       | argb           | odd 37x23 VP8L                          |
//! | odd_alpha_lossy.webp    | yuva420p       | odd 37x23 ALPH+VP8                      |
//! | pal16.webp              | argb           | color-indexing (packed <=16 colors)     |
//! | pal16_small.webp        | argb           | palette path, <=300 pixels branch       |
//! | pal_many.webp           | argb           | color-indexing (>16 colors)             |
//! | one.webp                | argb           | 1x1 VP8L                                |
//! | one_lossy.webp          | yuv420p        | 1x1 VP8                                 |
//! | crafted_f{0..3}.webp    | yuva420p       | raw ALPH + alpha filters 0..3           |
//! | anim.webp               | argb           | ANMF, ARGB canvas                       |
//! | anim_lossy.webp         | yuva420p       | ANMF, YUVA canvas                       |
//! | anim_alpha.webp         | argb           | ANMF lossless with alpha                |
//! | anim_lossy_alpha.webp   | yuva420p       | ANMF lossy + ALPH (filter horizontal)   |
//! | anim_sub.webp           | argb           | ANMF multi-frame canvas                 |
//! | anim_dispose.webp       | argb           | ANMF dispose / no-blend flags           |
//! | mixed_up.webp           | argb+yuva420p  | YUVA canvas -> ARGB upgrade             |
//! | mixed_down.webp         | argb+yuva420p  | YUVA subframe blended into ARGB canvas  |
//!
//! The `crafted_f*` files are `alpha_lossy.webp` with the ALPH chunk
//! re-written (raw compression, chosen filter); their references come from
//! the same system FFmpeg decoder.
//!
//! The mixed animations splice ANMF frames from the lossy and lossless
//! animations (same 64x48 canvas). For those two references of different
//! formats exist: a frame is compared against the reference stream that
//! matches the format our decoder produced for it (the other is a swscale
//! conversion, not a decoder output).
//!
//! Regeneration (system FFmpeg 9.1; every `X.webp` is encoded with
//! `-c:v libwebp` and every `X.<pix_fmt>.raw` is
//! `ffmpeg -i X.webp -f rawvideo -pix_fmt <pix_fmt> X.<pix_fmt>.raw`):
//! * stills: `testsrc2=size=64x48:rate=1` (`-lossless 0|1`, `-pix_fmt
//!   yuva420p` / alphamerge for alpha); odd sizes via `scale=37:23`; palette
//!   cases from `smptebars` and a nearest-upscaled testsrc2; 1x1 from
//!   `color=0x336699:size=1x1`.
//! * animations: `testsrc2=size=64x48:rate=5 -frames:v 3 -loop 0`
//!   (`-lossless 0|1`, alpha via alphamerge); `anim_sub` from three
//!   generated PNGs so frames differ only in small regions.

use rustmpeg_codec_core::traits::{Decoder, Parser, AVERROR_EAGAIN};
use rustmpeg_codecs_image::webp::{
    decode_webp, WebpAnimDecoder, WebpAnimReader, WebpDecoder, WebpImage, WebpParser,
};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_INVALIDDATA};

fn load(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/webp/{name}"))
        .unwrap_or_else(|e| panic!("missing fixture tests/webp/{name}: {e}"))
}

/// All planes of a decoded image concatenated in plane order (the layout of
/// ffmpeg's `-f rawvideo` output for the same pixel format).
fn planes_concat(img: &WebpImage) -> Vec<u8> {
    let mut v = Vec::new();
    for i in 0..4 {
        v.extend_from_slice(&img.planes[i]);
    }
    v
}

fn assert_bytes_exact(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: output size");
    if got != want {
        let first = got
            .iter()
            .zip(want)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(want.len()));
        let end = (first + 8).min(got.len()).min(want.len());
        panic!(
            "{what}: first mismatch at byte {first}: got {:02x?} want {:02x?}",
            &got[first..end],
            &want[first..end]
        );
    }
}

fn check_still(webp: &str, raw: &str, fmt: i32) {
    let img = decode_webp(&load(webp)).unwrap_or_else(|e| panic!("{webp}: decode error {e}"));
    assert_eq!(img.format, fmt, "{webp}: pixel format");
    assert_bytes_exact(webp, &planes_concat(&img), &load(raw));
}

fn frame_bytes(fmt: i32, w: usize, h: usize) -> usize {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    match fmt {
        AV_PIX_FMT_ARGB => w * h * 4,
        AV_PIX_FMT_YUV420P => w * h + cw * ch + cw * ch,
        AV_PIX_FMT_YUVA420P => w * h + cw * ch + cw * ch + w * h,
        other => panic!("unexpected frame format {other}"),
    }
}

/// Decode every ANMF of `webp` and compare each canvas frame to the oracle
/// stream matching its pixel format.
fn check_anim(webp: &str, refs: &[(i32, &str)], expected_frames: usize) {
    check_anim_opt(webp, refs, expected_frames, false);
}

/// Like [`check_anim`]; `use_bg` feeds the ANIM background color as extradata
/// (the demuxer's `usebgcolor=1` option).
fn check_anim_opt(webp: &str, refs: &[(i32, &str)], expected_frames: usize, use_bg: bool) {
    let data = load(webp);
    let mut reader = WebpAnimReader::new(&data).unwrap_or_else(|e| panic!("{webp}: {e}"));
    let (w, h) = (reader.canvas_width as usize, reader.canvas_height as usize);
    let mut dec = WebpAnimDecoder::new(reader.canvas_width, reader.canvas_height);
    if use_bg {
        let bg = reader.background_argb;
        // demuxer extradata is the ANIM bytes in file order (B,G,R,A)
        dec.set_background_extradata(&[bg[3], bg[2], bg[1], bg[0]]);
    }
    let ref_data: Vec<(i32, Vec<u8>)> = refs.iter().map(|&(f, n)| (f, load(n))).collect();

    let mut i = 0usize;
    while let Some(pkt) = reader.next_packet() {
        let af = dec
            .decode_anmf(&pkt.data, pkt.key_frame)
            .unwrap_or_else(|e| panic!("{webp}: frame {i}: decode error {e}"));
        let fmt = af.frame.format;
        let (_, r) = ref_data
            .iter()
            .find(|(f, _)| *f == fmt)
            .unwrap_or_else(|| panic!("{webp}: frame {i}: no oracle stream for fmt {fmt}"));
        let fs = frame_bytes(fmt, w, h);
        assert!(
            r.len() >= (i + 1) * fs,
            "{webp}: frame {i}: oracle stream short ({} < {})",
            r.len(),
            (i + 1) * fs
        );
        assert_bytes_exact(
            &format!("{webp}: frame {i}"),
            &planes_concat(&af.frame),
            &r[i * fs..(i + 1) * fs],
        );
        assert_eq!(af.duration, pkt.duration_ms as i32, "{webp}: frame {i} duration");
        i += 1;
    }
    assert_eq!(i, expected_frames, "{webp}: decoded frame count");
}

// ---------------------------------------------------------------------------
// Still images
// ---------------------------------------------------------------------------

#[test]
fn still_lossy_yuv420p() {
    check_still("lossy.webp", "lossy.yuv420p.raw", AV_PIX_FMT_YUV420P);
}

#[test]
fn still_lossless_argb() {
    check_still("lossless.webp", "lossless.argb.raw", AV_PIX_FMT_ARGB);
}

#[test]
fn still_lossy_alpha_yuva420p() {
    check_still(
        "alpha_lossy.webp",
        "alpha_lossy.yuva420p.raw",
        AV_PIX_FMT_YUVA420P,
    );
}

#[test]
fn still_lossless_alpha_argb() {
    check_still(
        "alpha_lossless.webp",
        "alpha_lossless.argb.raw",
        AV_PIX_FMT_ARGB,
    );
}

#[test]
fn still_odd_dimensions() {
    check_still("odd_lossy.webp", "odd_lossy.yuv420p.raw", AV_PIX_FMT_YUV420P);
    check_still("odd_lossless.webp", "odd_lossless.argb.raw", AV_PIX_FMT_ARGB);
    check_still(
        "odd_alpha_lossy.webp",
        "odd_alpha_lossy.yuva420p.raw",
        AV_PIX_FMT_YUVA420P,
    );
}

#[test]
fn still_palette_paths() {
    check_still("pal16.webp", "pal16.argb.raw", AV_PIX_FMT_ARGB);
    check_still("pal16_small.webp", "pal16_small.argb.raw", AV_PIX_FMT_ARGB);
    check_still("pal_many.webp", "pal_many.argb.raw", AV_PIX_FMT_ARGB);
}

#[test]
fn still_tiny() {
    check_still("one.webp", "one.argb.raw", AV_PIX_FMT_ARGB);
    check_still("one_lossy.webp", "one_lossy.yuv420p.raw", AV_PIX_FMT_YUV420P);
}

/// ALPH with raw compression and each alpha filter method (0..3).
#[test]
fn still_alpha_filters_raw() {
    for m in 0..4 {
        check_still(
            &format!("crafted_f{m}.webp"),
            &format!("crafted_f{m}.yuva420p.raw"),
            AV_PIX_FMT_YUVA420P,
        );
    }
}

/// Lossless transform coverage: the transform sequence is exposed on
/// `WebpImage`; these are the sequences libwebp actually wrote for the
/// fixtures (verified against the oracle pixels above).
#[test]
fn still_lossless_transform_coverage() {
    let cases: &[(&str, &[u8])] = &[
        ("lossless.webp", &[]),
        ("odd_lossless.webp", &[0, 1]),     // predictor, color
        ("alpha_lossless.webp", &[0, 1]),   // predictor, color
        ("pal16.webp", &[3, 0]),            // color indexing (packed), predictor
        ("pal_many.webp", &[3, 0]),         // color indexing (>16 colors), predictor
        ("pal16_small.webp", &[3, 0]),      // palette path <=300 pixels
        ("one.webp", &[3]),
    ];
    // Note: libwebp never emitted SUBTRACT_GREEN for these fixtures; that
    // transform is covered by the unit test `subtract_green_transform_wraps`.
    for (file, expected) in cases {
        let img = decode_webp(&load(file)).unwrap();
        assert_eq!(&img.transforms, expected, "{file}: transform sequence");
    }
}

// ---------------------------------------------------------------------------
// Animation
// ---------------------------------------------------------------------------

#[test]
fn anim_lossless_canvas() {
    check_anim("anim.webp", &[(AV_PIX_FMT_ARGB, "anim.argb.raw")], 3);
}

#[test]
fn anim_lossy_canvas() {
    check_anim(
        "anim_lossy.webp",
        &[(AV_PIX_FMT_YUVA420P, "anim_lossy.yuva420p.raw")],
        3,
    );
}

#[test]
fn anim_lossless_alpha() {
    check_anim(
        "anim_alpha.webp",
        &[(AV_PIX_FMT_ARGB, "anim_alpha.argb.raw")],
        3,
    );
}

#[test]
fn anim_lossy_alpha_filtered() {
    check_anim(
        "anim_lossy_alpha.webp",
        &[(AV_PIX_FMT_YUVA420P, "anim_lossy_alpha.yuva420p.raw")],
        3,
    );
}

#[test]
fn anim_multi_frame() {
    check_anim("anim_sub.webp", &[(AV_PIX_FMT_ARGB, "anim_sub.argb.raw")], 3);
}

#[test]
fn anim_dispose_no_blend() {
    check_anim(
        "anim_dispose.webp",
        &[(AV_PIX_FMT_ARGB, "anim_dispose.argb.raw")],
        3,
    );
}

#[test]
fn anim_canvas_upgrade_yuva_to_argb() {
    check_anim(
        "mixed_up.webp",
        &[
            (AV_PIX_FMT_ARGB, "mixed_up.argb.raw"),
            (AV_PIX_FMT_YUVA420P, "mixed_up.yuva420p.raw"),
        ],
        3,
    );
}

#[test]
fn anim_yuva_subframe_into_argb_canvas() {
    check_anim(
        "mixed_down.webp",
        &[
            (AV_PIX_FMT_ARGB, "mixed_down.argb.raw"),
            (AV_PIX_FMT_YUVA420P, "mixed_down.yuva420p.raw"),
        ],
        3,
    );
}

#[test]
fn anim_background_color_from_anim_chunk() {
    // ANIM background (opaque white) fed like the demuxer's usebgcolor option
    check_anim_opt(
        "anim_alpha.webp",
        &[(AV_PIX_FMT_ARGB, "anim_alpha_bg.argb.raw")],
        3,
        true,
    );
}

#[test]
fn anim_loop_and_delay_handling() {
    let data = load("anim.webp");
    let mut r = WebpAnimReader::new(&data).unwrap();
    assert_eq!((r.canvas_width, r.canvas_height), (64, 48));
    assert_eq!(r.loop_count, 0, "-loop 0 = infinite");
    // ANIM stores BGRA 0xFFFFFFFF (opaque white); exposed as A,R,G,B. The
    // decoder ignores it unless the demuxer's usebgcolor option passes it as
    // extradata (default off, matching the oracle runs).
    assert_eq!(r.background_argb, [255, 255, 255, 255]);
    // default demuxer behaviour: ignore the loop flag, play once
    let mut n = 0;
    while let Some(p) = r.next_packet() {
        assert_eq!(p.duration_ms, 200);
        assert_eq!(p.packet_duration_ms, 200);
        assert_eq!(p.key_frame, n == 0);
        n += 1;
    }
    assert_eq!(n, 3);

    // honouring a (patched) finite loop count replays the frames
    let mut r = WebpAnimReader::new(&data).unwrap();
    r.ignore_loop = false;
    r.loop_count = 2;
    let mut n = 0;
    while r.next_packet().is_some() {
        n += 1;
    }
    assert_eq!(n, 6);

    // a delay below min_delay is replaced by default_delay
    let data = load("anim_sub.webp");
    let mut r = WebpAnimReader::new(&data).unwrap();
    r.min_delay = 1000;
    let p = r.next_packet().unwrap();
    assert_eq!(p.duration_ms, 40);
    assert_eq!(p.packet_duration_ms, 100);
}

// ---------------------------------------------------------------------------
// Error behaviour
// ---------------------------------------------------------------------------

#[test]
fn animation_file_rejected_by_still_decoder() {
    // the still `webp` decoder skips ANIM/ANMF and finds no image data
    let err = decode_webp(&load("anim.webp")).unwrap_err();
    assert_eq!(err, AVERROR_INVALIDDATA);
}

#[test]
fn still_image_rejected_by_anim_reader() {
    assert!(WebpAnimReader::new(&load("lossless.webp")).is_err());
}

#[test]
fn truncated_inputs_never_panic() {
    for file in [
        "lossy.webp",
        "lossless.webp",
        "alpha_lossy.webp",
        "alpha_lossless.webp",
        "pal16.webp",
        "pal16_small.webp",
        "one.webp",
        "anim.webp",
        "anim_lossy.webp",
        "anim_dispose.webp",
        "mixed_up.webp",
    ] {
        let data = load(file);
        let mut cuts: Vec<usize> = (0..64.min(data.len())).collect();
        cuts.extend((0..data.len()).step_by(7));
        cuts.push(data.len());
        cuts.sort_unstable();
        cuts.dedup();
        for n in cuts {
            let _ = decode_webp(&data[..n]);
            if let Ok(mut r) = WebpAnimReader::new(&data[..n]) {
                let mut d = WebpAnimDecoder::new(r.canvas_width, r.canvas_height);
                while let Some(p) = r.next_packet() {
                    let _ = d.decode_anmf(&p.data, p.key_frame);
                }
            }
        }
    }
}

#[test]
fn corrupted_inputs_never_panic() {
    // flip bytes inside the lossless payload; must never panic
    let mut data = load("pal16.webp");
    // start after the VP8L dimensions (header bits) so allocations stay bounded
    for i in 25..data.len().min(200) {
        data[i] ^= 0xA5;
        let _ = decode_webp(&data);
        data[i] ^= 0xA5;
    }
}

// ---------------------------------------------------------------------------
// Decoder / parser plumbing
// ---------------------------------------------------------------------------

#[test]
fn still_decoder_trait_roundtrip() {
    let mut dec = WebpDecoder::new();
    dec.open(&rustmpeg_codec_core::codec_par::AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_WEBP,
    ))
    .unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    let pkt = AVPacket::new(&load("pal16_small.webp"));
    dec.send_packet(Some(&pkt)).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, AV_PIX_FMT_ARGB);
    assert_eq!((f.width, f.height), (16, 16));
    assert_eq!(f.plane(0), &load("pal16_small.argb.raw")[..]);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}

#[test]
fn anim_decoder_trait_roundtrip() {
    let data = load("anim_sub.webp");
    let reader = WebpAnimReader::new(&data).unwrap();
    let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_WEBP_ANIM,
    );
    par.width = reader.canvas_width;
    par.height = reader.canvas_height;
    let mut dec = WebpAnimDecoder::new(reader.canvas_width, reader.canvas_height);
    dec.open(&par).unwrap();

    let mut r = WebpAnimReader::new(&data).unwrap();
    let mut n = 0;
    while let Some(p) = r.next_packet() {
        let mut pkt = AVPacket::new(&p.data);
        if p.key_frame {
            pkt.flags |= pkt_flag::KEY;
        }
        dec.send_packet(Some(&pkt)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_ARGB);
        assert_eq!(f.pkt_duration, 40);
        n += 1;
    }
    assert_eq!(n, 3);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}

#[test]
fn parser_splits_real_files() {
    let a = load("lossless.webp");
    let b = load("lossy.webp");
    let mut stream = Vec::new();
    stream.extend_from_slice(&a);
    stream.extend_from_slice(&b);

    let mut p = WebpParser::new();
    let mut packets: Vec<Vec<u8>> = Vec::new();
    // feed in arbitrary chunks
    for chunk in stream.chunks(97) {
        let (consumed, pkt) = p.parse(chunk).unwrap();
        assert_eq!(consumed, chunk.len());
        if let Some(pkt) = pkt {
            packets.push(pkt.data().to_vec());
        }
    }
    while let Some(pkt) = p.next_packet() {
        packets.push(pkt.data().to_vec());
    }
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0], a);
    assert_eq!(packets[1], b);
    assert_eq!(p.codec_id(), rustmpeg_codec_core::codec_id::AV_CODEC_ID_WEBP);
}
