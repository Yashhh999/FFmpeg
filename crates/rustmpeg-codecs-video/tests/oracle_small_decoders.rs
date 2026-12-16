//! Oracle tests for the small text/legacy decoders (`ansi`, `arbc`, `argo`).
//!
//! References were produced with system FFmpeg 9.1 (the oracle) and are
//! embedded as hex under `tests/{ansi,arbc,argo}/`:
//!
//! * `ansi` - real FATE samples `ansi/TRE-IOM5.ANS` and `ansi/ansi256.ans`.
//!   Packets are the TTY demuxer output with `-chars_per_frame 44100` at the
//!   default 25 fps (1764 bytes per packet). Full PAL8 references (plane +
//!   1024-byte palette) are stored RLE-compressed for the first two frames;
//!   every frame is additionally pinned by its MD5.
//! * `arbc` - no ARBC sample exists in the FATE suite, so a minimal AVI
//!   carrying hand-written ARBC packets was crafted and decoded by the
//!   oracle (`ffmpeg -i arbc.avi -f rawvideo -pix_fmt rgb24`). Every packet
//!   is exercised: all tile resolutions, 4x4 tiles, out-of-range tiles,
//!   negative overwrite accounting, a no-frame packet and P-frame updates.
//! * `argo` - the FATE argo-asf samples only carry ADPCM audio, so BRP
//!   containers (the real ARGO video demuxer) were crafted for a PAL8 and a
//!   BGR0 stream and decoded by the oracle
//!   (`ffmpeg -f argo_brp -i x.brp -fps_mode passthrough -f rawvideo`).
//!   The PAL8 stream covers PAL8/MAD1 types 2/5/6/7/8, AVCF, ALCD, RLEF,
//!   RLED and an unknown chunk; the BGR0 stream covers MAD1 types 7/8/12.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ANSI, AV_CODEC_ID_ARBC, AV_CODEC_ID_ARGO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{AnsiDecoder, ArbcDecoder, ArgoDecoder};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket};

fn hexb(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    assert_eq!(digits.len() % 2, 0, "odd hex digit count");
    digits
        .chunks_exact(2)
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).unwrap();
            let lo = (c[1] as char).to_digit(16).unwrap();
            (hi * 16 + lo) as u8
        })
        .collect()
}

fn sizes(s: &str) -> Vec<usize> {
    s.split_whitespace().map(|t| t.parse().unwrap()).collect()
}

fn md5_hex(data: &[u8]) -> String {
    AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn rle_decode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for pair in data.chunks_exact(2) {
        out.extend(std::iter::repeat_n(pair[1], pair[0] as usize + 1));
    }
    out
}

fn split_refs(refs: &[u8], frame_size: usize) -> Vec<&[u8]> {
    assert_eq!(refs.len() % frame_size, 0, "reference is not frame-aligned");
    refs.chunks_exact(frame_size).collect()
}

// ------------------------------------------------------------------ ANSI

/// TTY demuxer packet size: `av_q2d(1/25) * chars_per_frame(44100)`.
const ANSI_PKT: usize = 44100 / 25;
/// PAL8 640x400 plane plus the 1024-byte palette.
const ANSI_FRAME: usize = 640 * 400 + 1024;

fn ansi_frames(packets_hex: &str) -> Vec<Vec<u8>> {
    let packets = hexb(packets_hex);
    let mut dec = AnsiDecoder::new();
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ANSI);
    // The TTY demuxer leaves width/height unset: the decoder defaults to
    // 80x25 characters (640x400).
    par.width = 0;
    par.height = 0;
    dec.open(&par).unwrap();
    let mut frames = Vec::new();
    for chunk in packets.chunks(ANSI_PKT) {
        dec.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (640, 400));
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!(f.linesize[0], 640);
        let mut raw = Vec::with_capacity(ANSI_FRAME);
        raw.extend_from_slice(f.plane(0));
        raw.extend_from_slice(f.plane(1));
        assert_eq!(raw.len(), ANSI_FRAME);
        frames.push(raw);
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    frames
}

fn check_ansi(packets_hex: &str, md5_txt: &str, prefix_rle_hex: &str) {
    let frames = ansi_frames(packets_hex);
    let expected_md5: Vec<&str> = md5_txt.split_whitespace().collect();
    assert!(!expected_md5.is_empty());
    assert_eq!(frames.len(), expected_md5.len(), "frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected_md5).enumerate() {
        assert_eq!(&md5_hex(frame), want, "frame {i} md5 mismatch");
    }
    // Full byte references for the documented prefix.
    let prefix = rle_decode(&hexb(prefix_rle_hex));
    assert_eq!(prefix.len() % ANSI_FRAME, 0);
    let n = prefix.len() / ANSI_FRAME;
    assert!(n >= 1 && n <= frames.len());
    let got: Vec<u8> = frames
        .iter()
        .take(n)
        .flat_map(|f| f.iter().copied())
        .collect();
    assert_eq!(got, prefix, "prefix frame bytes mismatch");
}

#[test]
fn ansi_fate_tre_iom5_pixel_exact() {
    check_ansi(
        include_str!("ansi/tre_iom5_packets.hex"),
        include_str!("ansi/tre_iom5_md5.txt"),
        include_str!("ansi/tre_iom5_ref_prefix.rle.hex"),
    );
}

#[test]
fn ansi_fate_ansi256_pixel_exact() {
    check_ansi(
        include_str!("ansi/ansi256_packets.hex"),
        include_str!("ansi/ansi256_md5.txt"),
        include_str!("ansi/ansi256_ref_prefix.rle.hex"),
    );
}

#[test]
fn ansi_open_rejects_bad_dimensions() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ANSI);
    par.width = 641; // not a multiple of FONT_WIDTH
    par.height = 400;
    assert_eq!(AnsiDecoder::new().open(&par).unwrap_err(), -22); // AVERROR(EINVAL)
}

#[test]
fn ansi_truncated_and_garbage_never_panics() {
    let packets = hexb(include_str!("ansi/ansi256_packets.hex"));
    let mut lens: Vec<usize> = (0..=64).collect();
    lens.extend([
        100,
        500,
        1000,
        1763,
        1764,
        1765,
        5000,
        packets.len() - 1,
        packets.len(),
    ]);
    for len in lens {
        let mut dec = AnsiDecoder::new();
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ANSI);
        par.width = 640;
        par.height = 400;
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&packets[..len.min(packets.len())])));
        while dec.receive_frame().is_ok() {}
    }
    // Escape-heavy garbage, including screen-mode and cursor codes.
    let garbage: Vec<u8> = (0..8192)
        .map(|i| {
            [
                0x1B, b'[', b'9', b'9', b'm', 0x0A, 0x0C, 0x1B, b'[', b'1', b'7', b'h',
            ][i % 12]
        })
        .collect();
    let mut dec = AnsiDecoder::new();
    let par = AVCodecParameters::new(0, AV_CODEC_ID_ANSI);
    dec.open(&par).unwrap();
    let _ = dec.send_packet(Some(&AVPacket::new(&garbage)));
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (640, 400));
    // A mode code only survives when a second argument is present (C
    // overwrites args[0] with the default mode otherwise). Mode 17 is 80x60
    // characters in an 8px font => height = 60<<4 = 960; the C decoder would
    // reject this resize because of its max_pixels=640*480 default, which
    // this crate does not model (see ansi.rs module docs).
    dec.send_packet(Some(&AVPacket::new(b"\x1b[17;0h")))
        .unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (640, 960));
    dec.send_packet(Some(&AVPacket::new(b"\x1b[3;0h"))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (640, 400));
    dec.send_packet(Some(&AVPacket::new(b"\x1b[0;0h"))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (320, 200));
}

// ------------------------------------------------------------------ ARBC

const ARBC_W: i32 = 64;
const ARBC_H: i32 = 48;
const ARBC_FRAME: usize = (ARBC_W * ARBC_H * 3) as usize;

fn arbc_frames() -> Vec<Vec<u8>> {
    let payload = hexb(include_str!("arbc/arbc_packets.hex"));
    let sizes = sizes(include_str!("arbc/arbc_sizes.txt"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARBC);
    par.width = ARBC_W;
    par.height = ARBC_H;
    let mut dec = ArbcDecoder::new();
    dec.open(&par).unwrap();
    let mut frames = Vec::new();
    let mut off = 0usize;
    for &sz in &sizes {
        dec.send_packet(Some(&AVPacket::new(&payload[off..off + sz])))
            .unwrap();
        off += sz;
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!((f.width, f.height), (ARBC_W, ARBC_H));
                assert_eq!(f.format, 2); // AV_PIX_FMT_RGB24
                frames.push(f.plane(0).to_vec());
            }
            Err(e) => assert_eq!(e, rustmpeg_codec_core::traits::AVERROR_EAGAIN),
        }
    }
    assert_eq!(off, payload.len());
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    frames
}

#[test]
fn arbc_crafted_avi_pixel_exact() {
    let frames = arbc_frames();
    let refs = hexb(include_str!("arbc/arbc_ref.hex"));
    let expected = split_refs(&refs, ARBC_FRAME);
    assert_eq!(frames.len(), expected.len());
    for (i, (got, want)) in frames.iter().zip(expected).enumerate() {
        assert_eq!(got, want, "frame {i}");
    }
}

#[test]
fn arbc_no_segment_packet_emits_no_frame() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARBC);
    par.width = 16;
    par.height = 16;
    let mut dec = ArbcDecoder::new();
    dec.open(&par).unwrap();
    let mut pkt = vec![0u8; 8];
    pkt.extend_from_slice(&0u16.to_le_bytes());
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    assert_eq!(
        dec.receive_frame().unwrap_err(),
        rustmpeg_codec_core::traits::AVERROR_EAGAIN
    );
}

#[test]
fn arbc_malformed_never_panics() {
    let payload = hexb(include_str!("arbc/arbc_packets.hex"));
    let sizes = sizes(include_str!("arbc/arbc_sizes.txt"));
    let mut off = 0usize;
    for &sz in &sizes {
        let pkt = &payload[off..off + sz];
        off += sz;
        let mut cuts: Vec<usize> = (0..=sz.min(40)).collect();
        cuts.extend([sz / 2, sz.saturating_sub(1), sz]);
        for cut in cuts {
            let mut dec = ArbcDecoder::new();
            let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARBC);
            par.width = ARBC_W;
            par.height = ARBC_H;
            dec.open(&par).unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
            let _ = dec.receive_frame();
            dec.send_packet(None).unwrap();
            let _ = dec.receive_frame();
        }
    }
    // Random-ish garbage with plausible segment counts.
    for n in [0usize, 1, 2, 9, 10, 11, 64, 1000] {
        let garbage: Vec<u8> = (0..n).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        let mut dec = ArbcDecoder::new();
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARBC);
        par.width = ARBC_W;
        par.height = ARBC_H;
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&garbage)));
        let _ = dec.receive_frame();
    }
}

#[test]
fn arbc_open_rejects_empty_dimensions() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARBC);
    par.width = 0;
    par.height = 16;
    assert_eq!(
        ArbcDecoder::new().open(&par).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

// ------------------------------------------------------------------ ARGO

fn argo_frame_bytes(f: &AVFrame) -> Vec<u8> {
    let mut v = f.plane(0).to_vec();
    if f.format == AV_PIX_FMT_PAL8 {
        v.extend_from_slice(f.plane(1));
    }
    v
}

fn argo_frames(packets_hex: &str, sizes_txt: &str, w: i32, h: i32, depth: i32) -> Vec<Vec<u8>> {
    let payload = hexb(packets_hex);
    let sizes = sizes(sizes_txt);
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARGO);
    par.width = w;
    par.height = h;
    par.bits_per_coded_sample = depth;
    let mut dec = ArgoDecoder::new();
    dec.open(&par).unwrap();
    let mut frames = Vec::new();
    let mut off = 0usize;
    for &sz in &sizes {
        dec.send_packet(Some(&AVPacket::new(&payload[off..off + sz])))
            .unwrap();
        off += sz;
        match dec.receive_frame() {
            Ok(f) => {
                assert_eq!((f.width, f.height), (w, h));
                frames.push(argo_frame_bytes(&f));
            }
            Err(e) => assert_eq!(e, rustmpeg_codec_core::traits::AVERROR_EAGAIN),
        }
    }
    assert_eq!(off, payload.len());
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    frames
}

fn check_argo(packets_hex: &str, sizes_txt: &str, refs_hex: &str, w: i32, h: i32, depth: i32) {
    let frames = argo_frames(packets_hex, sizes_txt, w, h, depth);
    let refs = hexb(refs_hex);
    let frame_size = frames.first().map_or(0, Vec::len);
    assert!(frame_size > 0);
    let expected = split_refs(&refs, frame_size);
    assert_eq!(frames.len(), expected.len(), "frame count");
    for (i, (got, want)) in frames.iter().zip(expected).enumerate() {
        assert_eq!(got, want, "frame {i}");
    }
}

#[test]
fn argo_pal8_crafted_brp_pixel_exact() {
    check_argo(
        include_str!("argo/argo_pal8_packets.hex"),
        include_str!("argo/argo_pal8_sizes.txt"),
        include_str!("argo/argo_pal8_ref.hex"),
        32,
        16,
        8,
    );
}

#[test]
fn argo_bgr0_crafted_brp_pixel_exact() {
    check_argo(
        include_str!("argo/argo_bgr0_packets.hex"),
        include_str!("argo/argo_bgr0_sizes.txt"),
        include_str!("argo/argo_bgr0_ref.hex"),
        48,
        24,
        24,
    );
}

#[test]
fn argo_open_rejects_unsupported_parameters() {
    // Odd dimensions.
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARGO);
    par.width = 33;
    par.height = 16;
    par.bits_per_coded_sample = 8;
    assert_eq!(
        ArgoDecoder::new().open(&par).unwrap_err(),
        AVERROR_PATCHWELCOME
    );

    // Unsupported depth.
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARGO);
    par.width = 32;
    par.height = 16;
    par.bits_per_coded_sample = 16;
    assert_eq!(
        ArgoDecoder::new().open(&par).unwrap_err(),
        AVERROR_PATCHWELCOME
    );
}

#[test]
fn argo_mad1_type3_is_patchwelcome() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARGO);
    par.width = 32;
    par.height = 16;
    par.bits_per_coded_sample = 8;
    let mut dec = ArgoDecoder::new();
    dec.open(&par).unwrap();
    // MAD1, type 3, size=1, then x/y/count/fill bytes.
    let pkt = [b'M', b'A', b'D', b'1', 3, 1, 0, 0, 0, 1, 0x55];
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap_err(),
        AVERROR_PATCHWELCOME
    );
}

#[test]
fn argo_bgr0_unterminated_mad1_is_invaliddata() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARGO);
    par.width = 48;
    par.height = 24;
    par.bits_per_coded_sample = 24;
    let mut dec = ArgoDecoder::new();
    dec.open(&par).unwrap();
    // MAD1 type 12 with a zero bitmask, then EOF instead of the 0xFF the C
    // decoder requires at the end of decode_mad1_24.
    let mut pkt = b"MAD1\x0C".to_vec();
    pkt.extend_from_slice(&[0u8; 9]);
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn argo_malformed_never_panics() {
    for (depth, w, h) in [(8i32, 32i32, 16i32), (24, 48, 24), (8, 2, 2), (24, 2, 2)] {
        let seed: Vec<u8> = (0..512).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        for cut in 0..=seed.len().min(160) {
            let mut dec = ArgoDecoder::new();
            let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARGO);
            par.width = w;
            par.height = h;
            par.bits_per_coded_sample = depth;
            dec.open(&par).unwrap();
            let _ = dec.send_packet(Some(&AVPacket::new(&seed[..cut])));
            let _ = dec.receive_frame();
        }
        // Every chunk tag followed by garbage, plus truncations of the
        // embedded packets of the matching stream.
        for tag in [
            b"MAD1", b"PAL8", b"AVCF", b"ALCD", b"RLEF", b"RLED", b"ZZZZ",
        ] {
            for n in [0usize, 1, 4, 8, 32, 700] {
                let mut pkt = tag.to_vec();
                pkt.extend((0..n).map(|i| ((i * 97 + 3) & 0xFF) as u8));
                let mut dec = ArgoDecoder::new();
                let mut par = AVCodecParameters::new(0, AV_CODEC_ID_ARGO);
                par.width = w;
                par.height = h;
                par.bits_per_coded_sample = depth;
                dec.open(&par).unwrap();
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
                let _ = dec.receive_frame();
            }
        }
    }
}
