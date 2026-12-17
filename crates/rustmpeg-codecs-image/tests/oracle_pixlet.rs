//! Oracle tests for the Pixlet decoder against the FATE sample
//! `pixlet/pixlet_rgb.mov`, decoded with system ffmpeg 9.1.
//!
//! Fixture provenance is documented in `tests/pixlet/README.md`. The embedded
//! reference is the raw `yuv420p16le` output of ffmpeg 9.1; its adler32
//! (initial value 0, as used by the `framecrc` muxer) equals the official FATE
//! checksum `0x93f1ba6d`.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PIXLET, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_codecs_image::pixlet::{PixletDecoder, decode_pixlet};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};

const PKT: &[u8] = include_bytes!("pixlet/pixlet_rgb.pkt");
const REF: &[u8] = include_bytes!("pixlet/pixlet_rgb.yuv420p16le.raw");

const W: usize = 13;
const H: usize = 9;
const FMT_YUV420P16LE: i32 = 45;

/// adler32 with the given initial value (FFmpeg `av_adler32_update`).
fn adler32(init: u32, data: &[u8]) -> u32 {
    const BASE: u32 = 65521;
    let mut a = init & 0xFFFF;
    let mut b = (init >> 16) & 0xFFFF;
    for &x in data {
        a = (a + u32::from(x)) % BASE;
        b = (b + a) % BASE;
    }
    (b << 16) | a
}

/// Copy the visible part of one plane, row by row, dropping stride padding.
fn visible_plane(frame: &AVFrame, plane: usize, pw: usize, ph: usize) -> Vec<u8> {
    let stride = frame.linesize[plane] as usize;
    let data = frame.plane(plane);
    let mut out = Vec::with_capacity(pw * ph * 2);
    for y in 0..ph {
        out.extend_from_slice(&data[y * stride..y * stride + pw * 2]);
    }
    out
}

fn decode_with(par: &AVCodecParameters) -> AVFrame {
    let mut dec = PixletDecoder::new();
    dec.open(par).unwrap();
    dec.send_packet(Some(&AVPacket::new(PKT))).unwrap();
    dec.receive_frame().unwrap()
}

#[test]
fn fate_pixlet_rgb_pixel_exact() {
    // The embedded reference must be exactly the FATE framecrc payload.
    assert_eq!(
        adler32(0, REF),
        0x93f1_ba6d,
        "embedded reference does not match tests/ref/fate/pixlet-rgb"
    );

    let frame = decode_pixlet(PKT).unwrap();
    assert_eq!(frame.format, FMT_YUV420P16LE);

    let mut got = visible_plane(&frame, 0, W, H);
    got.extend_from_slice(&visible_plane(&frame, 1, (W + 1) / 2, (H + 1) / 2));
    got.extend_from_slice(&visible_plane(&frame, 2, (W + 1) / 2, (H + 1) / 2));

    assert_eq!(got.len(), REF.len());
    for (i, (a, b)) in got.iter().zip(REF.iter()).enumerate() {
        assert_eq!(a, b, "byte {i} differs (plane data mismatch vs ffmpeg 9.1)");
    }
    assert_eq!(got, REF);
}

#[test]
fn frame_geometry_and_planes() {
    let frame = decode_pixlet(PKT).unwrap();
    assert_eq!(frame.width, W as i32);
    assert_eq!(frame.height, H as i32);
    // Real dimensions are 13x9; buffers are allocated for the 32-aligned
    // size, so every line is 32 (luma) / 16 (chroma) samples wide.
    assert_eq!(frame.linesize[0], 32 * 2);
    assert_eq!(frame.linesize[1], 16 * 2);
    assert_eq!(frame.linesize[2], 16 * 2);
    assert_eq!(frame.plane(0).len(), 32 * 32 * 2);
    assert_eq!(frame.plane(1).len(), 16 * 16 * 2);
    assert_eq!(frame.plane(2).len(), 16 * 16 * 2);
}

#[test]
fn extradata_is_ignored_like_upstream() {
    // pixlet.c never reads avctx->extradata; passing garbage must not change
    // the decoded pixels.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PIXLET);
    par.extradata = vec![0xAA; 18];
    let frame = decode_with(&par);
    assert_eq!(
        visible_plane(&frame, 0, W, H),
        visible_plane(&decode_pixlet(PKT).unwrap(), 0, W, H)
    );
}

#[test]
fn repeated_frames_reuse_filter_buffers_exactly() {
    // filter[1] is allocated once and reused across frames, exactly like
    // upstream; five consecutive decodes of the FATE packet must all equal
    // the one-frame oracle output (verified against ffmpeg -stream_loop).
    let mut dec = PixletDecoder::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PIXLET);
    dec.open(&par).unwrap();
    for n in 0..5 {
        dec.send_packet(Some(&AVPacket::new(PKT))).unwrap();
        let f = dec.receive_frame().unwrap();
        let mut got = visible_plane(&f, 0, W, H);
        got.extend_from_slice(&visible_plane(&f, 1, (W + 1) / 2, (H + 1) / 2));
        got.extend_from_slice(&visible_plane(&f, 2, (W + 1) / 2, (H + 1) / 2));
        assert_eq!(got, REF, "frame {n} differs");
    }
}

#[test]
fn decoder_trait_send_receive_flush() {
    let mut dec = PixletDecoder::new();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PIXLET);
    // Before open: upstream would not have a codec context; this port
    // rejects packets like the other image decoders.
    assert!(dec.send_packet(Some(&AVPacket::new(PKT))).is_err());
    dec.open(&par).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    dec.send_packet(Some(&AVPacket::new(PKT))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.width, W as i32);
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    // Flush clears the queue and the EOF state.
    dec.flush();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    dec.send_packet(Some(&AVPacket::new(PKT))).unwrap();
    assert!(dec.receive_frame().is_ok());
}

/// Patch one big-endian u32 field of the packet header.
fn patch_be32(pkt: &mut [u8], off: usize, v: u32) {
    pkt[off..off + 4].copy_from_slice(&v.to_be_bytes());
}

#[test]
fn header_errors_match_upstream_checks() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PIXLET);

    let cases: Vec<(&str, Box<dyn Fn(&mut [u8])>, i32)> = vec![
        (
            "pktsize too small",
            Box::new(|p: &mut [u8]| patch_be32(p, 0, 100)),
            AVERROR_INVALIDDATA,
        ),
        (
            "pktsize too large",
            Box::new(|p: &mut [u8]| patch_be32(p, 0, 999_999)),
            AVERROR_INVALIDDATA,
        ),
        (
            "wrong marker",
            Box::new(|p: &mut [u8]| patch_be32(p, 12, 2)),
            AVERROR_INVALIDDATA,
        ),
        (
            "levels != 4",
            Box::new(|p: &mut [u8]| patch_be32(p, 28, 5)),
            AVERROR_INVALIDDATA,
        ),
        (
            "depth 7",
            Box::new(|p: &mut [u8]| patch_be32(p, 32, 7)),
            AVERROR_INVALIDDATA,
        ),
        (
            "depth 16",
            Box::new(|p: &mut [u8]| patch_be32(p, 32, 16)),
            AVERROR_INVALIDDATA,
        ),
        // ff_set_dimensions rejects 0-sized pictures with AVERROR(EINVAL).
        (
            "width 0",
            Box::new(|p: &mut [u8]| patch_be32(p, 20, 0)),
            -22,
        ),
        (
            "height 0",
            Box::new(|p: &mut [u8]| patch_be32(p, 24, 0)),
            -22,
        ),
        (
            "width 0xFFFFFFFF",
            Box::new(|p: &mut [u8]| patch_be32(p, 20, u32::MAX)),
            AVERROR_INVALIDDATA,
        ),
        (
            "width 0x80000000",
            Box::new(|p: &mut [u8]| patch_be32(p, 20, 0x8000_0000)),
            AVERROR_INVALIDDATA,
        ),
        (
            "width 0x7FFFFFF0",
            Box::new(|p: &mut [u8]| patch_be32(p, 20, 0x7FFF_FFF0)),
            AVERROR_INVALIDDATA,
        ),
        (
            "height 0x7FFFFFF0",
            Box::new(|p: &mut [u8]| patch_be32(p, 24, 0x7FFF_FFF0)),
            AVERROR_INVALIDDATA,
        ),
    ];

    for (what, patch, expected) in cases {
        let mut pkt = PKT.to_vec();
        patch(&mut pkt);
        let mut dec = PixletDecoder::new();
        dec.open(&par).unwrap();
        let err = dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap_err();
        assert_eq!(err, expected, "case: {what}");
    }
}

#[test]
fn zero_scaling_is_rejected() {
    // First plane level-3 horizontal scaling factor (offset 44) == 0.
    let mut pkt = PKT.to_vec();
    patch_be32(&mut pkt, 44, 0);
    let mut dec = PixletDecoder::new();
    dec.open(&AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_PIXLET,
    ))
    .unwrap();
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn every_truncation_is_an_error_not_a_panic() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PIXLET);
    for len in 0..PKT.len() {
        let mut dec = PixletDecoder::new();
        dec.open(&par).unwrap();
        let r = dec.send_packet(Some(&AVPacket::new(&PKT[..len])));
        assert!(r.is_err(), "truncation to {len} bytes must be rejected");
        let _ = dec.receive_frame();
    }
}

#[test]
fn corrupt_payloads_never_panic() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PIXLET);
    let mut state = 0x1234_5678u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };

    // Flip one byte in the payload (offsets >= 44) or in non-dimension
    // header fields; any outcome (frame or error) is fine, a panic is not.
    for _ in 0..256 {
        let mut pkt = PKT.to_vec();
        let mut off = (next() as usize) % pkt.len();
        if (20..28).contains(&off) {
            off = 44 + off % (pkt.len() - 44);
        }
        pkt[off] ^= 1 << (next() % 8);

        let mut dec = PixletDecoder::new();
        dec.open(&par).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }

    // Trailing garbage after the declared packet size is harmless.
    let mut pkt = PKT.to_vec();
    pkt.extend_from_slice(&[0xFF; 37]);
    let mut dec = PixletDecoder::new();
    dec.open(&par).unwrap();
    let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
    let _ = dec.receive_frame();
}
