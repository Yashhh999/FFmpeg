//! VP8 oracle tests: raw VP8 packets decoded by this crate vs. FFmpeg 9.1
//! native reference decode (`-f rawvideo -pix_fmt yuv420p`), compared
//! pixel-exact (maxdiff == 0) on every YUV420 plane of every frame.
//!
//! The fixtures are embedded hex (`include_str!`), so the tests are
//! standalone: no ffmpeg binary is needed at test time.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::vp8::Vp8Decoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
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

/// Decode every packet of a fixture and return the maxdiff against the
/// concatenated visible planes of the reference.
fn decode_fixture(pkts_hex: &str, ref_hex: &str) -> usize {
    let packets: Vec<Vec<u8>> = pkts_hex
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(hex_bytes)
        .collect();
    let reference = hex_bytes(ref_hex.trim());

    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8);
    let mut d = Vp8Decoder::new();
    d.open(&par).expect("open");

    let mut out: Vec<u8> = Vec::new();
    for p in &packets {
        d.send_packet(Some(&AVPacket::new(p))).expect("send_packet");
        while let Ok(f) = d.receive_frame() {
            let w = f.width as usize;
            let h = f.height as usize;
            assert_eq!(f.format, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P);
            for (plane, (pw, ph)) in [
                (w, h),
                ((w + 1) / 2, (h + 1) / 2),
                ((w + 1) / 2, (h + 1) / 2),
            ]
            .iter()
            .enumerate()
            {
                let ls = f.linesize[plane] as usize;
                assert!(ls >= *pw, "linesize {ls} < {pw}");
                let data = f.plane(plane);
                for y in 0..*ph {
                    out.extend_from_slice(&data[y * ls..y * ls + *pw]);
                }
            }
        }
    }

    assert_eq!(
        out.len(),
        reference.len(),
        "decoded {} bytes, reference {} bytes",
        out.len(),
        reference.len()
    );
    let mut maxdiff = 0usize;
    for (a, b) in out.iter().zip(reference.iter()) {
        maxdiff = maxdiff.max((i32::from(*a) - i32::from(*b)).unsigned_abs() as usize);
    }
    eprintln!("maxdiff {maxdiff}");
    maxdiff
}

#[test]
fn vp8_basic() {
    assert_eq!(
        decode_fixture(
            include_str!("vp8_basic_pkts.hex"),
            include_str!("vp8_basic_ref.hex")
        ),
        0
    );
}

/// The alpha fixture is a plain VP8 stream: no alpha side data is present on
/// the raw packet path (WebM alpha would be `AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL`,
/// which a raw packet does not carry, and this decoder outputs YUV420P only).
/// All frames decode pixel-exact against the FFmpeg 9.1 reference.
#[test]
fn vp8_alpha() {
    assert_eq!(
        decode_fixture(
            include_str!("vp8_alpha_pkts.hex"),
            include_str!("vp8_alpha_ref.hex")
        ),
        0
    );
}

#[test]
fn vp8_lossless() {
    assert_eq!(
        decode_fixture(
            include_str!("vp8_lossless_pkts.hex"),
            include_str!("vp8_lossless_ref.hex")
        ),
        0
    );
}

#[test]
fn vp8_odd() {
    assert_eq!(
        decode_fixture(
            include_str!("vp8_odd_pkts.hex"),
            include_str!("vp8_odd_ref.hex")
        ),
        0
    );
}

#[test]
fn vp8_p1() {
    assert_eq!(
        decode_fixture(
            include_str!("vp8_p1_pkts.hex"),
            include_str!("vp8_p1_ref.hex")
        ),
        0
    );
}

#[test]
fn vp8_p3() {
    assert_eq!(
        decode_fixture(
            include_str!("vp8_p3_pkts.hex"),
            include_str!("vp8_p3_ref.hex")
        ),
        0
    );
}

#[test]
fn vp8_seg_lf() {
    assert_eq!(
        decode_fixture(
            include_str!("vp8_seg_lf_pkts.hex"),
            include_str!("vp8_seg_lf_ref.hex")
        ),
        0
    );
}

/// Inter frames without a prior key frame are rejected (vp8.c discards
/// them), and truncated/garbage packets never panic.
#[test]
fn vp8_errors_and_garbage() {
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8);
    let mut d = Vp8Decoder::new();
    d.open(&par).unwrap();

    // first packet is an inter frame: no reference frames yet
    let packets: Vec<Vec<u8>> = include_str!("vp8_basic_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| hex_bytes(l.trim()))
        .collect();
    assert!(d.send_packet(Some(&AVPacket::new(&packets[1]))).is_err());

    // garbage / truncations of a valid keyframe must not panic
    let key = &packets[0];
    for cut in [0usize, 1, 2, 3, 5, 10, 11, 12, 20, 100, key.len() / 2, key.len() - 1] {
        let mut d = Vp8Decoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&key[..cut])));
        let _ = d.receive_frame();
    }
    let mut seed = 0x1234_5678u32;
    for _ in 0..64 {
        let mut data = vec![0u8; 64];
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        let mut d = Vp8Decoder::new();
        d.open(&par).unwrap();
        let _ = d.send_packet(Some(&AVPacket::new(&data)));
        let _ = d.receive_frame();
    }
}

/// After `send_packet(None)` the decoder drains and reports EOF; `flush`
/// resets it.
#[test]
fn vp8_flush_semantics() {
    use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
    use rustmpeg_util::AVERROR_EOF;

    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8);
    let mut d = Vp8Decoder::new();
    d.open(&par).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    d.send_packet(None).unwrap();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
    d.flush();
    assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
}
