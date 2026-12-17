//! Oracle differential for the VB decoder against system ffmpeg 9.1.
//!
//! Source: FATE sample `SIFF/INTRO_B.VB`
//! (<https://fate-suite.ffmpeg.org/SIFF/INTRO_B.VB>, md5
//! `e992c259a0741126cdbdd10f2a81f96b`): SIFF container, VB video 320x240
//! pal8, 100 frames at 12 fps, plus PCM audio.
//!
//! * `tests/vb/intro_b_packets.bin`: `u32 count`, `count` x `u32 size`,
//!   then the raw VB packet payloads, extracted with
//!   `ffmpeg -i INTRO_B.VB -map 0:v -c copy -f data vb.bin`
//!   (packet sizes from `ffprobe -show_packets`).
//! * `tests/vb/intro_b_ref.bin`: ffmpeg 9.1 decode of the video stream,
//!   `ffmpeg -i INTRO_B.VB -map 0:v -f rawvideo -pix_fmt pal8 ref.raw`,
//!   i.e. 320*240 index bytes followed by the 1024-byte palette per frame.
//!
//! All 100 frames must match bit-exactly (index plane and palette plane).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::VbDecoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::AVPacket;

const WIDTH: i32 = 320;
const HEIGHT: i32 = 240;
const FRAME_SIZE: usize = WIDTH as usize * HEIGHT as usize + 1024;

fn asset(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vb")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn params() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VB);
    par.width = WIDTH;
    par.height = HEIGHT;
    par
}

/// Splits the embedded packet file into payloads.
fn packets() -> Vec<Vec<u8>> {
    let data = asset("intro_b_packets.bin");
    assert!(data.len() >= 4);
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    assert!(count > 0);
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut out = Vec::with_capacity(count);
    let mut off = 4 + 4 * count;
    for size in sizes {
        out.push(data[off..off + size].to_vec());
        off += size;
    }
    assert_eq!(off, data.len(), "all packet bytes consumed");
    out
}

#[test]
fn intro_b_all_frames_are_pixel_exact() {
    let packets = packets();
    let reference = asset("intro_b_ref.bin");
    assert_eq!(
        reference.len(),
        packets.len() * FRAME_SIZE,
        "reference size / frame count"
    );

    let mut dec = VbDecoder::new();
    dec.open(&params()).unwrap();

    for (fi, pkt) in packets.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "frame {fi} format");
        assert_eq!((f.width, f.height), (WIDTH, HEIGHT), "frame {fi} dims");
        let index = f.plane(0);
        let palette = f.plane(1);
        assert_eq!(index.len(), WIDTH as usize * HEIGHT as usize);
        assert_eq!(palette.len(), 1024);

        let r = &reference[fi * FRAME_SIZE..(fi + 1) * FRAME_SIZE];
        let (r_index, r_pal) = r.split_at(WIDTH as usize * HEIGHT as usize);
        if index != r_index {
            let pos = index
                .iter()
                .zip(r_index.iter())
                .position(|(a, b)| a != b)
                .unwrap();
            panic!(
                "frame {fi} index mismatch at ({}, {}): ours={} ref={}",
                pos as i32 % WIDTH,
                pos as i32 / WIDTH,
                index[pos],
                r_index[pos]
            );
        }
        if palette != r_pal {
            let pos = palette
                .iter()
                .zip(r_pal.iter())
                .position(|(a, b)| a != b)
                .unwrap();
            panic!(
                "frame {fi} palette mismatch at entry {} channel {}: ours={} ref={}",
                pos / 4,
                pos % 4,
                palette[pos],
                r_pal[pos]
            );
        }
    }
}

#[test]
fn truncated_real_packet_never_panics() {
    let packets = packets();
    let first = &packets[0];
    let mut dec = VbDecoder::new();
    dec.open(&params()).unwrap();
    let step = (first.len() / 300).max(1);
    for cut in (0..first.len()).step_by(step) {
        // Every truncation must decode or error, never panic.
        let _ = dec.send_packet(Some(&AVPacket::new(&first[..cut])));
        let _ = dec.receive_frame();
    }
    // Arbitrary byte soup against a fresh decoder.
    let mut dec = VbDecoder::new();
    dec.open(&params()).unwrap();
    for seed in 0..200u32 {
        let data: Vec<u8> = (0..256u32)
            .map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8)
            .collect();
        let _ = dec.send_packet(Some(&AVPacket::new(&data)));
        let _ = dec.receive_frame();
    }
}
