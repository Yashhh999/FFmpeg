//! Mimic oracle: real packets from the FATE sample
//! `mimic/mimic2-womanloveffmpeg.cam` (MSN TCP webcam stream, 320x240,
//! Mimic 2), compared against system ffmpeg 9.1 output.
//!
//! The reference matches the FATE command shape
//! (`ffmpeg -idct simple -i sample.cam -f framecrc -`): every per-frame
//! CRC equals `tests/ref/fate/mimic` from the FFmpeg release/9.1 tree.
//!
//! Fixtures under `tests/mimic/` (regenerated from the FATE sample):
//! - `mimic2_packets.bin`: `u32 count`, `count` x `u32 size`, then the raw
//!   Mimic packet payloads (sizes from `ffprobe -show_packets`; payloads
//!   from `ffmpeg -map 0:v -c copy -f data`).
//! - `mimic2_ref_prefix.bin`: the first 20 frames of the rawvideo output
//!   (320*240*3/2 bytes each, Y then U then V in display order). This
//!   ffmpeg build's multi-frame rawvideo *file* output repeats frame 0, so
//!   the frames were extracted one at a time with
//!   `-vf select=eq(n\,i) -frames:v 1` and each one verified against the
//!   `-f framemd5` digest.
//! - `mimic2_frame_md5.bin`: `-f framemd5` digest of every one of the 76
//!   frames (the same rawvideo payload the FATE CRC covers).
//!
//! The 20-frame prefix covers the first full rotation of the 16-slot
//! delayed-reference ring (frame 16 reuses frame 0's slot); MD5s cover the
//! remaining frames.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MIMIC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::MimicDecoder;
use rustmpeg_util::hashes::av_md5_digest;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVFrame, AVPacket};

const WIDTH: usize = 320;
const HEIGHT: usize = 240;
const FRAME_SIZE: usize = WIDTH * HEIGHT * 3 / 2;
/// Frames compared byte-for-byte (the rest are covered by MD5).
const EXACT_PREFIX: usize = 20;

fn asset(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/mimic")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn packets() -> Vec<Vec<u8>> {
    let data = asset("mimic2_packets.bin");
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::with_capacity(count);
    for size in sizes {
        out.push(data[off..off + size].to_vec());
        off += size;
    }
    assert_eq!(off, data.len(), "all packet bytes consumed");
    out
}

/// Pack a decoded frame into rawvideo layout (Y, U, V in display order),
/// honouring the negative linesizes of `flip_swap_frame`.
fn packed_frame(f: &AVFrame) -> Vec<u8> {
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    assert_eq!((f.width as usize, f.height as usize), (WIDTH, HEIGHT));
    let mut out = Vec::with_capacity(FRAME_SIZE);
    for p in 0..3 {
        let (w, h) = if p == 0 {
            (WIDTH, HEIGHT)
        } else {
            (WIDTH / 2, HEIGHT / 2)
        };
        let ls = i64::from(f.linesize[p]);
        let base = f.data_offset[p] as i64;
        let data = f.buf[p].as_ref().expect("plane present").as_slice();
        for y in 0..h {
            for x in 0..w {
                out.push(data[(base + y as i64 * ls + x as i64) as usize]);
            }
        }
    }
    out
}

#[test]
fn fate_sample_is_pixel_exact() {
    let packets = packets();
    let prefix = asset("mimic2_ref_prefix.bin");
    let digests = asset("mimic2_frame_md5.bin");
    assert_eq!(packets.len(), 76);
    assert_eq!(prefix.len(), EXACT_PREFIX * FRAME_SIZE);
    assert_eq!(digests.len(), packets.len() * 16);

    let mut dec = MimicDecoder::new();
    dec.open(&AVCodecParameters::new(0, AV_CODEC_ID_MIMIC))
        .unwrap();

    for (fi, pkt) in packets.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        // flip_swap_frame output geometry.
        assert!(f.linesize[0] < 0, "frame {fi} luma stride must be negative");
        assert!(f.linesize[1] < 0, "frame {fi} chroma stride must be negative");
        assert_eq!(
            f.data_offset[0] as i64,
            (HEIGHT as i64 - 1) * -i64::from(f.linesize[0]),
            "frame {fi} luma offset points at the last row"
        );
        assert_eq!(
            f.data_offset[1] as i64,
            (HEIGHT as i64 / 2 - 1) * -i64::from(f.linesize[1]),
            "frame {fi} chroma offset points at the last row"
        );

        let packed = packed_frame(&f);
        assert_eq!(packed.len(), FRAME_SIZE);
        if fi < EXACT_PREFIX {
            let r = &prefix[fi * FRAME_SIZE..(fi + 1) * FRAME_SIZE];
            if packed != r {
                let pos = packed.iter().zip(r).position(|(a, b)| a != b).unwrap();
                let plane = if pos < WIDTH * HEIGHT {
                    "Y"
                } else if pos < WIDTH * HEIGHT + WIDTH * HEIGHT / 4 {
                    "U"
                } else {
                    "V"
                };
                panic!(
                    "frame {fi} mismatch in {plane} at byte {pos}: ours={} ref={}",
                    packed[pos], r[pos]
                );
            }
        }
        let md5 = av_md5_digest(&packed);
        assert_eq!(
            md5.as_slice(),
            &digests[fi * 16..(fi + 1) * 16],
            "frame {fi} MD5"
        );
    }

    dec.send_packet(None).unwrap();
    assert_eq!(
        dec.receive_frame().unwrap_err(),
        rustmpeg_util::AVERROR_EOF
    );
}

#[test]
fn truncated_real_packets_never_panic() {
    let packets = packets();
    let mut dec = MimicDecoder::new();
    dec.open(&AVCodecParameters::new(0, AV_CODEC_ID_MIMIC))
        .unwrap();
    // Strided truncation sweep over real packets: every cut must decode or
    // error, never panic.
    let first = &packets[0];
    let step = (first.len() / 300).max(1);
    for cut in (0..first.len()).step_by(step) {
        let _ = dec.decode_for_test(&first[..cut]);
    }
    for pkt in packets.iter().take(12) {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let _ = dec.receive_frame().unwrap();
        let step = (pkt.len() / 40).max(1);
        for cut in (0..pkt.len()).step_by(step) {
            let _ = dec.decode_for_test(&pkt[..cut]);
        }
    }
}

/// Small extension trait so the truncation test can call the send/receive
/// path without duplicating bookkeeping.
trait DecodeForTest {
    fn decode_for_test(&mut self, data: &[u8]) -> Option<i32>;
}

impl DecodeForTest for MimicDecoder {
    fn decode_for_test(&mut self, data: &[u8]) -> Option<i32> {
        match self.send_packet(Some(&AVPacket::new(data))) {
            Ok(()) => match self.receive_frame() {
                Ok(_) => None,
                Err(e) => Some(e),
            },
            Err(e) => Some(e),
        }
    }
}
