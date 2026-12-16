//! KMVC oracle: real-world packets from the FATE sample `KMVC/LOGO1.AVI`
//! (320x160 pal8, 25 fps), compared against system ffmpeg 9.1 output.
//!
//! `tests/kmvc/logo1_packets.bin` holds `u32 count`, `count` x `u32 size`,
//! then the raw AVI video packet payloads (`00db` chunks).
//! `tests/kmvc/logo1_ref.bin` holds the per-frame rawvideo output
//! (`ffmpeg -i LOGO1.AVI -map 0:v -f rawvideo -pix_fmt pal8 ref.yuv`):
//! 320*160 index bytes followed by the 1024-byte palette plane.
//!
//! The sample's only intra frame is frame 0; every later frame is inter.
//! Intra sub-blocks, palette-change events and method 0/1 never occur in
//! it and are covered by the unit tests in `src/kmvc.rs`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_KMVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::KmvcDecoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::AVPacket;

const WIDTH: i32 = 320;
const HEIGHT: i32 = 160;
/// AVI `strf` extradata: 12-byte KMV header, palette size (LE u16) at +10.
const EXTRADATA: [u8; 12] = [0x08, 0, 0, 0, 0, 0x01, 0x0E, 0, 0, 0, 0xFF, 0x00];
const FRAME_SIZE: usize = WIDTH as usize * HEIGHT as usize + 1024;

fn asset(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/kmvc")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn params() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_KMVC);
    par.width = WIDTH;
    par.height = HEIGHT;
    par.extradata = EXTRADATA.to_vec();
    par
}

#[test]
fn logo1_prefix_is_pixel_exact() {
    let packets = asset("logo1_packets.bin");
    let reference = asset("logo1_ref.bin");
    assert!(packets.len() >= 4);
    let count = u32::from_le_bytes(packets[0..4].try_into().unwrap()) as usize;
    assert!(count > 0);
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(packets[o..o + 4].try_into().unwrap()) as usize);
    }
    assert_eq!(reference.len(), count * FRAME_SIZE, "reference size");

    let mut dec = KmvcDecoder::new();
    dec.open(&params()).unwrap();

    let mut off = 4 + 4 * count;
    for (fi, size) in sizes.iter().enumerate() {
        let pkt = &packets[off..off + size];
        off += size;
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "frame {fi} format");
        assert_eq!((f.width, f.height), (WIDTH, HEIGHT), "frame {fi} dims");
        assert_eq!(f.plane(0).len(), WIDTH as usize * HEIGHT as usize);
        assert_eq!(f.plane(1).len(), 1024);
        // Frame 0 is the only intra (key) frame in this sample.
        assert_eq!(f.flags & 1 != 0, fi == 0, "frame {fi} key flag");

        let mut ours = Vec::with_capacity(FRAME_SIZE);
        ours.extend_from_slice(f.plane(0));
        ours.extend_from_slice(f.plane(1));
        let r = &reference[fi * FRAME_SIZE..(fi + 1) * FRAME_SIZE];
        if ours != r {
            let pos = ours.iter().zip(r.iter()).position(|(a, b)| a != b).unwrap();
            panic!(
                "frame {fi} mismatch at byte {pos} ({}): ours={} ref={}",
                if pos < WIDTH as usize * HEIGHT as usize {
                    "index"
                } else {
                    "palette"
                },
                ours[pos],
                r[pos]
            );
        }
    }
    assert_eq!(off, packets.len(), "all packet bytes consumed");
}

#[test]
fn truncated_real_packet_never_panics() {
    let packets = asset("logo1_packets.bin");
    let count = u32::from_le_bytes(packets[0..4].try_into().unwrap()) as usize;
    let first = &packets[4 + 4 * count..];
    let mut dec = KmvcDecoder::new();
    dec.open(&params()).unwrap();
    let step = (first.len() / 300).max(1);
    for cut in (0..first.len()).step_by(step) {
        // Every truncation of a real packet must decode or error, never panic.
        let _ = dec.decode_packet_for_test(&first[..cut]);
    }
}

/// Small extension trait so the truncation test can call the frame path
/// without duplicating send/receive bookkeeping.
trait DecodeForTest {
    fn decode_packet_for_test(&mut self, data: &[u8]) -> Option<i32>;
}

impl DecodeForTest for KmvcDecoder {
    fn decode_packet_for_test(&mut self, data: &[u8]) -> Option<i32> {
        match self.send_packet(Some(&AVPacket::new(data))) {
            Ok(()) => match self.receive_frame() {
                Ok(_) => None,
                Err(e) => Some(e),
            },
            Err(e) => Some(e),
        }
    }
}
