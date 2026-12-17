//! Oracle test for the MobiClip decoder.
//!
//! Sample: FATE `mobiclip-reference-rect-partitions.moflex`
//! (https://fate-suite.ffmpeg.org/mobiclip/), a MOFLEX container with a
//! 320x240 yuv420p MobiClip video stream (2 packets: one I frame, one P
//! frame exercising rectangular motion partitions).
//!
//! Demuxed with system ffmpeg 9.1 (`ffprobe -show_packets -show_data`);
//! reference frames are the oracle's raw yuv420p output
//! (`ffmpeg -i sample -map 0:v -f rawvideo -pix_fmt yuv420p`). The packet
//! hex dumps and `ref.bin` are embedded under `tests/mobiclip/`.
//!
//! `mobiclip.c` (release/9.1) reads no extradata and has no version field,
//! so none is supplied here - matching upstream.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MOBICLIP};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::MobiclipDecoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

const WIDTH: i32 = 320;
const HEIGHT: i32 = 240;

fn data_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mobiclip")
}

fn load_hex(name: &str) -> Vec<u8> {
    let s = std::fs::read_to_string(data_dir().join(name)).unwrap();
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn packets() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for i in 0.. {
        let p = data_dir().join(format!("pkt{i:04}.hex"));
        if !p.exists() {
            break;
        }
        out.push(load_hex(&format!("pkt{i:04}.hex")));
    }
    out
}

fn params() -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MOBICLIP);
    par.width = WIDTH;
    par.height = HEIGHT;
    par
}

fn decode() -> Result<Vec<AVFrame>, i32> {
    let mut dec = MobiclipDecoder::new();
    dec.open(&params())?;
    let mut frames = Vec::new();
    for pkt in packets() {
        dec.send_packet(Some(&AVPacket::new(&pkt)))?;
        loop {
            match dec.receive_frame() {
                Ok(f) => frames.push(f),
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => return Err(e),
            }
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    Ok(frames)
}

#[test]
fn reference_rect_partitions_pixel_exact() {
    let frames = decode().unwrap_or_else(|e| panic!("decode error {e}"));
    let raw = std::fs::read(data_dir().join("ref.bin")).unwrap();
    let fsz = (WIDTH * HEIGHT * 3 / 2) as usize;
    assert_eq!(raw.len() % fsz, 0, "ref size");
    let n = raw.len() / fsz;
    assert_eq!(frames.len(), n, "frame count");
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.width, WIDTH, "frame {i}: width");
        assert_eq!(f.height, HEIGHT, "frame {i}: height");
        assert_eq!(f.format, AV_PIX_FMT_YUV420P, "frame {i}: format");
        let expect = &raw[i * fsz..(i + 1) * fsz];
        let planes: [(&str, &[u8], std::ops::Range<usize>); 3] = [
            ("Y", f.plane(0), 0..w * h),
            ("U", f.plane(1), w * h..w * h + w * h / 4),
            ("V", f.plane(2), w * h + w * h / 4..fsz),
        ];
        for (name, got, range) in planes {
            let want = &expect[range];
            assert_eq!(got.len(), want.len(), "frame {i} {name}: plane size");
            if got != want {
                let fd = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
                panic!(
                    "frame {i} {name}: first mismatch at {fd}: got {:02x?} want {:02x?}",
                    &got[fd.saturating_sub(4)..(fd + 8).min(got.len())],
                    &want[fd.saturating_sub(4)..(fd + 8).min(want.len())],
                );
            }
        }
    }
}

#[test]
fn short_packet_rejected() {
    let mut dec = MobiclipDecoder::new();
    dec.open(&params()).unwrap();
    // 10 bytes < the minimum packed size for 320x240 (600 macroblock units
    // need 8 * FFALIGN(size, 2) >= 600 bits' worth of bytes).
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&[0u8; 10]))),
        Err(AVERROR_INVALIDDATA)
    );
}
