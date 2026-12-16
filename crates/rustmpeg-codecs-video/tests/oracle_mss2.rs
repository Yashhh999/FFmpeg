//! Oracle tests for the MSS2 decoder: real FATE samples decoded by system
//! ffmpeg 9.1, embedded under `tests/mss2/` (extradata + packets + refs).
//!
//! - `rlepal`, `rlepals`, `rle555`, `rle555s`: every frame compared
//!   byte-for-byte with the oracle's raw output.
//! - `msscreencodec`: documented prefix of the first 21 packets (all
//!   arithmetic-coded; the first WMV9-coded frame follows), compared via
//!   per-frame SHA-256 of the raw output.
//! - `mss2_2`: WMV9-coded from the first frame; asserts the documented
//!   `AVERROR_PATCHWELCOME` limit.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSS2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::Mss2Decoder;
use rustmpeg_util::hashes::AvSha;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_PATCHWELCOME};

fn data_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mss2")
}

fn load_hex(name: &str) -> Vec<u8> {
    let s = std::fs::read_to_string(data_dir().join(name)).unwrap();
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn packets(name: &str) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for i in 0.. {
        let p = data_dir().join(format!("{name}/pkt{i:04}.hex"));
        if !p.exists() {
            break;
        }
        out.push(load_hex(&format!("{name}/pkt{i:04}.hex")));
    }
    out
}

fn params(name: &str, width: i32, height: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_MSS2,
    );
    par.width = width;
    par.height = height;
    par.extradata = load_hex(&format!("{name}/extradata.hex"));
    par
}

fn decode(name: &str, width: i32, height: i32) -> Result<Vec<AVFrame>, i32> {
    let mut dec = Mss2Decoder::new();
    dec.open(&params(name, width, height)).unwrap();
    let mut frames = Vec::new();
    for pkt in packets(name) {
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

fn check_raw(name: &str, width: i32, height: i32, bpp: i32, format: i32) {
    let frames = decode(name, width, height).unwrap_or_else(|e| panic!("{name}: decode error {e}"));
    let raw = std::fs::read(data_dir().join(format!("{name}/ref.bin"))).unwrap();
    let fsz = (width * height * bpp) as usize;
    assert_eq!(raw.len() % fsz, 0, "{name}: ref size");
    let n = raw.len() / fsz;
    assert_eq!(frames.len(), n, "{name}: frame count");
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.width, width, "{name} frame {i}: width");
        assert_eq!(f.height, height, "{name} frame {i}: height");
        assert_eq!(f.format, format, "{name} frame {i}: format");
        assert_eq!(f.linesize[0], width * bpp, "{name} frame {i}: linesize");
        let plane = f.plane(0);
        let expect = &raw[i * fsz..(i + 1) * fsz];
        assert_eq!(plane.len(), fsz, "{name} frame {i}: plane size");
        if plane != expect {
            let fd = plane.iter().zip(expect).position(|(a, b)| a != b).unwrap();
            panic!(
                "{name} frame {i}: first mismatch at {fd}: got {:02x?} want {:02x?}",
                &plane[fd.saturating_sub(4)..(fd + 8).min(fsz)],
                &expect[fd.saturating_sub(4)..(fd + 8).min(fsz)]
            );
        }
    }
}

fn sha256(data: &[u8]) -> String {
    let mut ctx = AvSha::new(256).unwrap();
    ctx.update(data);
    let mut digest = [0u8; 32];
    ctx.finalize(&mut digest);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn rlepal_all_frames_pixel_exact() {
    check_raw("rlepal", 64, 48, 3, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24);
}

#[test]
fn rlepals_all_frames_pixel_exact() {
    // slice_split = -1: the split position comes from the packet header.
    check_raw("rlepals", 64, 48, 3, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24);
}

#[test]
fn rle555_all_frames_pixel_exact() {
    check_raw("rle555", 64, 48, 2, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555LE);
}

#[test]
fn rle555s_all_frames_pixel_exact() {
    check_raw("rle555s", 64, 48, 2, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555LE);
}

#[test]
fn msscreencodec_arith_prefix_pixel_exact() {
    // Documented prefix: packets 0..20 are MSS12 arithmetic-coded; packet
    // 21 is the first WMV9-coded frame (rejected, see module docs).
    let frames = decode("msscreencodec", 320, 240).unwrap_or_else(|e| panic!("decode error {e}"));
    let digs: Vec<String> = std::fs::read_to_string(data_dir().join("msscreencodec/ref_sha256.txt"))
        .unwrap()
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(frames.len(), digs.len(), "frame count");
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.format, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24);
        assert_eq!(f.linesize[0], 320 * 3);
        let got = sha256(f.plane(0));
        assert_eq!(got, digs[i], "frame {i} sha256");
    }
}

#[test]
fn mss2_2_wmv9_documented_unsupported() {
    // WMV9-coded rectangles need the VC-1 core, which is not reachable
    // through the registered vc1 module's public API (see mss2.rs docs).
    assert_eq!(decode("mss2_2", 160, 120).err(), Some(AVERROR_PATCHWELCOME));
}

#[test]
fn truncated_packets_never_panic() {
    for name in ["rlepal", "rlepals", "rle555", "rle555s", "msscreencodec"] {
        let (w, h) = match name {
            "msscreencodec" => (320, 240),
            _ => (64, 48),
        };
        for pkt in packets(name).iter().take(2) {
            for cut in [0usize, 1, 2, 3, 5, 9, pkt.len() / 2, pkt.len().saturating_sub(1)] {
                let cut = cut.min(pkt.len());
                let mut dec = Mss2Decoder::new();
                dec.open(&params(name, w, h)).unwrap();
                // Errors are fine, panics are not.
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
}

