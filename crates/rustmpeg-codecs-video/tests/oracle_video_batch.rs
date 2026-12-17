//! Oracle batch: MVC1/MVC2, SMC, QPEG and Westwood VQA decoders against
//! system ffmpeg 9.1 output on FATE samples.
//!
//! Assets live under `tests/<codec>/`:
//! - `<name>_packets.bin`: `u32 count`, `count` x `u32 size`, raw packet bytes
//!   (the exact payloads the demuxer fed the decoder).
//! - `<name>_ref.bin.z`: zlib-compressed concatenation of the oracle's
//!   rawvideo frames (`ffmpeg -cpuflags 0 -i sample -map 0:v:0 -f rawvideo`).
//!   PAL8 frames are `width*height` index bytes followed by the 1024-byte
//!   palette plane.
//! - `<name>_extradata.bin`: the stream extradata ffprobe reports.
//!
//! Prefixes are limited to the first N frames of each sample to keep the
//! repository small; the prefix length is asserted against the asset:
//!
//! | test          | FATE sample                 | size / format        | frames |
//! |---------------|-----------------------------|----------------------|--------|
//! | MVC1 posture  | `mv/posture.mv`             | 384x288 rgb555le     | 3      |
//! | MVC2 12345    | `mv/12345.mv`               | 168x188 bgra `BottomUp` | 5    |
//! | SMC cass      | `smc/cass_schi.qt`          | 320x240 pal8         | 8      |
//! | QPEG clock    | `qpeg/Clock.avi`            | 320x240 pal8         | 6      |
//! | VQA2 cc       | `vqa/cc-demo1-partial.vqa`  | 320x200 pal8         | 10     |
//! | VQA3 small    | `vqa/small-cut-v3.vqa`      | 140x110 rgb555le     | 11     |
//!
//! The SMC sample carries its (constant) palette as `AV_PKT_DATA_PALETTE`
//! packet side data; since `-f data` strips side data, the test re-attaches
//! the palette the oracle frame reports.  The two VQA samples are partial
//! files: their final packet is truncated and errors after the last full
//! frame, so it is not embedded.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MVC1, AV_CODEC_ID_MVC2, AV_CODEC_ID_QPEG, AV_CODEC_ID_SMC, AV_CODEC_ID_WS_VQA,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::mvcdec::MvcDecoder;
use rustmpeg_codecs_video::qpeg::QpegDecoder;
use rustmpeg_codecs_video::smc::SmcDecoder;
use rustmpeg_codecs_video::vqavideo::VqaDecoder;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGRA, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555};
use rustmpeg_util::AVPacket;

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Split the embedded packet blob into packet payloads.
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4);
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::with_capacity(count);
    for s in sizes {
        out.push(blob[off..off + s].to_vec());
        off += s;
    }
    assert_eq!(off, blob.len(), "trailing packet bytes");
    out
}

fn inflate(z: &[u8]) -> Vec<u8> {
    inflate_zlib(z).expect("zlib reference data")
}

fn assert_bytes_eq(what: &str, ours: &[u8], reference: &[u8]) {
    if ours != reference {
        let mism: Vec<usize> = ours
            .iter()
            .zip(reference.iter())
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        let pos = mism.first().copied().unwrap_or(0);
        let shown: Vec<String> = mism
            .iter()
            .take(24)
            .map(|&i| format!("{i}:{}/{}", ours[i], reference[i]))
            .collect();
        panic!(
            "{what}: {} mismatches, first {shown:?} (our@pos={} ref@pos={})",
            mism.len(),
            ours.get(pos).copied().unwrap_or(0),
            reference.get(pos).copied().unwrap_or(0),
        );
    }
}

fn par(codec_id: i32, w: i32, h: i32, extradata: Vec<u8>) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(0, codec_id);
    p.width = w;
    p.height = h;
    p.extradata = extradata;
    p
}

// ------------------------------------------------------------------ MVC1/2

#[test]
fn mvc1_posture_prefix_is_pixel_exact() {
    const W: usize = 384;
    const H: usize = 288;
    const FRAME: usize = W * H * 2;
    let packets = split_packets(&asset("mvc1", "mvc1_posture_packets.bin"));
    let reference = inflate(&asset("mvc1", "mvc1_posture_ref.bin.z"));
    assert_eq!(packets.len(), 3);
    assert_eq!(reference.len(), packets.len() * FRAME);
    let extra = asset("mvc1", "mvc1_posture_extradata.bin");

    let mut dec = MvcDecoder::new(AV_CODEC_ID_MVC1);
    dec.open(&par(AV_CODEC_ID_MVC1, W as i32, H as i32, extra)).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        let p = AVPacket::new(pkt);
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_RGB555, "frame {i} format");
        assert_eq!((f.width, f.height), (W as i32, H as i32), "frame {i} dims");
        assert_eq!(f.linesize[0] as usize, W * 2, "frame {i} stride");
        assert_eq!(f.plane(0), &reference[i * FRAME..(i + 1) * FRAME], "frame {i} pixels");
    }
}

#[test]
fn mvc2_12345_prefix_is_pixel_exact_with_vflip() {
    const W: usize = 168;
    const H: usize = 188;
    const FRAME: usize = W * H * 4;
    let packets = split_packets(&asset("mvc2", "mvc2_12345_packets.bin"));
    let reference = inflate(&asset("mvc2", "mvc2_12345_ref.bin.z"));
    assert_eq!(packets.len(), 5);
    assert_eq!(reference.len(), packets.len() * FRAME);
    let extra = asset("mvc2", "mvc2_12345_extradata.bin");
    assert!(extra.ends_with(b"BottomUp\0"), "sample is BottomUp");

    let mut dec = MvcDecoder::new(AV_CODEC_ID_MVC2);
    dec.open(&par(AV_CODEC_ID_MVC2, W as i32, H as i32, extra)).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        let p = AVPacket::new(pkt);
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BGRA, "frame {i} format");
        assert_eq!(f.plane(0), &reference[i * FRAME..(i + 1) * FRAME], "frame {i} pixels");
    }
}

// --------------------------------------------------------------------- SMC

#[test]
fn smc_cass_prefix_is_pixel_exact() {
    const W: usize = 320;
    const H: usize = 240;
    const PIX: usize = W * H;
    const FRAME: usize = PIX + 1024;
    let packets = split_packets(&asset("smc", "smc_cass_packets.bin"));
    let reference = inflate(&asset("smc", "smc_cass_ref.bin.z"));
    assert_eq!(packets.len(), 8);
    assert_eq!(reference.len(), packets.len() * FRAME);
    // The FATE sample's palette is constant; the MOV demuxer delivers it as
    // AV_PKT_DATA_PALETTE side data on the packets.
    let palette = reference[PIX..FRAME].to_vec();

    let mut dec = SmcDecoder::new();
    dec.open(&par(AV_CODEC_ID_SMC, W as i32, H as i32, Vec::new())).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        let mut p = AVPacket::new(pkt);
        p.side_data.push((5, palette.clone()));
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "frame {i} format");
        assert_bytes_eq(
            &format!("frame {i} index plane"),
            f.plane(0),
            &reference[i * FRAME..i * FRAME + PIX],
        );
        assert_bytes_eq(
            &format!("frame {i} palette"),
            f.plane(1),
            &reference[i * FRAME + PIX..(i + 1) * FRAME],
        );
    }
}

// -------------------------------------------------------------------- QPEG

#[test]
fn qpeg_clock_prefix_is_pixel_exact() {
    const W: usize = 320;
    const H: usize = 240;
    const PIX: usize = W * H;
    const FRAME: usize = PIX + 1024;
    let packets = split_packets(&asset("qpeg", "qpeg_clock_packets.bin"));
    let reference = inflate(&asset("qpeg", "qpeg_clock_ref.bin.z"));
    let extra = asset("qpeg", "qpeg_clock_extradata.bin");
    assert_eq!(extra.len(), 1024);
    assert_eq!(packets.len(), 6);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = QpegDecoder::new();
    dec.open(&par(AV_CODEC_ID_QPEG, W as i32, H as i32, extra)).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        let p = AVPacket::new(pkt);
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "frame {i} format");
        assert_eq!(f.plane(0), &reference[i * FRAME..i * FRAME + PIX], "frame {i} index plane");
        assert_eq!(f.plane(1), &reference[i * FRAME + PIX..(i + 1) * FRAME], "frame {i} palette");
    }
}

// --------------------------------------------------------------- VQA (pal8)

#[test]
fn vqa_cc_prefix_is_pixel_exact() {
    const W: usize = 320;
    const H: usize = 200;
    const PIX: usize = W * H;
    const FRAME: usize = PIX + 1024;
    let packets = split_packets(&asset("vqa", "vqa_cc_packets.bin"));
    let reference = inflate(&asset("vqa", "vqa_cc_ref.bin.z"));
    let extra = asset("vqa", "vqa_cc_extradata.bin");
    assert_eq!(extra.len(), 42);
    assert_eq!(packets.len(), 10);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = VqaDecoder::new();
    dec.open(&par(AV_CODEC_ID_WS_VQA, W as i32, H as i32, extra)).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        let p = AVPacket::new(pkt);
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "frame {i} format");
        assert_eq!(f.plane(0), &reference[i * FRAME..i * FRAME + PIX], "frame {i} index plane");
        assert_eq!(f.plane(1), &reference[i * FRAME + PIX..(i + 1) * FRAME], "frame {i} palette");
    }
}

// ----------------------------------------------------------- VQA3 (hicolor)

#[test]
fn vqa3_small_cut_is_pixel_exact() {
    const W: usize = 140;
    const H: usize = 110;
    const FRAME: usize = W * H * 2;
    let packets = split_packets(&asset("vqa3", "vqa3_small_packets.bin"));
    let reference = inflate(&asset("vqa3", "vqa3_small_ref.bin.z"));
    let extra = asset("vqa3", "vqa3_small_extradata.bin");
    assert_eq!(extra.len(), 42);
    assert_eq!(packets.len(), 11);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = VqaDecoder::new();
    dec.open(&par(AV_CODEC_ID_WS_VQA, W as i32, H as i32, extra)).unwrap();
    for (i, pkt) in packets.iter().enumerate() {
        let p = AVPacket::new(pkt);
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_RGB555, "frame {i} format");
        assert_eq!(f.plane(0), &reference[i * FRAME..(i + 1) * FRAME], "frame {i} pixels");
    }
}

// -------------------------------------------------- never-panic truncation

/// Deterministic LCG for garbage input.
fn lcg(seed: &mut u32) -> u8 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 16) as u8
}

fn sweep_decoder<D: rustmpeg_codec_core::traits::Decoder>(dec: &mut D, packet: &[u8]) {
    let step = (packet.len() / 200).max(1);
    for cut in (0..packet.len()).step_by(step) {
        let p = AVPacket::new(&packet[..cut]);
        let _ = dec.send_packet(Some(&p));
        let _ = dec.receive_frame();
    }
    // random garbage of assorted sizes
    let mut seed = 0x1234_5678u32;
    for len in [0usize, 1, 3, 7, 16, 64, 256, 1024] {
        let buf: Vec<u8> = (0..len).map(|_| lcg(&mut seed)).collect();
        let p = AVPacket::new(&buf);
        let _ = dec.send_packet(Some(&p));
        let _ = dec.receive_frame();
    }
}

#[test]
fn mvc1_truncation_never_panics() {
    let packets = split_packets(&asset("mvc1", "mvc1_posture_packets.bin"));
    let mut dec = MvcDecoder::new(AV_CODEC_ID_MVC1);
    dec.open(&par(AV_CODEC_ID_MVC1, 384, 288, Vec::new())).unwrap();
    sweep_decoder(&mut dec, &packets[0]);
}

#[test]
fn mvc2_truncation_never_panics() {
    let packets = split_packets(&asset("mvc2", "mvc2_12345_packets.bin"));
    let mut dec = MvcDecoder::new(AV_CODEC_ID_MVC2);
    dec.open(&par(AV_CODEC_ID_MVC2, 168, 188, b"BottomUp\0".to_vec())).unwrap();
    sweep_decoder(&mut dec, &packets[0]);
}

#[test]
fn smc_truncation_never_panics() {
    let packets = split_packets(&asset("smc", "smc_cass_packets.bin"));
    let mut dec = SmcDecoder::new();
    dec.open(&par(AV_CODEC_ID_SMC, 320, 240, Vec::new())).unwrap();
    sweep_decoder(&mut dec, &packets[0]);
}

#[test]
fn qpeg_truncation_never_panics() {
    let packets = split_packets(&asset("qpeg", "qpeg_clock_packets.bin"));
    let extra = asset("qpeg", "qpeg_clock_extradata.bin");
    let mut dec = QpegDecoder::new();
    dec.open(&par(AV_CODEC_ID_QPEG, 320, 240, extra)).unwrap();
    sweep_decoder(&mut dec, &packets[0]);
}

#[test]
fn vqa_truncation_never_panics() {
    let packets = split_packets(&asset("vqa", "vqa_cc_packets.bin"));
    let extra = asset("vqa", "vqa_cc_extradata.bin");
    let mut dec = VqaDecoder::new();
    dec.open(&par(AV_CODEC_ID_WS_VQA, 320, 200, extra)).unwrap();
    sweep_decoder(&mut dec, &packets[0]);
}

#[test]
fn vqa3_truncation_never_panics() {
    let packets = split_packets(&asset("vqa3", "vqa3_small_packets.bin"));
    let extra = asset("vqa3", "vqa3_small_extradata.bin");
    let mut dec = VqaDecoder::new();
    dec.open(&par(AV_CODEC_ID_WS_VQA, 140, 110, extra)).unwrap();
    sweep_decoder(&mut dec, &packets[0]);
}
