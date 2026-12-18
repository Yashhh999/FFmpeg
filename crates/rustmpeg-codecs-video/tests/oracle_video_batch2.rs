//! Oracle batch 2: CYUV, FRWU, VCR1 and Tiertex SEQ video decoders against
//! system FFmpeg 9.1 (the oracle, `-cpuflags 0`).
//!
//! Assets live under `tests/<codec>/`:
//! - `<name>_packets.bin`: `u32 count`, `count` x `u32 size`, raw packet bytes
//!   (the exact payloads the demuxer fed the decoder).
//! - `<name>_ref.bin.z`: zlib-compressed concatenation of the oracle's
//!   rawvideo frames (`ffmpeg -cpuflags 0 -i sample -map 0:v:0
//!   -fps_mode passthrough -f rawvideo`). PAL8 frames are `width*height`
//!   index bytes followed by the 1024-byte palette plane.
//! - `meta.txt`: sample name, dimensions, format and the embedded prefix.
//!
//! Prefixes are limited to the first N frames of each FATE sample to keep the
//! repository small; the prefix length is asserted against the assets:
//!
//! | test   | FATE sample            | size / format              | frames |
//! |--------|------------------------|----------------------------|--------|
//! | CYUV   | `cyuv/cyuv.avi`        | 176x144 yuv411p            | 10     |
//! | AURA   | `cyuv/cyuv.avi` as aura | 176x144 yuv411p           | 4      |
//! | FRWU   | `frwu/frwu.avi`        | 320x240 uyvy422            | 4      |
//! | VCR1   | `vcr1/VCR1test.avi`    | 176x144 yuv410p            | 10     |
//! | Tiertex| `tiertex-seq/Gameover.seq` | 256x128 pal8          | 8      |
//!
//! The CYUV raw UYVY422 packet branch has no FATE sample; it is covered by a
//! raw frame fed directly to the oracle's cyuv decoder.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AURA, AV_CODEC_ID_CYUV, AV_CODEC_ID_FRWU, AV_CODEC_ID_TIERTEXSEQVIDEO,
    AV_CODEC_ID_VCR1,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::{CyuvDecoder, FrwuDecoder, TiertexSeqVideoDecoder, Vcr1Decoder};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_PAL8, AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUV410P, AV_PIX_FMT_YUV411P,
};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};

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

fn par(codec_id: i32, w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(0, codec_id);
    p.width = w;
    p.height = h;
    p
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

/// Concatenate the planes the way `rawvideo` writes them (plane 0..n, rows
/// respecting `linesize`).
fn frame_bytes(f: &AVFrame, planes: usize, heights: &[usize], widths: &[usize]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in 0..planes {
        let stride = f.linesize[p] as usize;
        let w = widths[p];
        let h = heights[p];
        let plane = f.plane(p);
        for row in 0..h {
            out.extend_from_slice(&plane[row * stride..row * stride + w]);
        }
    }
    out
}

// -------------------------------------------------------------------- CYUV

#[test]
fn cyuv_fate_prefix_is_pixel_exact() {
    const W: usize = 176;
    const H: usize = 144;
    const FRAME: usize = W * H + 2 * (W / 4) * H;
    let packets = split_packets(&asset("cyuv", "cyuv_packets.bin"));
    let reference = inflate(&asset("cyuv", "cyuv_ref.bin.z"));
    assert_eq!(packets.len(), 10);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = CyuvDecoder::new();
    dec.open(&par(AV_CODEC_ID_CYUV, W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV411P);
        assert_eq!((f.width, f.height), (W as i32, H as i32));
        frames.push(frame_bytes(&f, 3, &[H, H, H], &[W, W / 4, W / 4]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("cyuv frame {i}"), got, want);
    }
}

#[test]
fn cyuv_raw_uyvy_branch_is_pixel_exact() {
    // The FATE AVI only carries packed 4:1:1 packets; the raw UYVY422 branch
    // is exercised by feeding a raw frame straight to the oracle's cyuv
    // decoder (`ffmpeg -c:v cyuv -f rawvideo -pix_fmt uyvy422 ...`).
    const W: usize = 64;
    const H: usize = 48;
    const FRAME: usize = W * 2 * H;
    let pkt = asset("cyuv", "cyuv_raw_pkt.bin");
    let reference = asset("cyuv", "cyuv_raw_ref.bin");
    assert_eq!(pkt.len(), FRAME);
    assert_eq!(reference.len(), FRAME);
    let mut dec = CyuvDecoder::new();
    dec.open(&par(AV_CODEC_ID_CYUV, W as i32, H as i32)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, AV_PIX_FMT_UYVY422);
    assert_bytes_eq("cyuv raw frame", f.plane(0), &reference);
}

#[test]
fn cyuv_open_rejects_width_not_multiple_of_4() {
    assert_eq!(
        CyuvDecoder::new()
            .open(&par(AV_CODEC_ID_CYUV, 174, 144))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn aura_fate_prefix_is_pixel_exact() {
    // Same FATE sample decoded with the AURA decoder (shifted table
    // pointers); the demuxed packets are identical to the CYUV ones.
    const W: usize = 176;
    const H: usize = 144;
    const FRAME: usize = W * H + 2 * (W / 4) * H;
    let packets = split_packets(&asset("cyuv", "cyuv_packets.bin"));
    let reference = inflate(&asset("cyuv", "aura_ref.bin.z"));
    assert_eq!(reference.len(), 4 * FRAME);

    let mut dec = CyuvDecoder::new_aura();
    dec.open(&par(AV_CODEC_ID_AURA, W as i32, H as i32)).unwrap();
    for (i, pkt) in packets.iter().take(4).enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV411P);
        let got = frame_bytes(&f, 3, &[H, H, H], &[W, W / 4, W / 4]);
        assert_bytes_eq(&format!("aura frame {i}"), &got, &reference[i * FRAME..(i + 1) * FRAME]);
    }
}

// -------------------------------------------------------------------- FRWU

#[test]
fn frwu_fate_prefix_is_pixel_exact() {
    const W: usize = 320;
    const H: usize = 240;
    const FRAME: usize = W * 2 * H;
    let packets = split_packets(&asset("frwu", "frwu_packets.bin"));
    let reference = inflate(&asset("frwu", "frwu_ref.bin.z"));
    assert_eq!(packets.len(), 4);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = FrwuDecoder::new();
    dec.open(&par(AV_CODEC_ID_FRWU, W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_UYVY422);
        frames.push(frame_bytes(&f, 1, &[H], &[W * 2]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("frwu frame {i}"), got, want);
    }
}

#[test]
fn frwu_open_rejects_odd_width() {
    assert_eq!(
        FrwuDecoder::new()
            .open(&par(AV_CODEC_ID_FRWU, 319, 240))
            .unwrap_err(),
        -22 // AVERROR(EINVAL)
    );
}

// -------------------------------------------------------------------- VCR1

#[test]
fn vcr1_fate_prefix_is_pixel_exact() {
    const W: usize = 176;
    const H: usize = 144;
    const CW: usize = W / 4;
    const CH: usize = H / 4;
    const FRAME: usize = W * H + 2 * CW * CH;
    let packets = split_packets(&asset("vcr1", "vcr1_packets.bin"));
    let reference = inflate(&asset("vcr1", "vcr1_ref.bin.z"));
    assert_eq!(packets.len(), 10);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = Vcr1Decoder::new();
    dec.open(&par(AV_CODEC_ID_VCR1, W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV410P);
        frames.push(frame_bytes(&f, 3, &[H, CH, CH], &[W, CW, CW]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("vcr1 frame {i}"), got, want);
    }
}

#[test]
fn vcr1_open_rejects_odd_dimensions() {
    assert_eq!(
        Vcr1Decoder::new()
            .open(&par(AV_CODEC_ID_VCR1, 172, 144))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        Vcr1Decoder::new()
            .open(&par(AV_CODEC_ID_VCR1, 176, 142))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn vcr1_short_packet_is_einval() {
    let mut dec = Vcr1Decoder::new();
    dec.open(&par(AV_CODEC_ID_VCR1, 176, 144)).unwrap();
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&[0u8; 100]))).unwrap_err(),
        -22 // AVERROR(EINVAL)
    );
}

// ----------------------------------------------------------------- TIERTEX

#[test]
fn tiertex_fate_prefix_is_pixel_exact() {
    const W: usize = 256;
    const H: usize = 128;
    const FRAME: usize = W * H + 1024;
    let packets = split_packets(&asset("tiertex", "tiertex_packets.bin"));
    let reference = inflate(&asset("tiertex", "tiertex_ref.bin.z"));
    assert_eq!(packets.len(), 8);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = TiertexSeqVideoDecoder::new();
    dec.open(&par(AV_CODEC_ID_TIERTEXSEQVIDEO, 0, 0)).unwrap();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!((f.width, f.height), (W as i32, H as i32));
        frames.push(frame_bytes(&f, 2, &[H, 1], &[W, 1024]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("tiertex frame {i}"), got, want);
    }
}

#[test]
fn tiertex_empty_packet_is_invaliddata() {
    let mut dec = TiertexSeqVideoDecoder::new();
    dec.open(&par(AV_CODEC_ID_TIERTEXSEQVIDEO, 0, 0)).unwrap();
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&[]))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn tiertex_flags_only_keeps_previous_frame() {
    // flags = 0 leaves both the index plane and the palette untouched; the
    // upstream decoder still outputs the reget buffer.
    let packets = split_packets(&asset("tiertex", "tiertex_packets.bin"));
    let reference = inflate(&asset("tiertex", "tiertex_ref.bin.z"));
    let first = &reference[..256 * 128 + 1024];
    let mut dec = TiertexSeqVideoDecoder::new();
    dec.open(&par(AV_CODEC_ID_TIERTEXSEQVIDEO, 0, 0)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&packets[0]))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(frame_bytes(&f, 2, &[128, 1], &[256, 1024]), first);
    dec.send_packet(Some(&AVPacket::new(&[0u8]))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(frame_bytes(&f, 2, &[128, 1], &[256, 1024]), first);
}

// -------------------------------------------------- never-panic truncation

/// Deterministic LCG for garbage input.
fn lcg(seed: &mut u32) -> u8 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 16) as u8
}

fn sweep_packet<D: Decoder>(dec: &mut D, packet: &[u8]) {
    let step = (packet.len() / 200).max(1);
    for cut in (0..=packet.len()).step_by(step) {
        let _ = dec.send_packet(Some(&AVPacket::new(&packet[..cut])));
        let _ = dec.receive_frame();
    }
    let mut seed = 0x1234_5678u32;
    for len in [0usize, 1, 2, 3, 7, 16, 64, 256, 1024, 8192] {
        let buf: Vec<u8> = (0..len).map(|_| lcg(&mut seed)).collect();
        let _ = dec.send_packet(Some(&AVPacket::new(&buf)));
        let _ = dec.receive_frame();
    }
}

#[test]
fn cyuv_truncation_never_panics() {
    let packets = split_packets(&asset("cyuv", "cyuv_packets.bin"));
    let mut dec = CyuvDecoder::new();
    dec.open(&par(AV_CODEC_ID_CYUV, 176, 144)).unwrap();
    sweep_packet(&mut dec, &packets[0]);
    // Also the raw UYVY422 packet variant: 176x144x2 bytes.
    let raw = vec![0xA5u8; 176 * 144 * 2];
    sweep_packet(&mut dec, &raw);
    // AURA shares the same code path.
    let mut dec = CyuvDecoder::new_aura();
    dec.open(&par(AV_CODEC_ID_AURA, 176, 144)).unwrap();
    sweep_packet(&mut dec, &packets[0]);
}

#[test]
fn frwu_truncation_never_panics() {
    let packets = split_packets(&asset("frwu", "frwu_packets.bin"));
    let mut dec = FrwuDecoder::new();
    dec.open(&par(AV_CODEC_ID_FRWU, 320, 240)).unwrap();
    sweep_packet(&mut dec, &packets[0]);
    let mut dec = FrwuDecoder::new();
    dec.set_change_field_order(true);
    dec.open(&par(AV_CODEC_ID_FRWU, 320, 240)).unwrap();
    sweep_packet(&mut dec, &packets[0]);

    // Odd height + change_field_order: the C decoder writes one row past the
    // frame; the port must skip that row without panicking.
    let mut pkt = b"FRW1".to_vec();
    for field in 0..2 {
        let fh = (241 + (1 - field)) >> 1;
        let fs = 320 * 2 * fh;
        pkt.extend_from_slice(&[0u8; 4]);
        pkt.extend_from_slice(&(fs as u32).to_le_bytes());
        pkt.extend(std::iter::repeat_n(0x11u8, fs));
    }
    let mut dec = FrwuDecoder::new();
    dec.set_change_field_order(true);
    dec.open(&par(AV_CODEC_ID_FRWU, 320, 241)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.height, 241);
}

#[test]
fn vcr1_truncation_never_panics() {
    let packets = split_packets(&asset("vcr1", "vcr1_packets.bin"));
    let mut dec = Vcr1Decoder::new();
    dec.open(&par(AV_CODEC_ID_VCR1, 176, 144)).unwrap();
    sweep_packet(&mut dec, &packets[0]);
}

#[test]
fn tiertex_truncation_never_panics() {
    let packets = split_packets(&asset("tiertex", "tiertex_packets.bin"));
    let mut dec = TiertexSeqVideoDecoder::new();
    dec.open(&par(AV_CODEC_ID_TIERTEXSEQVIDEO, 0, 0)).unwrap();
    sweep_packet(&mut dec, &packets[0]);
    for p in &packets[1..4] {
        sweep_packet(&mut dec, p);
    }
}
