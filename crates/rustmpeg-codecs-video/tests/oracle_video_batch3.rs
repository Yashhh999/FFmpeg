//! Oracle batch 3: GDV, IDCIN, CamStudio and PAF video decoders against
//! system FFmpeg 9.1 (the oracle, `-cpuflags 0`).
//!
//! Assets live under `tests/<codec>/`:
//! - `<name>_packets.bin`: `u32 count`, `count` x `u32 size`, raw packet bytes
//!   (the exact payloads the demuxer fed the decoder).
//! - `<name>_palette.bin`: optional, `count` x (`u32 len` + `len` palette bytes)
//!   reproducing `AV_PKT_DATA_PALETTE` side data per packet (0 = none).
//! - `<name>_ref.bin.z`: zlib-compressed concatenation of the oracle's
//!   rawvideo frames (`ffmpeg -cpuflags 0 -i sample -map 0:v:0
//!   -fps_mode passthrough -f rawvideo`). PAL8 frames are `width*height`
//!   index bytes followed by the 1024-byte palette plane.
//! - `meta.txt`: sample name, dimensions, format and the embedded prefix.
//!
//! Prefixes are limited to the first N frames of each FATE sample to keep
//! the repository small; the prefix length is asserted against the assets:
//!
//! | test   | FATE sample                    | size / format          | frames |
//! |--------|--------------------------------|------------------------|--------|
//! | GDV    | `gdv/ace.gdv`                  | 170x140 pal8           | 8      |
//! | IDCIN  | `idcin/idlog-2MB.cin`          | 320x240 pal8           | 6      |
//! | CSCD   | `CSCD/sample_video.avi`        | 300x300 bgr0           | 12     |
//! | PAF    | `paf/hod1-partial.paf`         | 256x192 pal8           | 3      |

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_CSCD, AV_CODEC_ID_GDV, AV_CODEC_ID_IDCIN, AV_CODEC_ID_PAF_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::cscd::AV_PIX_FMT_BGR0;
use rustmpeg_codecs_video::{CscdDecoder, GdvDecoder, IdcinDecoder, PafVideoDecoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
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

/// Split `count` x (`u32 len` + bytes) palette side data.
fn split_palettes(blob: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut off = 0;
    while off < blob.len() {
        let len = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        out.push(blob[off..off + len].to_vec());
        off += len;
    }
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

// --------------------------------------------------------------------- GDV

#[test]
fn gdv_fate_prefix_is_pixel_exact() {
    const W: usize = 170;
    const H: usize = 140;
    const FRAME: usize = W * H + 1024;
    let packets = split_packets(&asset("gdv", "gdv_packets.bin"));
    let palettes = split_palettes(&asset("gdv", "gdv_palette.bin"));
    let reference = inflate(&asset("gdv", "gdv_ref.bin.z"));
    assert_eq!(packets.len(), 8);
    assert_eq!(palettes.len(), packets.len());
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = GdvDecoder::new();
    dec.open(&par(AV_CODEC_ID_GDV, W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for (pkt, pal) in packets.iter().zip(palettes.iter()) {
        let mut p = AVPacket::new(pkt);
        if !pal.is_empty() {
            p.side_data.push((0, pal.clone()));
        }
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        frames.push(frame_bytes(&f, 2, &[H, 1], &[W, 1024]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("gdv frame {i}"), got, want);
    }
}

// ------------------------------------------------------------------- IDCIN

fn idcin_par(w: i32, h: i32) -> AVCodecParameters {
    let mut p = par(AV_CODEC_ID_IDCIN, w, h);
    p.extradata = asset("idcin", "idcin_extradata.bin");
    p
}

#[test]
fn idcin_fate_prefix_is_pixel_exact() {
    const W: usize = 320;
    const H: usize = 240;
    const FRAME: usize = W * H + 1024;
    let packets = split_packets(&asset("idcin", "idcin_packets.bin"));
    let palettes = split_palettes(&asset("idcin", "idcin_palette.bin"));
    let reference = inflate(&asset("idcin", "idcin_ref.bin.z"));
    assert_eq!(packets.len(), 6);
    assert_eq!(palettes.len(), packets.len());
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = IdcinDecoder::new();
    dec.open(&idcin_par(W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for (pkt, pal) in packets.iter().zip(palettes.iter()) {
        let mut p = AVPacket::new(pkt);
        if !pal.is_empty() {
            p.side_data.push((0, pal.clone()));
        }
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        frames.push(frame_bytes(&f, 2, &[H, 1], &[W, 1024]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("idcin frame {i}"), got, want);
    }
}

#[test]
fn idcin_requires_exact_huffman_extradata() {
    // C: extradata_size != 64 KiB -> return -1.
    let mut p = par(AV_CODEC_ID_IDCIN, 320, 240);
    assert_eq!(IdcinDecoder::new().open(&p).unwrap_err(), -1);
    p.extradata = vec![0u8; 65535];
    assert_eq!(IdcinDecoder::new().open(&p).unwrap_err(), -1);
    p.extradata = vec![0u8; 65537];
    assert_eq!(IdcinDecoder::new().open(&p).unwrap_err(), -1);
}

#[test]
fn idcin_huffman_decode_error_is_invalid() {
    // A packet shorter than the Huffman stream needs: C returns -1 after
    // logging "Huffman decode error".
    let mut dec = IdcinDecoder::new();
    dec.open(&idcin_par(320, 240)).unwrap();
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&[0u8; 4]))).unwrap_err(),
        -1
    );
}

#[test]
fn gdv_truncation_never_panics() {
    let packets = split_packets(&asset("gdv", "gdv_packets.bin"));
    let mut dec = GdvDecoder::new();
    dec.open(&par(AV_CODEC_ID_GDV, 170, 140)).unwrap();
    for p in &packets[..4] {
        sweep_packet(&mut dec, p);
    }
    // Also sweep the synthetic multi-mode stream (palette + LZ modes).
    let packets = split_packets(&asset("gdv", "gdv_synth_packets.bin"));
    let mut dec = GdvDecoder::new();
    dec.open(&par(AV_CODEC_ID_GDV, 32, 24)).unwrap();
    for p in &packets {
        sweep_packet(&mut dec, p);
    }
}

#[test]
fn idcin_truncation_never_panics() {
    let packets = split_packets(&asset("idcin", "idcin_packets.bin"));
    let mut dec = IdcinDecoder::new();
    dec.open(&idcin_par(320, 240)).unwrap();
    sweep_packet(&mut dec, &packets[0]);
    for p in &packets[1..3] {
        sweep_packet(&mut dec, p);
    }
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

// -------------------------------------------------------------------- CSCD

fn cscd_par(w: i32, h: i32) -> AVCodecParameters {
    let mut p = par(AV_CODEC_ID_CSCD, w, h);
    p.bits_per_coded_sample = 32;
    p
}

#[test]
fn cscd_fate_prefix_is_pixel_exact() {
    const W: usize = 300;
    const H: usize = 300;
    const FRAME: usize = W * H * 4;
    let packets = split_packets(&asset("cscd", "cscd_packets.bin"));
    let reference = inflate(&asset("cscd", "cscd_ref.bin.z"));
    assert_eq!(packets.len(), 12);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = CscdDecoder::new();
    dec.open(&cscd_par(W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BGR0);
        frames.push(frame_bytes(&f, 1, &[H], &[W * 4]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("cscd frame {i}"), got, want);
    }
}

#[test]
fn cscd_rejects_bad_depth_and_short_packet() {
    let mut p = par(AV_CODEC_ID_CSCD, 300, 300);
    p.bits_per_coded_sample = 8;
    assert_eq!(CscdDecoder::new().open(&p).unwrap_err(), AVERROR_INVALIDDATA);
    let mut dec = CscdDecoder::new();
    dec.open(&cscd_par(300, 300)).unwrap();
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&[0u8]))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // Unknown compression (mode 2).
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&[0x04, 0x00]))).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn cscd_zlib_branch_and_depths_are_pixel_exact() {
    // Synthetic single-keyframe AVIs (built by hand) covering the zlib
    // compression branch and all three pixel depths; the oracle decoded each
    // one with `-cpuflags 0` and the reference is its rawvideo output.
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_RGB555LE};
    const W: usize = 64;
    const H: usize = 48;
    for (name, bpp, fmt) in [
        ("cscd_z32", 32usize, AV_PIX_FMT_BGR0),
        ("cscd_z24", 24, AV_PIX_FMT_BGR24),
        ("cscd_z16", 16, AV_PIX_FMT_RGB555LE),
    ] {
        let pkt = asset("cscd", &format!("{name}_pkt.bin"));
        let reference = asset("cscd", &format!("{name}_ref.bin"));
        let mut p = par(AV_CODEC_ID_CSCD, W as i32, H as i32);
        p.bits_per_coded_sample = bpp as i32;
        let mut dec = CscdDecoder::new();
        dec.open(&p).unwrap();
        dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, fmt, "{name}");
        assert_bytes_eq(
            name,
            &frame_bytes(&f, 1, &[H], &[W * bpp / 8]),
            &reference,
        );
    }
}

#[test]
fn cscd_truncation_never_panics() {
    let packets = split_packets(&asset("cscd", "cscd_packets.bin"));
    let mut dec = CscdDecoder::new();
    dec.open(&cscd_par(300, 300)).unwrap();
    sweep_packet(&mut dec, &packets[0]);
    for p in &packets[1..3] {
        sweep_packet(&mut dec, p);
    }
}

// ---------------------------------------------------------------------- PAF

#[test]
fn paf_fate_prefix_is_pixel_exact() {
    const W: usize = 256;
    const H: usize = 192;
    const FRAME: usize = W * H + 1024;
    let packets = split_packets(&asset("paf", "paf_packets.bin"));
    let reference = inflate(&asset("paf", "paf_ref.bin.z"));
    assert_eq!(packets.len(), 3);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = PafVideoDecoder::new();
    dec.open(&par(AV_CODEC_ID_PAF_VIDEO, W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        frames.push(frame_bytes(&f, 2, &[H, 1], &[W, 1024]));
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("paf frame {i}"), got, want);
    }
}

#[test]
fn paf_rejects_bad_dimensions() {
    assert_eq!(
        PafVideoDecoder::new()
            .open(&par(AV_CODEC_ID_PAF_VIDEO, 254, 192))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        PafVideoDecoder::new()
            .open(&par(AV_CODEC_ID_PAF_VIDEO, 256, 190))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn paf_truncation_never_panics() {
    let packets = split_packets(&asset("paf", "paf_packets.bin"));
    let mut dec = PafVideoDecoder::new();
    dec.open(&par(AV_CODEC_ID_PAF_VIDEO, 256, 192)).unwrap();
    for p in &packets {
        sweep_packet(&mut dec, p);
    }
}

/// Synthetic GDV stream (built with the GDV muxer layout) that exercises the
/// compression modes the FATE samples never use: 1 and 0 (palette from the
/// bitstream), 2 and 5 (Bits8 literal runs), 6 (Bits32 skip) and 8 (Bits32
/// skip with 8-bit extension). The oracle decoded it with the stock gdv
/// demuxer; packets are the demuxer payloads.
#[test]
fn gdv_synthetic_modes_are_pixel_exact() {
    const W: usize = 32;
    const H: usize = 24;
    const FRAME: usize = W * H + 1024;
    let packets = split_packets(&asset("gdv", "gdv_synth_packets.bin"));
    let reference = inflate(&asset("gdv", "gdv_synth_ref.bin.z"));
    assert_eq!(packets.len(), 6);
    assert_eq!(reference.len(), packets.len() * FRAME);

    let mut dec = GdvDecoder::new();
    dec.open(&par(AV_CODEC_ID_GDV, W as i32, H as i32)).unwrap();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        frames.push(frame_bytes(&f, 2, &[H, 1], &[W, 1024]));
    }
    for (i, (got, want)) in frames
        .iter()
        .zip(reference.chunks_exact(FRAME))
        .enumerate()
    {
        assert_bytes_eq(&format!("gdv synth frame {i}"), got, want);
    }
}
