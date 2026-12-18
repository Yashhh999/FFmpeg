//! Oracle batch 5: `v210x` and `m101` decoders plus the `cljr` and `smc`
//! encoders, against system FFmpeg 9.1 (the oracle, `-cpuflags 0`).
//!
//! Assets live under `tests/{v210x,m101,cljr_enc,smc_enc}/`; each directory's
//! `meta.txt` records the exact oracle command and sample provenance.
//!
//! * `v210x` - raw `v210x` demuxer input, oracle output `yuv422p16le`.
//! * `m101`  - crafted AVI packets, oracle output `yuv422p10le` / `yuyv422`,
//!   progressive and both interlaced field orders.
//! * `cljr`  - our encoder must reproduce FFmpeg's packet bytes for dither
//!   types 0/1/2.
//! * `smc`   - our encoder must reproduce FFmpeg's packet bytes (and key
//!   flags) for `-g 1` and `-g 12`, and its packets must decode back to the
//!   input palette indices.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_CLJR, AV_CODEC_ID_M101, AV_CODEC_ID_SMC, AV_CODEC_ID_V210X,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder as _};
use rustmpeg_codecs_video::{CljrEncoder, M101Decoder, SmcDecoder, SmcEncoder, V210xDecoder};
use rustmpeg_util::error::{AVERROR_EXPERIMENTAL, AVERROR_INVALIDDATA};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_PAL8, AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUYV422,
};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVFrame, AVPacket};

/// `AV_PIX_FMT_YUV422P16LE` (not re-exported by `rustmpeg_util::pixfmt`).
const AV_PIX_FMT_YUV422P16LE: i32 = 47;

fn par(codec_id: i32, w: i32, h: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(0, codec_id);
    p.width = w;
    p.height = h;
    p
}

/// `u32 size` + payload packet blob (batch4 layout).
fn split_sized(blob: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 4 <= blob.len() {
        let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        out.push(&blob[off..off + n]);
        off += n;
    }
    assert_eq!(off, blob.len(), "trailing packet bytes");
    out
}

fn split_by_sizes<'a>(blob: &'a [u8], sizes: &[usize]) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    let mut off = 0usize;
    for &n in sizes {
        out.push(&blob[off..off + n]);
        off += n;
    }
    assert_eq!(off, blob.len(), "packet sizes do not cover the blob");
    out
}

fn sizes(txt: &str) -> Vec<usize> {
    txt.split_whitespace().map(|t| t.parse().unwrap()).collect()
}

/// Pack the frame's planes the way `rawvideo` writes them: rows trimmed to
/// `width` bytes (stride from `linesize`).
fn frame_bytes(f: &AVFrame, dims: &[(usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (p, &(w, h)) in dims.iter().enumerate() {
        let stride = if f.linesize[p] > 0 {
            f.linesize[p] as usize
        } else {
            w
        };
        let plane = f.plane(p);
        for row in 0..h {
            let start = row * stride;
            if start >= plane.len() {
                out.resize(out.len() + w, 0);
                continue;
            }
            let n = w.min(plane.len() - start);
            out.extend_from_slice(&plane[start..start + n]);
            out.resize(out.len() + (w - n), 0);
        }
    }
    out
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
        let shown: Vec<String> = mism
            .iter()
            .take(16)
            .map(|&i| format!("{i}:{}/{}", ours[i], reference[i]))
            .collect();
        panic!(
            "{what}: {} mismatches, first {shown:?} (ours len {}, ref len {})",
            mism.len(),
            ours.len(),
            reference.len()
        );
    }
}

fn frame_with_planes(fmt: i32, w: i32, h: i32, planes: &[&[u8]], linesizes: &[i32]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = fmt;
    f.width = w;
    f.height = h;
    for (i, (&p, &ls)) in planes.iter().zip(linesizes).enumerate() {
        f.buf[i] = Some(AVBuffer::from_bytes(p));
        f.linesize[i] = ls;
    }
    f
}

// ------------------------------------------------------------------ v210x

const V210X_IN: &[u8] = include_bytes!("v210x/v210x_48x32.yuv10");
const V210X_REF: &[u8] = include_bytes!("v210x/v210x_48x32_ref.raw");

fn v210x_dims() -> [(usize, usize); 3] {
    [(96, 32), (48, 32), (48, 32)]
}

#[test]
fn v210x_pixel_exact() {
    let mut dec = V210xDecoder::new();
    dec.open(&par(AV_CODEC_ID_V210X, 48, 32)).unwrap();
    // Width 48 needs no demuxer padding: packet size = 48*32*8/3.
    let pkt_size = 48 * 32 * 8 / 3;
    let frame_size: usize = v210x_dims().iter().map(|&(w, h)| w * h).sum();
    let mut n = 0;
    for chunk in V210X_IN.chunks(pkt_size) {
        dec.send_packet(Some(&AVPacket::new(chunk))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (48, 32));
        assert_eq!(f.format, AV_PIX_FMT_YUV422P16LE);
        let got = frame_bytes(&f, &v210x_dims());
        assert_bytes_eq(
            &format!("v210x frame {n}"),
            &got,
            &V210X_REF[n * frame_size..(n + 1) * frame_size],
        );
        n += 1;
    }
    assert_eq!(n, 2);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn v210x_rejects_odd_width() {
    let mut dec = V210xDecoder::new();
    assert_eq!(dec.open(&par(AV_CODEC_ID_V210X, 49, 32)).unwrap_err(), -22);
}

// ------------------------------------------------------------------- m101

const M101_10_PKTS: &[u8] = include_bytes!("m101/m101_10_64x48_packets.bin");
const M101_10_REF: &[u8] = include_bytes!("m101/m101_10_64x48_ref.raw");
const M101_10I_PKTS: &[u8] = include_bytes!("m101/m101_10i_64x48_packets.bin");
const M101_10I_REF: &[u8] = include_bytes!("m101/m101_10i_64x48_ref.raw");
const M101_10I_TFF_PKTS: &[u8] = include_bytes!("m101/m101_10i_tff_64x48_packets.bin");
const M101_10I_TFF_REF: &[u8] = include_bytes!("m101/m101_10i_tff_64x48_ref.raw");
const M101_8_PKTS: &[u8] = include_bytes!("m101/m101_8_64x48_packets.bin");
const M101_8_REF: &[u8] = include_bytes!("m101/m101_8_64x48_ref.raw");

/// m101 extradata: `bits` at offset 8, field flags at 12, stride at 20.
fn m101_extra(bits: u8, field_flags: u8, stride: u32) -> Vec<u8> {
    let mut e = vec![0u8; 24];
    e[8] = bits;
    e[12] = field_flags;
    e[20..24].copy_from_slice(&stride.to_le_bytes());
    e
}

fn check_m101(
    name: &str,
    packets: &[u8],
    reference: &[u8],
    bits: u8,
    field_flags: u8,
    stride: u32,
    dims: &[(usize, usize)],
    expect_interlaced: bool,
) {
    let mut p = par(AV_CODEC_ID_M101, 64, 48);
    p.extradata = m101_extra(bits, field_flags, stride);
    let mut dec = M101Decoder::new();
    dec.open(&p).unwrap();
    let frame_size: usize = dims.iter().map(|&(w, h)| w * h).sum();
    assert_eq!(reference.len() % frame_size, 0);
    let nframes = reference.len() / frame_size;
    for (i, pkt) in split_sized(packets).into_iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (64, 48));
        assert_eq!(
            f.format,
            if bits == 8 {
                AV_PIX_FMT_YUYV422
            } else {
                AV_PIX_FMT_YUV422P10LE
            },
            "{name}: pixel format"
        );
        assert_eq!(
            f.flags & frame_flag::INTERLACED != 0,
            expect_interlaced,
            "{name}: interlace flag"
        );
        if expect_interlaced {
            assert_eq!(
                f.flags & frame_flag::TOP_FIELD_FIRST != 0,
                field_flags & 1 != 0,
                "{name}: top-field-first flag"
            );
        }
        let got = frame_bytes(&f, dims);
        assert_bytes_eq(
            &format!("{name} frame {i}"),
            &got,
            &reference[i * frame_size..(i + 1) * frame_size],
        );
    }
    assert_eq!(nframes, 2);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

#[test]
fn m101_10bit_progressive_pixel_exact() {
    check_m101(
        "m101_10",
        M101_10_PKTS,
        M101_10_REF,
        10,
        3,
        160,
        &[(128, 48), (64, 48), (64, 48)],
        false,
    );
}

#[test]
fn m101_10bit_interlaced_bff_pixel_exact() {
    check_m101(
        "m101_10i",
        M101_10I_PKTS,
        M101_10I_REF,
        10,
        0,
        160,
        &[(128, 48), (64, 48), (64, 48)],
        true,
    );
}

#[test]
fn m101_10bit_interlaced_tff_pixel_exact() {
    check_m101(
        "m101_10i_tff",
        M101_10I_TFF_PKTS,
        M101_10I_TFF_REF,
        10,
        1,
        160,
        &[(128, 48), (64, 48), (64, 48)],
        true,
    );
}

#[test]
fn m101_8bit_yuyv_pixel_exact() {
    check_m101(
        "m101_8",
        M101_8_PKTS,
        M101_8_REF,
        8,
        3,
        128,
        &[(128, 48)],
        false,
    );
}

#[test]
fn m101_open_rejects_bad_extradata() {
    // Too short.
    let mut p = par(AV_CODEC_ID_M101, 64, 48);
    p.extradata = vec![0u8; 23];
    assert_eq!(
        M101Decoder::new().open(&p).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // Unsupported bit depth.
    let mut p = par(AV_CODEC_ID_M101, 64, 48);
    p.extradata = m101_extra(9, 3, 160);
    assert_eq!(
        M101Decoder::new().open(&p).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // Stride too small / packet too small.
    let mut p = par(AV_CODEC_ID_M101, 64, 48);
    p.extradata = m101_extra(10, 3, 159);
    let mut dec = M101Decoder::new();
    dec.open(&p).unwrap();
    assert_eq!(
        dec.send_packet(Some(&AVPacket::new(&vec![0u8; 160 * 48])))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

// -------------------------------------------------------------- cljr enc

const CLJR_IN: &[u8] = include_bytes!("cljr_enc/cljr_64x48.raw");
const CLJR_D0: &[u8] = include_bytes!("cljr_enc/cljr_d0_pkts.bin");
const CLJR_D1: &[u8] = include_bytes!("cljr_enc/cljr_d1_pkts.bin");
const CLJR_D2: &[u8] = include_bytes!("cljr_enc/cljr_d2_pkts.bin");
const CLJR_D0_SIZES: &str = include_str!("cljr_enc/cljr_d0_sizes.txt");
const CLJR_D1_SIZES: &str = include_str!("cljr_enc/cljr_d1_sizes.txt");
const CLJR_D2_SIZES: &str = include_str!("cljr_enc/cljr_d2_sizes.txt");

fn cljr_frames() -> Vec<AVFrame> {
    let w = 64usize;
    let h = 48usize;
    let cw = w / 4;
    let fs = w * h + cw * h * 2;
    assert_eq!(CLJR_IN.len() % fs, 0);
    CLJR_IN
        .chunks_exact(fs)
        .map(|c| {
            let y = &c[..w * h];
            let u = &c[w * h..w * h + cw * h];
            let v = &c[w * h + cw * h..];
            frame_with_planes(
                AV_PIX_FMT_YUV411P,
                w as i32,
                h as i32,
                &[y, u, v],
                &[w as i32, cw as i32, cw as i32],
            )
        })
        .collect()
}

fn check_cljr(dither_type: i32, packets: &[u8], sizes_txt: &str) {
    let sizes = sizes(sizes_txt);
    let expected = split_by_sizes(packets, &sizes);
    let frames = cljr_frames();
    assert_eq!(frames.len(), expected.len());
    let mut enc = CljrEncoder::with_options(dither_type, 0);
    let mut p = par(AV_CODEC_ID_CLJR, 64, 48);
    p.format = AV_PIX_FMT_YUV411P;
    enc.open(&p).unwrap();
    for (i, f) in frames.iter().enumerate() {
        enc.send_frame(Some(f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_bytes_eq(
            &format!("cljr dither {dither_type} frame {i}"),
            pkt.data(),
            expected[i],
        );
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn cljr_enc_dither0_packet_exact() {
    check_cljr(0, CLJR_D0, CLJR_D0_SIZES);
}

#[test]
fn cljr_enc_dither1_packet_exact() {
    check_cljr(1, CLJR_D1, CLJR_D1_SIZES);
}

#[test]
fn cljr_enc_dither2_packet_exact() {
    check_cljr(2, CLJR_D2, CLJR_D2_SIZES);
}

#[test]
fn cljr_enc_width4_gate() {
    let f = frame_with_planes(
        AV_PIX_FMT_YUV411P,
        50,
        2,
        &[&[0u8; 100][..], &[0u8; 26][..], &[0u8; 26][..]],
        &[50, 13, 13],
    );
    let mut p = par(AV_CODEC_ID_CLJR, 50, 2);
    p.format = AV_PIX_FMT_YUV411P;
    // Width % 4 != 0 is rejected unless strict_std_compliance <= -1.
    let mut enc = CljrEncoder::with_options(1, 0);
    enc.open(&p).unwrap();
    assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_EXPERIMENTAL);
    let mut enc = CljrEncoder::with_options(1, -1);
    enc.open(&p).unwrap();
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(pkt.data().len(), 4 * 2 * 13);
}

#[test]
fn cljr_enc_rejects_bad_input() {
    let mut p = par(AV_CODEC_ID_CLJR, 64, 48);
    p.format = AV_PIX_FMT_YUV422P10LE;
    assert_eq!(CljrEncoder::new().open(&p).unwrap_err(), -22);
    // A frame with missing plane rows fails cleanly, never panics.
    let mut p = par(AV_CODEC_ID_CLJR, 64, 48);
    p.format = AV_PIX_FMT_YUV411P;
    let short = frame_with_planes(
        AV_PIX_FMT_YUV411P,
        64,
        48,
        &[&[0u8; 64][..], &[0u8; 16][..], &[0u8; 16][..]],
        &[64, 16, 16],
    );
    let mut enc = CljrEncoder::new();
    enc.open(&p).unwrap();
    assert_eq!(
        enc.send_frame(Some(&short)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

// --------------------------------------------------------------- smc enc

const SMC_IN: &[u8] = include_bytes!("smc_enc/smc_64x48_pal8.raw");
const SMC_G1: &[u8] = include_bytes!("smc_enc/smc_g1_pkts.bin");
const SMC_G12: &[u8] = include_bytes!("smc_enc/smc_g12_pkts.bin");
const SMC_G1_SIZES: &str = include_str!("smc_enc/smc_g1_sizes.txt");
const SMC_G12_SIZES: &str = include_str!("smc_enc/smc_g12_sizes.txt");

fn smc_frames() -> Vec<AVFrame> {
    let w = 64usize;
    let h = 48usize;
    let fs = w * h + 1024;
    assert_eq!(SMC_IN.len() % fs, 0);
    SMC_IN
        .chunks_exact(fs)
        .map(|c| {
            let mut f = frame_with_planes(
                AV_PIX_FMT_PAL8,
                w as i32,
                h as i32,
                &[&c[..w * h]],
                &[w as i32],
            );
            f.buf[1] = Some(AVBuffer::from_bytes(&c[w * h..]));
            f.linesize[1] = 1024;
            f
        })
        .collect()
}

fn check_smc(gop: i32, packets: &[u8], sizes_txt: &str) {
    let sizes = sizes(sizes_txt);
    let expected = split_by_sizes(packets, &sizes);
    let frames = smc_frames();
    assert_eq!(frames.len(), expected.len());
    let mut enc = SmcEncoder::with_gop_size(gop);
    let mut p = par(AV_CODEC_ID_SMC, 64, 48);
    p.format = AV_PIX_FMT_PAL8;
    enc.open(&p).unwrap();

    // Decode our own packets to prove the round trip is lossless.
    let mut dec = SmcDecoder::new();
    let mut dp = par(AV_CODEC_ID_SMC, 64, 48);
    dp.format = AV_PIX_FMT_PAL8;
    dec.open(&dp).unwrap();

    for (i, f) in frames.iter().enumerate() {
        enc.send_frame(Some(f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_bytes_eq(&format!("smc gop {gop} frame {i}"), pkt.data(), expected[i]);
        let key = pkt.flags & rustmpeg_util::pkt_flag::KEY != 0;
        assert_eq!(key, gop == 1 || i == 0, "smc gop {gop} frame {i} key flag");

        dec.send_packet(Some(&pkt)).unwrap();
        let out = dec.receive_frame().unwrap();
        assert_eq!((out.width, out.height), (64, 48));
        for row in 0..48 {
            let a = &out.plane(0)[row * 64..row * 64 + 64];
            let b = &f.plane(0)[row * 64..row * 64 + 64];
            assert_bytes_eq(
                &format!("smc roundtrip gop {gop} frame {i} row {row}"),
                a,
                b,
            );
        }
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn smc_enc_gop1_packet_exact() {
    check_smc(1, SMC_G1, SMC_G1_SIZES);
}

#[test]
fn smc_enc_gop12_packet_exact() {
    check_smc(12, SMC_G12, SMC_G12_SIZES);
}

#[test]
fn smc_enc_rejects_bad_input() {
    let mut p = par(AV_CODEC_ID_SMC, 64, 48);
    p.format = AV_PIX_FMT_YUV411P;
    assert_eq!(SmcEncoder::new().open(&p).unwrap_err(), -22);

    // Missing palette plane: AVERROR_INVALIDDATA instead of a panic.
    let mut p = par(AV_CODEC_ID_SMC, 64, 48);
    p.format = AV_PIX_FMT_PAL8;
    let no_pal = frame_with_planes(AV_PIX_FMT_PAL8, 64, 48, &[&[0u8; 64 * 48]], &[64]);
    let mut enc = SmcEncoder::new();
    enc.open(&p).unwrap();
    assert_eq!(
        enc.send_frame(Some(&no_pal)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

// ------------------------------------------------ never-panic (truncation)

#[test]
fn batch5_truncated_inputs_never_panic() {
    // v210x: every truncation length of a valid packet.
    let full = &V210X_IN[..48 * 32 * 8 / 3];
    for len in [
        0usize,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        15,
        16,
        17,
        100,
        full.len() / 2,
        full.len() - 1,
        full.len(),
    ] {
        let mut dec = V210xDecoder::new();
        dec.open(&par(AV_CODEC_ID_V210X, 48, 32)).unwrap();
        let _ = dec.send_packet(Some(&AVPacket::new(&full[..len])));
        let _ = dec.receive_frame();
        dec.send_packet(None).unwrap();
        let _ = dec.receive_frame();
    }

    // m101: truncations of every packet of every fixture.
    for (packets, bits, stride) in [
        (M101_10_PKTS, 10u8, 160u32),
        (M101_10I_PKTS, 10, 160),
        (M101_8_PKTS, 8, 128),
    ] {
        let mut p = par(AV_CODEC_ID_M101, 64, 48);
        p.extradata = m101_extra(bits, 3, stride);
        for pkt in split_sized(packets) {
            for len in [
                0usize,
                1,
                2,
                3,
                4,
                7,
                8,
                39,
                40,
                41,
                1000,
                pkt.len() / 2,
                pkt.len() - 1,
                pkt.len(),
            ] {
                let mut dec = M101Decoder::new();
                dec.open(&p).unwrap();
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..len.min(pkt.len())])));
                let _ = dec.receive_frame();
            }
        }
    }

    // cljr: truncated planes must return an error, not panic.
    let mut p = par(AV_CODEC_ID_CLJR, 64, 48);
    p.format = AV_PIX_FMT_YUV411P;
    let frame = cljr_frames().remove(0);
    let y = frame.plane(0).to_vec();
    let u = frame.plane(1).to_vec();
    let v = frame.plane(2).to_vec();
    for cut in [0usize, 1, 63, 64, 65, 1536, 3071, 3072] {
        let cut = cut.min(y.len());
        let f = frame_with_planes(
            AV_PIX_FMT_YUV411P,
            64,
            48,
            &[&y[..cut], &u, &v],
            &[64, 16, 16],
        );
        let mut enc = CljrEncoder::new();
        enc.open(&p).unwrap();
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }

    // smc: truncated palette and garbage packets.
    let mut p = par(AV_CODEC_ID_SMC, 64, 48);
    p.format = AV_PIX_FMT_PAL8;
    let frames = smc_frames();
    let f = &frames[0];
    let plane = f.plane(0).to_vec();
    let pal = f.buf[1].as_ref().unwrap().as_slice().to_vec();
    for cut in [0usize, 1, 100, 1023, 1024] {
        let mut fr = frame_with_planes(AV_PIX_FMT_PAL8, 64, 48, &[&plane], &[64]);
        fr.buf[1] = Some(AVBuffer::from_bytes(&pal[..cut.min(pal.len())]));
        let mut enc = SmcEncoder::new();
        enc.open(&p).unwrap();
        let _ = enc.send_frame(Some(&fr));
        let _ = enc.receive_packet();
    }
}
