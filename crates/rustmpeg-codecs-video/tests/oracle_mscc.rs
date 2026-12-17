//! Oracle tests for the MSCC/SRGC decoder (`libavcodec/mscc.c`).
//!
//! FATE has no MSCC or SRGC sample: `fate-suite.ffmpeg.org` only ships
//! `mss1/` and `mss2/` directories (MSS1 is a different codec, ported in
//! `mss1.rs`). The samples under `tests/mscc/` were therefore crafted as
//! AVI streams (8/16/24/32 bpp, MSCC and SRGC fourcc) and decoded with
//! system ffmpeg 9.1 (`ffmpeg -i crafted.avi -f rawvideo`), whose raw
//! output is embedded as `ref.hex`; packets are embedded as
//! `pktNNNN.hex` and, for PAL8, the AVI palette as `palette.hex` and the
//! per-frame palette plane as `palref.hex`.
//!
//! Every frame of every case is compared byte-for-byte with the oracle.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MSCC, AV_CODEC_ID_MSS1, AV_CODEC_ID_SRGC, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder as _};
use rustmpeg_codecs_video::{MsccDecoder, SrgcDecoder};
use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::hashes::AvSha;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_BGRA, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555LE,
};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};

fn data_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mscc")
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

fn params(width: i32, height: i32, bpcs: i32, codec_id: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec_id);
    par.width = width;
    par.height = height;
    par.bits_per_coded_sample = bpcs;
    par
}

/// Feed the embedded packets (palette side data on the first packet only,
/// like the AVI demuxer) and drain frames.
fn decode(name: &str, width: i32, height: i32, bpcs: i32, codec_id: i32) -> Vec<AVFrame> {
    let par = params(width, height, bpcs, codec_id);
    let mut dec: Box<dyn rustmpeg_codec_core::traits::Decoder> = if codec_id == AV_CODEC_ID_SRGC {
        Box::new(SrgcDecoder::new())
    } else {
        Box::new(MsccDecoder::new())
    };
    dec.open(&par).unwrap();
    let palette = if bpcs == 8 {
        Some(load_hex(&format!("{name}/palette.hex")))
    } else {
        None
    };
    let mut frames = Vec::new();
    for (i, data) in packets(name).iter().enumerate() {
        let mut pkt = AVPacket::new(data);
        if i == 0 {
            if let Some(pal) = &palette {
                pkt.side_data.push((0, pal.clone())); // AV_PKT_DATA_PALETTE
            }
        }
        dec.send_packet(Some(&pkt)).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(f) => frames.push(f),
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("{name}: decode error {e}"),
            }
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{name}: flush error {e}"),
        }
    }
    frames
}

fn check_raw(name: &str, width: i32, height: i32, bpcs: i32, format: i32) {
    let codec_id = if name.starts_with("srgc") {
        AV_CODEC_ID_SRGC
    } else {
        AV_CODEC_ID_MSCC
    };
    let frames = decode(name, width, height, bpcs, codec_id);
    let raw = load_hex(&format!("{name}/ref.hex"));
    let bpp = (bpcs / 8) as usize;
    let fsz = width as usize * height as usize * bpp;
    assert_eq!(raw.len() % fsz, 0, "{name}: ref size");
    let n = raw.len() / fsz;
    assert_eq!(frames.len(), n, "{name}: frame count");
    let palref = if bpcs == 8 {
        Some(load_hex(&format!("{name}/palref.hex")))
    } else {
        None
    };
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.width, width, "{name} frame {i}: width");
        assert_eq!(f.height, height, "{name} frame {i}: height");
        assert_eq!(f.format, format, "{name} frame {i}: format");
        assert_eq!(
            f.linesize[0],
            (width as usize * bpp) as i32,
            "{name} frame {i}: linesize"
        );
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
        if let Some(palref) = &palref {
            assert_eq!(
                f.linesize[1] as usize, 1024,
                "{name} frame {i}: pal linesize"
            );
            let pal = f.plane(1);
            let expect = &palref[i * 1024..(i + 1) * 1024];
            assert_eq!(&pal[..1024], expect, "{name} frame {i}: palette plane");
        }
    }
}

#[test]
fn mscc_bgr24_all_frames_pixel_exact() {
    check_raw("mscc_bgr24_8x4", 8, 4, 24, AV_PIX_FMT_BGR24);
}

#[test]
fn mscc_pal8_all_frames_pixel_exact() {
    // width 6 with 8 bpp: stride is 8, so the upstream quirk of seeking by
    // width * bpp (not stride) is exercised.
    check_raw("mscc_pal8_6x3", 6, 3, 8, AV_PIX_FMT_PAL8);
}

#[test]
fn mscc_rgb555_all_frames_pixel_exact() {
    // width 5 with 16 bpp: stride 12 vs row copy 10.
    check_raw("mscc_rgb555_5x3", 5, 3, 16, AV_PIX_FMT_RGB555LE);
}

#[test]
fn mscc_bgra_all_frames_pixel_exact() {
    check_raw("mscc_bgra_4x3", 4, 3, 32, AV_PIX_FMT_BGRA);
}

#[test]
fn srgc_bgr24_all_frames_pixel_exact() {
    check_raw("srgc_bgr24_8x4", 8, 4, 24, AV_PIX_FMT_BGR24);
}

#[test]
fn open_rejects_unsupported_bits_per_coded_sample() {
    let mut d = MsccDecoder::new();
    assert_eq!(
        d.open(&params(4, 4, 12, AV_CODEC_ID_MSCC)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    let mut d = SrgcDecoder::new();
    assert_eq!(
        d.open(&params(4, 4, 0, AV_CODEC_ID_SRGC)).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn short_packet_is_ignored() {
    let mut d = MsccDecoder::new();
    d.open(&params(4, 4, 24, AV_CODEC_ID_MSCC)).unwrap();
    for len in 0..3 {
        let pkt = AVPacket::new(&[0xAA; 3][..len]);
        d.send_packet(Some(&pkt)).unwrap();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    }
}

#[test]
fn bad_zlib_stream_is_unknown_error() {
    let mut d = MsccDecoder::new();
    d.open(&params(4, 4, 24, AV_CODEC_ID_MSCC)).unwrap();
    let pkt = AVPacket::new(&[0, 0, 0x78, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_UNKNOWN);
}

#[test]
fn inflate_output_beyond_decomp_size_is_unknown_error() {
    // 1x1 24bpp: stride 4, uncomp 4, decomp 8. 100 bytes of zlib output
    // exceed avail_out, which upstream reports as AVERROR_UNKNOWN.
    let rle = [0u8; 100];
    let z = rustmpeg_bitstream::inflate::deflate_zlib_stored(&rle);
    let mut d = SrgcDecoder::new();
    d.open(&params(1, 1, 24, AV_CODEC_ID_SRGC)).unwrap();
    let pkt = AVPacket::new(&z);
    assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_UNKNOWN);
}

#[test]
fn rle_run_past_buffer_is_invalid_data() {
    // 1x1 24bpp: 4 bytes of writable space; a run of 255 must be rejected.
    let rle = [255u8, 1, 2, 3];
    let z = rustmpeg_bitstream::inflate::deflate_zlib_stored(&rle);
    let mut d = SrgcDecoder::new();
    d.open(&params(1, 1, 24, AV_CODEC_ID_SRGC)).unwrap();
    let pkt = AVPacket::new(&z);
    assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn rle_without_end_marker_is_invalid_data() {
    // Fills the whole 2x1 24bpp buffer but never writes the 0,1 end code.
    let rle = [2u8, 1, 2, 3, 2, 4, 5, 6];
    let z = rustmpeg_bitstream::inflate::deflate_zlib_stored(&rle);
    let mut d = SrgcDecoder::new();
    d.open(&params(2, 1, 24, AV_CODEC_ID_SRGC)).unwrap();
    let pkt = AVPacket::new(&z);
    assert_eq!(d.send_packet(Some(&pkt)).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn wrong_sized_palette_side_data_is_ignored() {
    // Decode the PAL8 sample's first packet with a 100-byte palette: the
    // decoder keeps its previous (zero) palette and still decodes pixels.
    let name = "mscc_pal8_6x3";
    let mut d = MsccDecoder::new();
    d.open(&params(6, 3, 8, AV_CODEC_ID_MSCC)).unwrap();
    let data = packets(name).remove(0);
    let mut pkt = AVPacket::new(&data);
    pkt.side_data.push((0, vec![0xAB; 100]));
    d.send_packet(Some(&pkt)).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(&f.plane(1)[..1024], &[0u8; 1024]);
}

#[test]
fn palette_side_data_persists_across_frames() {
    let name = "mscc_pal8_6x3";
    let palette = load_hex(&format!("{name}/palette.hex"));
    let mut d = MsccDecoder::new();
    d.open(&params(6, 3, 8, AV_CODEC_ID_MSCC)).unwrap();
    for (i, data) in packets(name).iter().enumerate() {
        let mut pkt = AVPacket::new(data);
        if i == 0 {
            pkt.side_data.push((0, palette.clone()));
        }
        d.send_packet(Some(&pkt)).unwrap();
        let f = d.receive_frame().unwrap();
        // Frame 2 has no side data and must reuse the palette.
        let pal = f.plane(1);
        for j in 0..256 {
            let expect = [palette[j * 4], palette[j * 4 + 1], palette[j * 4 + 2], 0xFF];
            assert_eq!(
                &pal[j * 4..j * 4 + 4],
                &expect,
                "frame {i} palette entry {j}"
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

/// The FATE MSS1 sample `mss1/screen_codec.wmv` (1024x768 PAL8, 20 packets),
/// included because the brief's MSS1 arm points at this sample. Extradata
/// and packets were extracted with `ffprobe -show_data`; `ref_sha256.txt`
/// holds the per-frame SHA-256 of system ffmpeg 9.1's raw pal8 output
/// (pixel plane and palette plane) for every frame.
#[test]
fn mss1_fate_screen_codec_all_frames_exact() {
    let mut par = params(1024, 768, 0, AV_CODEC_ID_MSS1);
    par.extradata = load_hex("mss1_fate/extradata.hex");
    let mut dec = rustmpeg_codecs_video::mss1::Mss1Decoder::new();
    dec.open(&par).unwrap();
    let mut frames = Vec::new();
    for i in 0.. {
        let path = data_dir().join(format!("mss1_fate/pkts/pkt{i:04}.hex"));
        if !path.exists() {
            break;
        }
        let pkt = AVPacket::new(&load_hex(&format!("mss1_fate/pkts/pkt{i:04}.hex")));
        dec.send_packet(Some(&pkt)).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(f) => frames.push(f),
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("mss1 pkt {i}: decode error {e}"),
            }
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("mss1 flush error {e}"),
        }
    }
    let refs: Vec<(String, String)> =
        std::fs::read_to_string(data_dir().join("mss1_fate/ref_sha256.txt"))
            .unwrap()
            .lines()
            .map(|l| {
                let mut it = l.split_whitespace();
                it.next();
                (
                    it.next().unwrap().to_string(),
                    it.next().unwrap().to_string(),
                )
            })
            .collect();
    assert_eq!(frames.len(), refs.len(), "mss1: frame count");
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.width, 1024, "mss1 frame {i}: width");
        assert_eq!(f.height, 768, "mss1 frame {i}: height");
        assert_eq!(f.format, AV_PIX_FMT_PAL8, "mss1 frame {i}: format");
        assert_eq!(sha256(f.plane(0)), refs[i].0, "mss1 frame {i}: pixels");
        assert_eq!(
            sha256(&f.plane(1)[..1024]),
            refs[i].1,
            "mss1 frame {i}: palette"
        );
    }
}

/// Same never-panic sweep for the MSS1 decoder (key frame packet).
#[test]
fn mss1_truncation_and_corruption_never_panic() {
    let ed = load_hex("mss1_fate/extradata.hex");
    let data = load_hex("mss1_fate/pkts/pkt0000.hex");
    let try_packet = |pkt_data: &[u8]| {
        let mut par = params(1024, 768, 0, AV_CODEC_ID_MSS1);
        par.extradata = ed.clone();
        let mut d = rustmpeg_codecs_video::mss1::Mss1Decoder::new();
        d.open(&par).unwrap();
        let pkt = AVPacket::new(pkt_data);
        let _ = d.send_packet(Some(&pkt));
        let _ = d.receive_frame();
    };
    try_packet(&[]);
    for cut in (0..=data.len()).step_by(53) {
        try_packet(&data[..cut]);
    }
    for pos in (0..data.len()).step_by(97) {
        for x in [0x01u8, 0x80, 0xFF] {
            let mut bad = data.clone();
            bad[pos] ^= x;
            try_packet(&bad);
        }
    }
}

/// Truncations and bit flips must never panic: any prefix of a valid packet
/// and every single-byte corruption is fed to the decoder.
#[test]
fn truncation_and_corruption_never_panic() {
    let name = "mscc_bgr24_8x4";
    let data = packets(name).remove(0);
    for cut in 0..=data.len() {
        let mut d = MsccDecoder::new();
        d.open(&params(8, 4, 24, AV_CODEC_ID_MSCC)).unwrap();
        let pkt = AVPacket::new(&data[..cut]);
        let _ = d.send_packet(Some(&pkt));
        let _ = d.receive_frame();
    }
    for pos in 0..data.len() {
        for x in [0x00u8, 0x01, 0x7F, 0x80, 0xFF] {
            let mut bad = data.clone();
            bad[pos] ^= x;
            let mut d = MsccDecoder::new();
            d.open(&params(8, 4, 24, AV_CODEC_ID_MSCC)).unwrap();
            let pkt = AVPacket::new(&bad);
            let _ = d.send_packet(Some(&pkt));
            let _ = d.receive_frame();
        }
    }
}
