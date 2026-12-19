//! Oracle batch 14: self-contained `libavcodec` video modules.
//!
//! Oracle sources, both from FFmpeg release/9.1:
//!
//! - `flv`: real FLV1 (Sorenson Spark) packets produced by ffmpeg 9.1's
//!   `flv` encoder and reference frames decoded by ffmpeg 9.1 with
//!   `-cpuflags 0`; `*_packets.bin` is `u32 count`, `count` x `u32 size`,
//!   then the payload blob; `*_frames.md5` is one MD5 per decoded frame of
//!   the packed visible planes.
//!
//! The tests never invoke C or ffmpeg.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::hashes::AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `u32 count`, `count` x `u32 size`, payload blob.
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4);
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::new();
    for sz in sizes {
        out.push(blob[off..off + sz].to_vec());
        off += sz;
    }
    assert_eq!(off, blob.len());
    out
}

/// Packs the visible part of every plane, matching the oracle rawvideo output.
fn pack_frame(f: &AVFrame, planes: &[(usize, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(p, w, h) in planes {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..h {
            let row = y * ls;
            out.extend_from_slice(&plane[row..row + w]);
        }
    }
    out
}

// ------------------------------------------------------------------- flv

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLV1;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::flv::FlvDecoder;

fn flv_planes() -> Vec<(usize, usize, usize)> {
    vec![(0, 64, 48), (1, 32, 24), (2, 32, 24)]
}

fn flv_open() -> FlvDecoder {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_FLV1);
    par.width = 64;
    par.height = 48;
    let mut dec = FlvDecoder::new();
    dec.open(&par).unwrap();
    dec
}

#[test]
fn flv1_frames_exact() {
    let packets = split_packets(&asset("flv", "flv1_packets.bin"));
    let expected: Vec<String> = String::from_utf8(asset("flv", "flv1_frames.md5"))
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect();

    let mut dec = flv_open();
    let planes = flv_planes();
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len(), "frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(&md5_hex(frame), want, "frame {i} md5");
    }
}

#[test]
fn flv1_truncated_never_panics() {
    let packets = split_packets(&asset("flv", "flv1_packets.bin"));
    let mut dec = flv_open();
    for pkt in &packets {
        for cut in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 64, 100, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// ------------------------------------------------------------------ avs2

use rustmpeg_codecs_video::avs2::FF_AVS2_FRAME_RATE_TAB;

#[test]
fn avs2_frame_rate_tab_matches_upstream_c() {
    let txt = String::from_utf8(asset("avs2", "frame_rate.txt")).unwrap();
    let want: Vec<(i32, i32)> = txt
        .lines()
        .map(|l| {
            let mut it = l.split_whitespace();
            (
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
            )
        })
        .collect();
    assert_eq!(want.len(), 16);
    for (i, &(num, den)) in want.iter().enumerate() {
        assert_eq!(
            (FF_AVS2_FRAME_RATE_TAB[i].num, FF_AVS2_FRAME_RATE_TAB[i].den),
            (num, den),
            "entry {i}"
        );
    }
}

// ------------------------------------------------------------ rv10 / rv20

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_RV10, AV_CODEC_ID_RV20};
use rustmpeg_codecs_video::rv10::Rv10Decoder;

fn rv_case(dir: &str, rv20: bool) {
    let txt = String::from_utf8(asset(dir, &format!("{dir}_meta.txt"))).unwrap();
    let (mut w, mut h) = (0usize, 0usize);
    for line in txt.lines() {
        if let Some(v) = line.strip_prefix("w ") {
            w = v.trim().parse().unwrap();
        }
        if let Some(v) = line.strip_prefix("h ") {
            h = v.trim().parse().unwrap();
        }
    }
    let packets = split_packets(&asset(dir, &format!("{dir}_packets.bin")));
    let extradata = asset(dir, &format!("{dir}_extradata.bin"));
    let expected: Vec<String> = String::from_utf8(asset(dir, &format!("{dir}_frames.md5")))
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect();

    let mut par = AVCodecParameters::new(
        0,
        if rv20 { AV_CODEC_ID_RV20 } else { AV_CODEC_ID_RV10 },
    );
    par.width = w as i32;
    par.height = h as i32;
    par.extradata = extradata;
    let mut dec = if rv20 {
        Rv10Decoder::new_rv20()
    } else {
        Rv10Decoder::new()
    };
    dec.open(&par).unwrap();

    let planes = [(0, w, h), (1, w / 2, h / 2), (2, w / 2, h / 2)];
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len(), "{dir}: frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(&md5_hex(frame), want, "{dir}: frame {i} md5");
    }
}

#[test]
fn rv10_frames_exact() {
    rv_case("rv10", false);
}

#[test]
fn rv20_frames_exact() {
    rv_case("rv20", true);
}

#[test]
fn rv10_truncated_never_panics() {
    let packets = split_packets(&asset("rv10", "rv10_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_RV10);
    par.width = 64;
    par.height = 48;
    par.extradata = asset("rv10", "rv10_extradata.bin");
    let mut dec = Rv10Decoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 2, 3, 7, 8, 9, 12, 16, 32, pkt.len() / 2] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

// -------------------------------------------------------------- cavs_aec

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codecs_video::cavs_aec::{ff_cavs_aec_init, CavsAecContext, CAVS_AEC_NUM_CTX};

#[test]
fn cavs_aec_init_matches_upstream_c() {
    let inp = asset("cavs_aec", "aec_in.bin");
    let txt = String::from_utf8(asset("cavs_aec", "aec_out.txt")).unwrap();
    let want: Vec<Vec<i32>> = txt
        .lines()
        .map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect())
        .collect();

    let count = u32::from_le_bytes(inp[0..4].try_into().unwrap()) as usize;
    assert_eq!(count, want.len());
    let mut o = 4usize;
    for (case, want) in want.iter().enumerate() {
        let len = u32::from_le_bytes(inp[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        let data = &inp[o..o + len];
        o += len;

        let mut gb = GetBitContext::init_get_bits(data);
        let mut aec = CavsAecContext::default();
        ff_cavs_aec_init(&mut aec, &mut gb);
        let last = CAVS_AEC_NUM_CTX - 1;
        let got = [
            aec.rs1,
            aec.rt1,
            aec.vs,
            aec.vt,
            aec.ctx[0].mps as i32,
            aec.ctx[0].cycno as i32,
            aec.ctx[0].lg_pmps as i32,
            aec.ctx[last].mps as i32,
            aec.ctx[last].lg_pmps as i32,
        ];
        assert_eq!(&got[..], &want[..], "case {case} len {len}");
    }
    assert_eq!(o, inp.len());
}

// ------------------------------------------------------------------ msa1

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSA1;
use rustmpeg_codecs_video::mss3::Mss3Decoder;

fn msa1_meta() -> (usize, usize) {
    let txt = String::from_utf8(asset("mss3", "msa1_meta.txt")).unwrap();
    let (mut w, mut h) = (0usize, 0usize);
    for line in txt.lines() {
        if let Some(v) = line.strip_prefix("w ") {
            w = v.trim().parse().unwrap();
        }
        if let Some(v) = line.strip_prefix("h ") {
            h = v.trim().parse().unwrap();
        }
    }
    (w, h)
}

#[test]
fn msa1_frames_exact() {
    let (w, h) = msa1_meta();
    assert_eq!((w, h), (1920, 1200));
    let packets = split_packets(&asset("mss3", "msa1_packets.bin"));
    let expected: Vec<String> = String::from_utf8(asset("mss3", "msa1_frames.md5"))
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect();

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MSA1);
    par.width = w as i32;
    par.height = h as i32;
    let mut dec = Mss3Decoder::new();
    dec.open(&par).unwrap();

    let planes = [(0, w, h), (1, w / 2, h / 2), (2, w / 2, h / 2)];
    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            frames.push(pack_frame(&f, &planes));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len(), "frame count");
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(&md5_hex(frame), want, "frame {i} md5");
    }
}

#[test]
fn msa1_truncated_never_panics() {
    let packets = split_packets(&asset("mss3", "msa1_packets.bin"));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MSA1);
    par.width = 1920;
    par.height = 1200;
    let mut dec = Mss3Decoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 5, 13, 26, 27, 28, 40, 100, pkt.len() / 2] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();
}

#[test]
fn msa1_garbage_never_panics() {
    let mut state: u32 = 0x1234_5678;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MSA1);
    par.width = 64;
    par.height = 48;
    let mut dec = Mss3Decoder::new();
    dec.open(&par).unwrap();
    for _ in 0..100 {
        let len = (next() % 300) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        // Valid-looking header sometimes: keyframe flag, 64x48 region.
        if pkt.len() >= 27 && (next() & 1) != 0 {
            pkt[0..4].copy_from_slice(&1u32.to_be_bytes());
            pkt[14..16].copy_from_slice(&64u16.to_be_bytes());
            pkt[16..18].copy_from_slice(&48u16.to_be_bytes());
            pkt[22] = 50;
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

#[test]
fn flv1_garbage_never_panics() {
    let mut state: u32 = 0x0A9B_5EED;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut dec = flv_open();
    for round in 0..300 {
        let len = (next() % 400) as usize;
        let mut pkt = Vec::with_capacity(len + 4);
        if round % 2 == 0 {
            // 17-bit picture start code == 1.
            pkt.extend_from_slice(&[0x00, 0x20]);
        }
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}
