//! Oracle tests for the MS-MPEG4 v1/v2/v3, WMV1 and WMV2 decoders.
//!
//! Streams were produced by the system FFmpeg 9.1 encoders (wmv1, wmv2,
//! msmpeg4v2, msmpeg4) from `testsrc2`, demuxed from AVI (`ffprobe`
//! extradata + packet boundaries), and the references decoded with
//! `ffmpeg -cpuflags 0 -f rawvideo -pix_fmt yuv420p` (the pure C DSP
//! paths). Every fixture is embedded (`tests/wmv/*.hex`): one line of
//! extradata, one packet per line, one reference frame per line.
//!
//! Reproduce a fixture (example, WMV1 64x48):
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=0.5 \
//!        -pix_fmt yuv420p -c:v wmv1 -q:v 2 -f avi w1.avi
//! ffmpeg -cpuflags 0 -i w1.avi -f rawvideo -pix_fmt yuv420p w1.yuv
//! ```
//! The `qlow` variants use `-q:v 31`, `q2` uses `-q:v 2` (`-q:v 1`
//! produces byte-identical output and is not embedded), the `100k`
//! variant uses `-b:v 100k` (WMV1 `inter_intra_pred` path), `loop`
//! variants add `-flags +loop` (WMV2 loop filter) and the odd size is
//! 66x50. A 100x60 variant and 2-second 128x96 clips were additionally
//! checked against the oracle during development but are not embedded.
//! `w2_64x48_mspel` is `w2_64x48_q2` with bit 10 of the first P-frame
//! packet flipped, which turns on the MSPEL quarter-pel path that the
//! encoder never emits.
//!
//! The MSMPEG4 v1 decoder has no encoder in the system FFmpeg build (and
//! no sample stream is available here); it is covered only by the
//! never-panic test and is documented as unverified in `msmpeg4.rs`.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSMPEG4V1, AV_CODEC_ID_MSMPEG4V2, AV_CODEC_ID_MSMPEG4V3,
    AV_CODEC_ID_WMV1, AV_CODEC_ID_WMV2,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::msmpeg4::Msmpeg4Decoder;
use rustmpeg_codecs_video::wmv2::Wmv2Decoder;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

struct Fixture {
    name: &'static str,
    codec: i32,
    w: usize,
    h: usize,
    extra: &'static str,
    pkts: &'static str,
    reference: &'static str,
}

macro_rules! fixture {
    ($name:literal, $codec:expr, $w:expr, $h:expr) => {
        Fixture {
            name: $name,
            codec: $codec,
            w: $w,
            h: $h,
            extra: include_str!(concat!("wmv/", $name, "_extra.hex")),
            pkts: include_str!(concat!("wmv/", $name, "_pkts.hex")),
            reference: include_str!(concat!("wmv/", $name, "_ref.hex")),
        }
    };
}

fn decode_fixture(f: &Fixture) {
    let w = f.w;
    let h = f.h;
    let fsize = w * h * 3 / 2;
    let want_raw: Vec<u8> = f
        .reference
        .lines()
        .filter(|l| !l.trim().is_empty())
        .flat_map(hex_bytes)
        .collect();
    assert_eq!(want_raw.len() % fsize, 0);
    let nframes = want_raw.len() / fsize;
    let pkts: Vec<Vec<u8>> = f
        .pkts
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(hex_bytes)
        .collect();
    assert_eq!(pkts.len(), nframes, "{}: packet count", f.name);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, f.codec);
    par.width = w as i32;
    par.height = h as i32;
    par.extradata = hex_bytes(f.extra);

    let mut d: Box<dyn rustmpeg_codec_core::traits::Decoder> = if f.codec == AV_CODEC_ID_WMV2 {
        Box::new(Wmv2Decoder::new())
    } else {
        Box::new(Msmpeg4Decoder::new(f.codec))
    };
    d.open(&par).unwrap();

    let mut ours_raw: Vec<u8> = Vec::new();
    for pkt in &pkts {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        loop {
            match d.receive_frame() {
                Ok(fr) => {
                    for p in 0..3 {
                        let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
                        let ls = fr.linesize[p] as usize;
                        let plane = fr.plane(p);
                        for y in 0..ph {
                            ours_raw.extend_from_slice(&plane[y * ls..y * ls + pw]);
                        }
                    }
                }
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("{}: decode error {e}", f.name),
            }
        }
    }
    d.send_packet(None).unwrap();
    loop {
        match d.receive_frame() {
            Ok(fr) => {
                for p in 0..3 {
                    let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
                    let ls = fr.linesize[p] as usize;
                    let plane = fr.plane(p);
                    for y in 0..ph {
                        ours_raw.extend_from_slice(&plane[y * ls..y * ls + pw]);
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{}: flush error {e}", f.name),
        }
    }

    assert_eq!(ours_raw.len(), want_raw.len(), "{}: output size", f.name);
    let mut maxdiff = 0i32;
    let mut ndiff = 0usize;
    let mut first_bad = None;
    for i in 0..want_raw.len() {
        let dd = (ours_raw[i] as i32 - want_raw[i] as i32).abs();
        maxdiff = maxdiff.max(dd);
        if dd != 0 {
            ndiff += 1;
            first_bad.get_or_insert((i, ours_raw[i], want_raw[i]));
        }
    }
    eprintln!(
        "{}: maxdiff={maxdiff} ndiff={ndiff} first_bad={first_bad:?}",
        f.name
    );
    assert_eq!(maxdiff, 0, "{}: not pixel exact", f.name);
}

#[test]
fn oracle_wmv1() {
    for f in [
        fixture!("w1_64x48_q2", AV_CODEC_ID_WMV1, 64, 48),
        fixture!("w1_96x80_q2", AV_CODEC_ID_WMV1, 96, 80),
        fixture!("w1_64x48_qlow", AV_CODEC_ID_WMV1, 64, 48),
        fixture!("w1_66x50_q2", AV_CODEC_ID_WMV1, 66, 50),
        fixture!("w1_64x48_100k", AV_CODEC_ID_WMV1, 64, 48),
    ] {
        decode_fixture(&f);
    }
}

#[test]
fn oracle_msmpeg4v2() {
    for f in [
        fixture!("m2_64x48_q2", AV_CODEC_ID_MSMPEG4V2, 64, 48),
        fixture!("m2_96x80_q2", AV_CODEC_ID_MSMPEG4V2, 96, 80),
        fixture!("m2_64x48_qlow", AV_CODEC_ID_MSMPEG4V2, 64, 48),
        fixture!("m2_66x50_q2", AV_CODEC_ID_MSMPEG4V2, 66, 50),
    ] {
        decode_fixture(&f);
    }
}

#[test]
fn oracle_msmpeg4v3() {
    for f in [
        fixture!("m3_64x48_q2", AV_CODEC_ID_MSMPEG4V3, 64, 48),
        fixture!("m3_96x80_q2", AV_CODEC_ID_MSMPEG4V3, 96, 80),
        fixture!("m3_64x48_qlow", AV_CODEC_ID_MSMPEG4V3, 64, 48),
        fixture!("m3_66x50_q2", AV_CODEC_ID_MSMPEG4V3, 66, 50),
    ] {
        decode_fixture(&f);
    }
}

#[test]
fn oracle_wmv2() {
    for f in [
        fixture!("w2_64x48_q2", AV_CODEC_ID_WMV2, 64, 48),
        fixture!("w2_96x80_q2", AV_CODEC_ID_WMV2, 96, 80),
        fixture!("w2_64x48_qlow", AV_CODEC_ID_WMV2, 64, 48),
        fixture!("w2_66x50_q2", AV_CODEC_ID_WMV2, 66, 50),
        fixture!("w2_64x48_loop", AV_CODEC_ID_WMV2, 64, 48),
        fixture!("w2_96x80_loop", AV_CODEC_ID_WMV2, 96, 80),
        // Bit-patched stream (per-frame `mspel` bit set): the encoder never
        // emits MSPEL, but the C decoder handles it and this fixture locks
        // the quarter-pel luma path.
        fixture!("w2_64x48_mspel", AV_CODEC_ID_WMV2, 64, 48),
    ] {
        decode_fixture(&f);
    }
}

fn try_decode(codec: i32, w: i32, h: i32, extra: &[u8], pkts: &[Vec<u8>]) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec);
    par.width = w;
    par.height = h;
    par.extradata = extra.to_vec();
    let mut d: Box<dyn rustmpeg_codec_core::traits::Decoder> = if codec == AV_CODEC_ID_WMV2 {
        Box::new(Wmv2Decoder::new())
    } else {
        Box::new(Msmpeg4Decoder::new(codec))
    };
    if d.open(&par).is_err() {
        return;
    }
    for p in pkts {
        let _ = d.send_packet(Some(&AVPacket::new(p)));
        loop {
            match d.receive_frame() {
                Ok(_) => {}
                Err(_) => break,
            }
        }
    }
    let _ = d.send_packet(None);
    loop {
        match d.receive_frame() {
            Ok(_) => {}
            Err(_) => break,
        }
    }
    d.flush();
}

/// Garbage, truncated and bit-flipped packets must never panic.
#[test]
fn garbage_never_panics() {
    let w2_extra = hex_bytes(include_str!("wmv/w2_64x48_q2_extra.hex"));
    let valid: Vec<Vec<u8>> = include_str!("wmv/w2_64x48_q2_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(hex_bytes)
        .collect();
    let wmv1_valid: Vec<Vec<u8>> = include_str!("wmv/w1_64x48_q2_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(hex_bytes)
        .collect();
    let m2_valid: Vec<Vec<u8>> = include_str!("wmv/m2_64x48_q2_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(hex_bytes)
        .collect();
    let m3_valid: Vec<Vec<u8>> = include_str!("wmv/m3_64x48_q2_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(hex_bytes)
        .collect();

    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut garbage: Vec<Vec<u8>> = Vec::new();
    for len in [
        0usize, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 64, 100, 255, 1000, 4096,
    ] {
        garbage.push((0..len).map(|_| rnd() as u8).collect());
    }
    garbage.push(vec![0u8; 1000]);
    garbage.push(vec![0xFFu8; 1000]);
    for p in valid
        .iter()
        .chain(wmv1_valid.iter())
        .chain(m2_valid.iter())
        .chain(m3_valid.iter())
    {
        for cut in [
            1usize,
            2,
            3,
            5,
            8,
            13,
            21,
            34,
            55,
            89,
            p.len() / 2,
            p.len().saturating_sub(1),
        ] {
            if cut < p.len() {
                garbage.push(p[..cut].to_vec());
            }
        }
        for _ in 0..10 {
            let mut m = p.clone();
            let nflips = 1 + (rnd() % 3) as usize;
            for _ in 0..nflips {
                if m.is_empty() {
                    break;
                }
                let bit = (rnd() as usize) % (m.len() * 8);
                m[bit / 8] ^= 1 << (bit % 8);
            }
            garbage.push(m);
        }
    }

    let codecs = [
        (AV_CODEC_ID_MSMPEG4V1, 64, 48, Vec::new()),
        (AV_CODEC_ID_MSMPEG4V2, 64, 48, Vec::new()),
        (AV_CODEC_ID_MSMPEG4V3, 64, 48, Vec::new()),
        (AV_CODEC_ID_WMV1, 64, 48, Vec::new()),
        (AV_CODEC_ID_WMV2, 64, 48, w2_extra.clone()),
        (AV_CODEC_ID_WMV2, 64, 48, Vec::new()),
        (AV_CODEC_ID_WMV2, 64, 48, vec![0u8; 4]),
        (AV_CODEC_ID_WMV1, 66, 50, Vec::new()),
        (AV_CODEC_ID_WMV2, 66, 50, w2_extra),
    ];
    for (codec, w, h, extra) in codecs {
        try_decode(codec, w, h, &extra, &valid);
        try_decode(codec, w, h, &extra, &garbage);
    }
}

/// WMV2 requires the 4-byte extradata header; short / invalid headers are
/// rejected without panicking.
#[test]
fn wmv2_extradata_validation() {
    for extra in [vec![], vec![0u8; 2], vec![0u8; 4]] {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV2);
        par.width = 64;
        par.height = 48;
        par.extradata = extra;
        let mut d = Wmv2Decoder::new();
        assert!(d.open(&par).is_err());
    }
    // code == 7 is legal in C (slice_height becomes 0).
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV2);
    par.width = 64;
    par.height = 48;
    par.extradata = vec![0xFF; 4];
    let mut d = Wmv2Decoder::new();
    assert!(d.open(&par).is_ok());
}

/// MSMPEG4 v1 has no fixture (no encoder in the system FFmpeg); make sure
/// the decoder at least opens and consumes a full garbage packet without
/// panicking.
#[test]
fn msmpeg4v1_opens_and_survives_garbage() {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSMPEG4V1);
    par.width = 64;
    par.height = 48;
    let mut d = Msmpeg4Decoder::new(AV_CODEC_ID_MSMPEG4V1);
    d.open(&par).unwrap();
    let pkt = AVPacket::new(&[0u8; 512]);
    let _ = d.send_packet(Some(&pkt));
    let _ = d.receive_frame();
    let _ = d.send_packet(None);
    let _ = d.receive_frame();
}
