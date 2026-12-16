//! VC-1 / WMV3 oracle tests.
//!
//! Fixture: SMM0015.rcv from the official FATE suite
//! (https://fate-suite.ffmpeg.org/vc1/SMM0015.rcv, 437157 bytes), WMV3 Main
//! profile, 720x576, progressive, I + P frames, no B frames. The embedded
//! packets are the first two access units; the reference was produced by
//! system FFmpeg 9.1 with `-cpuflags 0 -f rawvideo -pix_fmt yuv420p`.
//! The decoder must reproduce it pixel-exactly (maxdiff 0).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV3};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::vc1::Vc1Decoder;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};

const W: usize = 720;
const H: usize = 576;
const EXTRA: &[u8] = include_bytes!("vc1_smm0015_extra.bin");
const PKTS: &[u8] = include_bytes!("vc1_smm0015_pkts.bin");
const REF: &[u8] = include_bytes!("vc1_smm0015_ref.yuv");

fn split_packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut p = 0;
    while p + 4 <= data.len() {
        let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        out.push(data[p..p + n].to_vec());
        p += n;
    }
    out
}

fn frame_bytes(f: &AVFrame, out: &mut Vec<u8>) {
    for pl in 0..3 {
        let (pw, ph) = if pl == 0 {
            (W, H)
        } else {
            (W.div_ceil(2), H.div_ceil(2))
        };
        let ls = f.linesize[pl] as usize;
        let plane = f.plane(pl);
        for y in 0..ph {
            out.extend_from_slice(&plane[y * ls..y * ls + pw]);
        }
    }
}

fn open_decoder() -> Vc1Decoder {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV3);
    par.width = W as i32;
    par.height = H as i32;
    par.extradata = EXTRA.to_vec();
    let mut d = Vc1Decoder::new();
    d.open(&par).unwrap();
    d
}

#[test]
fn smm0015_wmv3_main_oracle() {
    let pkts = split_packets(PKTS);
    let fsize = W * H * 3 / 2;
    assert_eq!(REF.len() % fsize, 0);
    let nframes = REF.len() / fsize;
    assert_eq!(pkts.len(), nframes);

    let mut d = open_decoder();
    let mut ours: Vec<u8> = Vec::new();
    for pkt in &pkts {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        loop {
            match d.receive_frame() {
                Ok(f) => frame_bytes(&f, &mut ours),
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(e) => panic!("decode error {e}"),
            }
        }
    }
    d.send_packet(None).unwrap();
    loop {
        match d.receive_frame() {
            Ok(f) => frame_bytes(&f, &mut ours),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }

    assert_eq!(ours.len(), REF.len());
    let mut maxdiff = 0i32;
    let mut first = None;
    for i in 0..REF.len() {
        let d = (ours[i] as i32 - REF[i] as i32).abs();
        maxdiff = maxdiff.max(d);
        if d != 0 && first.is_none() {
            first = Some(i);
        }
    }
    println!(
        "vc1 SMM0015 (WMV3 Main, {nframes} frames, {W}x{H}): maxdiff {maxdiff}{}",
        match first {
            Some(i) => format!(" first diff at byte {i}"),
            None => String::new(),
        }
    );
    assert_eq!(maxdiff, 0, "pixel-exact mismatch at {first:?}");
}

#[test]
fn garbage_never_panics() {
    // Arbitrary data must never panic; the decoder either errors or outputs
    // concealed pictures.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV3);
    par.width = 64;
    par.height = 48;
    par.extradata = EXTRA.to_vec();
    let mut d = Vc1Decoder::new();
    d.open(&par).unwrap();
    let garbage = [0xdeu8, 0xad, 0xbe, 0xef, 0x00, 0x00, 0x01, 0x0d, 0xff, 0xff, 0x13, 0x37];
    for chunk in [&garbage[..4], &garbage[4..], &[0u8; 64][..]] {
        let _ = d.send_packet(Some(&AVPacket::new(chunk)));
        loop {
            match d.receive_frame() {
                Ok(_) => {}
                Err(AVERROR_EOF) => break,
                Err(e) if e == AVERROR_EAGAIN => break,
                Err(_) => break,
            }
        }
    }
    let _ = d.send_packet(None);
}
