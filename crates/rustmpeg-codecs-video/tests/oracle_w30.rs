//! Wave-30 batch tests (part 1): RPZA/V210 oracle AVI; synthetic
//! TMV/PTX/AURA2/BFI packets.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::aura2::Aura2Decoder;
use rustmpeg_codecs_video::bfi::BfiDecoder;
use rustmpeg_codecs_video::ptx::PtxDecoder;
use rustmpeg_codecs_video::rpza::RpzaDecoder;
use rustmpeg_codecs_video::tmv::TmvDecoder;
use rustmpeg_codecs_video::v210::V210Decoder;
use rustmpeg_format_core::context::InputFormat as _;
use rustmpeg_formats_avi::AviDemuxer;
use rustmpeg_util::{AVPacket, AVERROR_EOF};
use std::process::Command;

fn system_ffmpeg() -> std::ffi::OsString {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return p;
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        let in_target = c.components().any(|x| x.as_os_str() == "target");
        if !in_target && c.is_file() {
            return c.into_os_string();
        }
    }
    panic!("system ffmpeg not found on PATH");
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(out.status.success(), "{what}: {}", String::from_utf8_lossy(&out.stderr));
}

fn avi_oracle(name: &str, encoder: &str, in_pix: &str, out_pix: &str, mk: fn() -> Box<dyn rustmpeg_codec_core::traits::Decoder>) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w30_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", in_pix, "-c:v", encoder])
            .arg(&avi_path),
        "encode w30",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&avi_path)
            .args(["-f", "rawvideo", "-pix_fmt", out_pix])
            .arg(&raw_path),
        "oracle decode",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let data = std::fs::read(&avi_path).unwrap();
    let mut demux = AviDemuxer::new();
    let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t");
    let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();
    let mut dec = mk();
    dec.open(&par).unwrap();
    let mut frames: Vec<rustmpeg_util::AVFrame> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.stream_index != 0 {
                    continue;
                }
                dec.send_packet(Some(&p)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => frames.push(f),
                        Err(e) if e == AVERROR_EAGAIN => break,
                        Err(e) => panic!("decode error {e}"),
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }
    let mut ours: Vec<u8> = Vec::new();
    for f in &frames {
        if f.format == rustmpeg_util::AV_PIX_FMT_RGB555 {
            ours.extend_from_slice(f.plane(0));
        } else {
            ours.extend_from_slice(f.plane(0));
            ours.extend_from_slice(f.plane(1));
            ours.extend_from_slice(f.plane(2));
        }
    }
    assert_eq!(ours.len(), raw.len(), "{name} size ours={} raw={}", ours.len(), raw.len());
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!("{name} mismatch first_diff={} ours={:?} expect={:?}", fd, &ours[fd.saturating_sub(4)..(fd + 8).min(ours.len())], &raw[fd.saturating_sub(4)..(fd + 8).min(raw.len())]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rpza_avi() {
    avi_oracle("rpza", "rpza", "rgb555le", "rgb555le", || Box::new(RpzaDecoder::new()));
}

#[test]
fn v210_avi() {
    avi_oracle("v210", "v210", "yuv422p10le", "yuv422p10le", || Box::new(V210Decoder::new()));
}

fn par(codec: i32, w: i32, h: i32, bits: i32, extra: &[u8]) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec);
    p.width = w;
    p.height = h;
    p.bits_per_coded_sample = bits;
    p.extradata = extra.to_vec();
    p
}

#[test]
fn tmv_synthetic() {
    // 8x8 one char cell: char 65 ('A'), attr fg=1 bg=0
    let pkt: Vec<u8> = vec![65, 0x01];
    let mut dec = TmvDecoder::new();
    dec.open(&par(AV_CODEC_ID_TMV, 8, 8, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    // font row0 of 'A' (0x41): from CGA font = 0x18? assert via plane values in {0,1} and at least one fg
    assert!(frame.plane(0).iter().all(|&v| v <= 1));
    assert!(frame.plane(0).iter().any(|&v| v == 1));
}

#[test]
fn ptx_synthetic() {
    let mut pkt: Vec<u8> = vec![0u8; 44];
    pkt[0..2].copy_from_slice(&0x2Cu16.to_le_bytes());
    pkt[8..10].copy_from_slice(&4u16.to_le_bytes());
    pkt[10..12].copy_from_slice(&2u16.to_le_bytes());
    pkt[12..14].copy_from_slice(&16u16.to_le_bytes());
    for i in 0..16u8 {
        pkt.push(i * 7);
    }
    let mut dec = PtxDecoder::new();
    dec.open(&par(AV_CODEC_ID_PTX, 4, 2, 16, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..16], &(0..16u8).map(|i| i * 7).collect::<Vec<_>>()[..]);
}

#[test]
fn aura2_synthetic() {
    // 4x1: delta table identity-ish: table[i]=i as i8 (16 bytes at buf+16)
    // packet: 48 header bytes (tables) + data: per row 2 + 2*(w/2-1) bytes
    // w=4,h=1: bytes: [U|Y0 hi][V|Y1 delta] [U delta|Y2 delta][V delta|Y3 delta]
    let mut pkt = vec![0u8; 48 + 4];
    for i in 0..16 {
        pkt[16 + i] = i as u8;
    }
    pkt[48] = 0x12; // U0=0x10, Y0=0x20 (<<4 &0xFF=0x20? val=0x12 -> Y0=val<<4=0x20)
    pkt[49] = 0x23; // V0=0x20, Y1=Y0+delta[3]=0x23
    pkt[50] = 0x45; // U1=U0+delta[4]=0x14, Y2=Y1+delta[5]=0x28
    pkt[51] = 0x67; // V1=V0+delta[6]=0x26, Y3=Y2+delta[7]=0x2F
    let mut dec = Aura2Decoder::new();
    dec.open(&par(AV_CODEC_ID_AURA2, 4, 1, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..4], &[0x20, 0x23, 0x28, 0x2F]);
    assert_eq!(&frame.plane(1)[..2], &[0x10, 0x14]);
    assert_eq!(&frame.plane(2)[..2], &[0x20, 0x26]);
}

#[test]
fn bfi_synthetic() {
    // 4x2: header skip4; fill chain code3: byte 0xC1 (code3,len1) -> 2px c1,c2;
    // normal chain code0 len2: 0x02 + 2 bytes; skip chain code2 len2: 0x82;
    // fill again 0xC1.
    let mut pkt: Vec<u8> = vec![0, 0, 0, 0];
    pkt.extend_from_slice(&[0xC1, 9, 8, 0x02, 5, 6, 0x82, 0xC1, 3, 4]);
    let mut dec = BfiDecoder::new();
    dec.open(&par(AV_CODEC_ID_BFI, 4, 2, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..8], &[9, 8, 5, 6, 0, 0, 3, 4]);
}
