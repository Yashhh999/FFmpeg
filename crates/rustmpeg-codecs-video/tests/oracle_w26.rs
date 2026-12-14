//! Oracle differentials for R210, CLJR, AVUI, Bitpacked (AVI-based)
//! and FITS (single-image file fed as one packet).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::avui::AvuiDecoder;
use rustmpeg_codecs_video::bitpacked::BitpackedDecoder;
use rustmpeg_codecs_video::cljr::CljrDecoder;
use rustmpeg_codecs_video::fits::FitsDecoder;
use rustmpeg_codecs_video::r210::R210Decoder;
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

fn avi_frames(path: &std::path::Path, codec_id: i32) -> Vec<rustmpeg_util::AVFrame> {
    let data = std::fs::read(path).unwrap();
    let mut demux = AviDemuxer::new();
    let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t");
    let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let par = ctx.streams[0].codecpar.clone();
    let mut dec: Box<dyn rustmpeg_codec_core::traits::Decoder> = match codec_id {
        AV_CODEC_ID_R210 => Box::new(R210Decoder::new(AV_CODEC_ID_R210)),
        AV_CODEC_ID_CLJR => Box::new(CljrDecoder::new()),
        AV_CODEC_ID_AVUI => Box::new(AvuiDecoder::new()),
        _ => Box::new(BitpackedDecoder::new()),
    };
    dec.open(&par).unwrap();
    let mut frames = Vec::new();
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
    frames
}

fn check_avi(name: &str, encoder: &str, in_pix: &str, size: &str, extra: &[&str]) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w26_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    let src = format!("testsrc=size={size}:rate=5:duration=0.6");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", &src])
            .args(["-pix_fmt", in_pix, "-c:v", encoder])
            .args(extra)
            .arg(&avi_path),
        "encode w26",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&avi_path)
            .args(["-f", "rawvideo", "-pix_fmt", in_pix])
            .arg(&raw_path),
        "oracle decode",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let codec_id = match encoder {
        "r210" => AV_CODEC_ID_R210,
        "cljr" => AV_CODEC_ID_CLJR,
        "avui" => AV_CODEC_ID_AVUI,
        _ => AV_CODEC_ID_BITPACKED,
    };
    let frames = avi_frames(&avi_path, codec_id);
    let (w, h): (usize, usize) = size.split_once('x').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap();
    // compare concatenated planes in raw order
    let mut ours: Vec<u8> = Vec::new();
    for f in &frames {
        match encoder {
            "r210" => {
                // GBRP10LE planar: G,B,R planes of u16
                for p in 0..3 {
                    ours.extend_from_slice(&f.plane(p)[..w * h * 2]);
                }
            }
            "cljr" => {
                // YUV411P: Y w*h, U (w/4)*h, V (w/4)*h
                ours.extend_from_slice(&f.plane(0)[..w * h]);
                ours.extend_from_slice(&f.plane(1)[..(w / 4) * h]);
                ours.extend_from_slice(&f.plane(2)[..(w / 4) * h]);
            }
            "avui" => {
                // YUVA422P: Y w*h, U (w/2)*h, V (w/2)*h, A w*h
                ours.extend_from_slice(&f.plane(0)[..w * h]);
                ours.extend_from_slice(&f.plane(1)[..(w / 2) * h]);
                ours.extend_from_slice(&f.plane(2)[..(w / 2) * h]);
                ours.extend_from_slice(&f.plane(3)[..w * h]);
            }
            _ => {
                ours.extend_from_slice(&f.plane(0)[..w * h * 2]);
            }
        }
    }
    assert_eq!(ours.len(), raw.len(), "{name}: size (ours {} raw {}) frames {}", ours.len(), raw.len(), frames.len());
    assert_eq!(ours, raw, "{name} planes mismatch");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r210_gbrp10() {
    check_avi("r210", "r210", "gbrp10le", "64x48", &[]);
}

#[test]
fn cljr_yuv411() {
    check_avi("cljr", "cljr", "yuv411p", "64x48", &[]);
}

#[test]
fn avui_yuva422() {
    // Upstream stores AVUI in MOV (AVI muxer writes no fourcc); the
    // packet payload is identical, so demux the AVI for packets and
    // take the APRG extradata atom from the MOV (as mov demuxer would).
    let dir = std::env::temp_dir().join(format!("rustmpeg_w26_avui_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let mov_path = dir.join("in.mov");
    let raw_path = dir.join("ref.raw");
    for (out, extra) in [(&avi_path, vec!["-f", "avi"]), (&mov_path, vec!["-f", "mov"])] {
        run_ok(
            Command::new(system_ffmpeg())
                .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=720x576:rate=5:duration=0.6"])
                .args(["-pix_fmt", "yuva422p", "-c:v", "avui", "-strict", "-2"])
                .args(&extra)
                .arg(out),
            "encode avui",
        );
    }
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&mov_path)
            .args(["-f", "rawvideo", "-pix_fmt", "yuva422p"])
            .arg(&raw_path),
        "oracle decode avui",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    // extradata: APRG atom (size+type+payload) from MOV stsd
    let mov = std::fs::read(&mov_path).unwrap();
    let pos = mov.windows(12).position(|w| w == b"APRGAPRG0001").expect("APRG atom");
    let atom_start = pos - 4; // size field precedes the 'APRG' type
    let atom_size = u32::from_be_bytes(mov[atom_start..atom_start + 4].try_into().unwrap()) as usize;
    let extradata = mov[atom_start..atom_start + atom_size].to_vec();
    // packets from AVI via our demuxer (codec-agnostic delivery)
    let data = std::fs::read(&avi_path).unwrap();
    let mut demux = AviDemuxer::new();
    let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t");
    let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVUI);
    par.width = 720;
    par.height = 576;
    par.bits_per_coded_sample = 32;
    par.extradata = extradata;
    let mut dec = AvuiDecoder::new();
    dec.open(&par).unwrap();
    let mut frames: Vec<rustmpeg_util::AVFrame> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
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
    let (w, h) = (720usize, 576usize);
    let frame_bytes = w * h + 2 * (w / 2) * h + w * h;
    assert_eq!(raw.len(), frames.len() * frame_bytes, "avui frame count");
    for (fi, f) in frames.iter().enumerate() {
        let off = fi * frame_bytes;
        assert_eq!(&f.plane(0)[..w * h], &raw[off..off + w * h], "avui frame {fi} Y");
        assert_eq!(&f.plane(1)[..(w / 2) * h], &raw[off + w * h..off + w * h + (w / 2) * h], "avui frame {fi} U");
        assert_eq!(&f.plane(2)[..(w / 2) * h], &raw[off + w * h + (w / 2) * h..off + w * h + 2 * (w / 2) * h], "avui frame {fi} V");
        assert_eq!(&f.plane(3)[..w * h], &raw[off + w * h + 2 * (w / 2) * h..off + frame_bytes], "avui frame {fi} A");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bitpacked_uyvy() {
    // Encoder only emits yuv422p10 mode; bitpacked is lossless, so the
    // decoder output must equal the encoder INPUT planes. Encode the
    // source pattern to rawvideo as reference, and to AVI (packet
    // payload via our demuxer) with a manual UYVY/20bpp par.
    let dir = std::env::temp_dir().join(format!("rustmpeg_w26_bp_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", "yuv422p10le", "-f", "rawvideo"])
            .arg(&raw_path),
        "encode source raw",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", "yuv422p10le", "-c:v", "bitpacked"])
            .arg(&avi_path),
        "encode bitpacked",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let data = std::fs::read(&avi_path).unwrap();
    let mut demux = AviDemuxer::new();
    let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t");
    let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BITPACKED);
    par.width = 64;
    par.height = 48;
    par.codec_tag = u32::from_le_bytes(*b"UYVY");
    par.format = rustmpeg_util::AV_PIX_FMT_YUV422P10LE;
    par.bits_per_coded_sample = 20;
    let mut dec = BitpackedDecoder::new();
    dec.open(&par).unwrap();
    let mut frames: Vec<rustmpeg_util::AVFrame> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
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
    let (w, h) = (64usize, 48usize);
    let frame_bytes = w * h * 2 + 2 * (w / 2) * h * 2;
    assert_eq!(raw.len(), frames.len() * frame_bytes, "bitpacked frame count");
    for (fi, f) in frames.iter().enumerate() {
        let off = fi * frame_bytes;
        assert_eq!(&f.plane(0)[..w * h * 2], &raw[off..off + w * h * 2], "bitpacked frame {fi} Y");
        assert_eq!(&f.plane(1)[..(w / 2) * h * 2], &raw[off + w * h * 2..off + w * h * 2 + (w / 2) * h * 2], "bitpacked frame {fi} U");
        assert_eq!(&f.plane(2)[..(w / 2) * h * 2], &raw[off + w * h * 2 + (w / 2) * h * 2..off + frame_bytes], "bitpacked frame {fi} V");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fits_gray() {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w26_fits_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img_path = dir.join("in.fits");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=1:duration=1"])
            .args(["-frames:v", "1", "-c:v", "fits", "-pix_fmt", "gray"])
            .arg(&img_path),
        "encode fits",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&img_path)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray"])
            .arg(&raw_path),
        "oracle decode fits",
    );
    let raw = std::fs::read(&raw_path).unwrap();
    let data = std::fs::read(&img_path).unwrap();
    // Upstream FITS demuxer strips the first 80-byte header card
    // (SIMPLE) from the packet; emulate that.
    let data = &data[80..];
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_FITS);
    let mut dec = FitsDecoder::new();
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(data);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..raw.len()], &raw[..], "fits gray mismatch");
    let _ = std::fs::remove_dir_all(&dir);
}
