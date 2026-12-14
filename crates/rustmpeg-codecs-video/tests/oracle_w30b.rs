//! Wave-30 batch tests (part 2): synthetic packets for
//! CDG, RL2, ULTI, YOP, DFA, AVS, NUV + ZMBV oracle AVI.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::avs::AvsDecoder;
use rustmpeg_codecs_video::cdg::CdgDecoder;
use rustmpeg_codecs_video::dfa::DfaDecoder;
use rustmpeg_codecs_video::nuv::NuvDecoder;
use rustmpeg_codecs_video::rl2::Rl2Decoder;
use rustmpeg_codecs_video::ulti::UltiDecoder;
use rustmpeg_codecs_video::yop::YopDecoder;
use rustmpeg_codecs_video::zmbv::ZmbvDecoder;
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

fn par(codec: i32, w: i32, h: i32, bits: i32, extra: &[u8]) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec);
    p.width = w;
    p.height = h;
    p.bits_per_coded_sample = bits;
    p.extradata = extra.to_vec();
    p
}

#[test]
fn zmbv_avi() {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w30_zmbv_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", "rgb24", "-c:v", "zmbv"])
            .arg(&avi_path),
        "encode zmbv",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&avi_path)
            .args(["-f", "rawvideo", "-pix_fmt", "bgr0"])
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
    let mut dec = ZmbvDecoder::new();
    dec.open(&par).unwrap();
    let mut ours: Vec<u8> = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.stream_index != 0 {
                    continue;
                }
                dec.send_packet(Some(&p)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => ours.extend_from_slice(f.plane(0)),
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
            Ok(f) => ours.extend_from_slice(f.plane(0)),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("flush error {e}"),
        }
    }
    assert_eq!(ours.len(), raw.len(), "zmbv size ours={} raw={}", ours.len(), raw.len());
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!("zmbv mismatch first_diff={} ours={:?} expect={:?}", fd, &ours[fd.saturating_sub(4)..(fd + 8).min(ours.len())], &raw[fd.saturating_sub(4)..(fd + 8).min(raw.len())]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cdg_synthetic() {
    // MEMORY_PRESET fill color 5 (data[1]&0xF==0), then TILE_BLOCK
    let mut pkt1 = vec![0x09, 1, 0, 0];
    pkt1.extend_from_slice(&[5, 0]);
    pkt1.resize(24, 0);
    let mut pkt2 = vec![0x09, 6, 0, 0];
    // tile: fg=data0&0xF=2, bg=data1&0xF=1, row=0,col=0, bits all 1 -> fg
    pkt2.extend_from_slice(&[2, 1, 0, 0]);
    pkt2.extend_from_slice(&[0xFF; 12]);
    pkt2.resize(24, 0);
    let mut dec = CdgDecoder::new();
    dec.open(&par(AV_CODEC_ID_CDGRAPHICS, 300, 216, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt1))).unwrap();
    let f1 = dec.receive_frame().unwrap();
    assert!(f1.plane(0).iter().all(|&v| v == 5));
    dec.send_packet(Some(&AVPacket::new(&pkt2))).unwrap();
    let f2 = dec.receive_frame().unwrap();
    // tile bits all 1 -> color = data[1]&0xF = 1; outside tile stays preset 5
    assert_eq!(f2.plane(0)[0], 1);
    assert_eq!(f2.plane(0)[6], 5);
}

#[test]
fn rl2_synthetic() {
    // extradata: video_base=0, clr=0, palette 768B zero; no back frame.
    // packet: run fill: 0x85 0x04?? val>=0x80: len byte next: [0x85,4] -> val=5 len4;
    // then literal run: 0x03 (val<0x80 len1) repeated... build: fill 320*200 via
    // runs of 255: [0x8A,255] val=10 len255, repeat; final partial.
    let mut extra = vec![0u8; 6 + 768];
    let mut dec = Rl2Decoder::new();
    dec.open(&par(AV_CODEC_ID_RL2, 320, 200, 8, &extra)).unwrap();
    let mut pkt: Vec<u8> = Vec::new();
    let total = 320 * 200;
    let mut left = total;
    while left >= 255 {
        pkt.extend_from_slice(&[0x8A, 255]);
        left -= 255;
    }
    if left > 0 {
        pkt.extend_from_slice(&[0x80 | 9, left as u8]);
    }
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert!(f.plane(0)[..255].iter().all(|&v| v == 10));
    assert!(f.plane(0).iter().skip(255).take(4).all(|&v| v == 10));
}

#[test]
fn ulti_synthetic() {
    // 8x8 one block: idx byte: code bits for subblocks: use 0x73 end after
    // one block with code3 modifier pattern. Simpler: modifier=1 (0x70,1),
    // block idx=0x0F<<2? codes: sub0 code3 (bits7-6=3) -> idx=0b11000000=0xC0.
    // chroma byte follows (idx!=0, cf=0): 0x12. modifier path code3:
    // 4 BE24 (16 luma 6-bit). Set all luma=32 -> gray Y=180ish.
    let mut pkt: Vec<u8> = vec![0x70, 1, 0xC0, 0x12];
    // 4 groups of BE24 packing four 6-bit values of 32: 32<<18|32<<12|32<<6|32
    let g: u32 = (32 << 18) | (32 << 12) | (32 << 6) | 32;
    for _ in 0..4 {
        pkt.extend_from_slice(&g.to_be_bytes()[1..]);
    }
    pkt.push(0x73);
    let mut dec = UltiDecoder::new();
    dec.open(&par(AV_CODEC_ID_ULTI, 8, 8, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    // lumas[32] = 0x7F
    assert_eq!(f.plane(0)[0], 0x7F);
    assert_eq!(f.plane(0)[4 * 8], 0); // subblock 2 skipped (code 0)
    // chroma planes 2x2 all set from chroma 0x12: cr=chromas[1], cb=chromas[2]
    assert_eq!(f.plane(1)[0], 0x67);
    assert_eq!(f.plane(2)[0], 0x6D);
}

#[test]
fn yop_synthetic() {
    // extradata: num_colors=2, first=[0,2]; packet: odd=0, 3 pad bytes?
    // header: data[0]=odd flag, then palette at srcptr=data+4.
    // paint tag0 for first block: nibble 0 -> paint_lut[0]=[1,2,3,4]
    let mut extra = vec![2u8, 0, 2];
    let mut pkt: Vec<u8> = vec![0, 0, 0, 0];
    pkt.extend_from_slice(&[255, 0, 0, 0, 255, 0]); // 2 palette entries (RGB bytes)
    // nibble stream: tag byte 0x00 (two tag0 nibbles), then paint bytes:
    // block0 paint bytes [10,20,30,40], block1 [50,60,70,80], rest tag0...
    pkt.push(0x00);
    pkt.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
    // remaining blocks (2x2 image=1 block only for 2x2) done
    let mut dec = YopDecoder::new();
    dec.open(&par(AV_CODEC_ID_YOP, 2, 2, 8, &extra)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(&f.plane(0)[..4], &[10, 20, 30, 40]);
    let _ = &mut extra;
}

#[test]
fn dfa_synthetic() {
    // chunk: skip4, size LE32, type LE32=8 (BLCK) after palette chunk type1
    let mut pkt: Vec<u8> = Vec::new();
    // palette chunk type=1 size=768
    pkt.extend_from_slice(&[0, 0, 0, 0]);
    pkt.extend_from_slice(&768u32.to_le_bytes());
    pkt.extend_from_slice(&1u32.to_le_bytes());
    for i in 0..256u32 {
        pkt.extend_from_slice(&[i as u8, 0, 255]);
    }
    // BLCK chunk type=8 size=0
    pkt.extend_from_slice(&[0, 0, 0, 0]);
    pkt.extend_from_slice(&0u32.to_le_bytes());
    pkt.extend_from_slice(&8u32.to_le_bytes());
    // COPY chunk type=2: raw 8x8 pixels
    let raw: Vec<u8> = (0..64u32).map(|i| (i % 251) as u8).collect();
    pkt.extend_from_slice(&[0, 0, 0, 0]);
    pkt.extend_from_slice(&((raw.len() as u32)).to_le_bytes());
    pkt.extend_from_slice(&2u32.to_le_bytes());
    pkt.extend_from_slice(&raw);
    let mut dec = DfaDecoder::new();
    dec.open(&par(AV_CODEC_ID_DFA, 8, 8, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(&f.plane(0)[..64], &raw[..]);
}

#[test]
fn avs_synthetic() {
    // I-frame: header [subtype0, type1, 0,0], table 256*9 bytes zero except
    // entry0 = gradient 0..8, then indices: 318/3=106 cols * 66 rows bytes all 0
    let mut pkt: Vec<u8> = vec![0, 1, 0, 0];
    let mut table = vec![0u8; 256 * 9];
    for i in 0..9 {
        table[i] = (i * 10) as u8;
    }
    pkt.extend_from_slice(&table);
    pkt.extend(vec![0u8; 106 * 66]);
    let mut dec = AvsDecoder::new();
    dec.open(&par(AV_CODEC_ID_AVS, 318, 198, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    // every 3x3 block is entry 0 = [0,10,20 / 30,40,50 / 60,70,80]
    assert_eq!(&f.plane(0)[..9], &[0, 10, 20, 0, 10, 20, 0, 10, 20]);
    assert_eq!(&f.plane(0)[318..321], &[30, 40, 50]);
}

#[test]
fn nuv_synthetic() {
    // 'N' black frame: header 12 bytes: 'V','N',...
    let mut pkt: Vec<u8> = vec![b'V', b'N', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut dec = NuvDecoder::new();
    let mut p = par(AV_CODEC_ID_NUV, 16, 16, 8, &[]);
    let _ = &mut p;
    dec.open(&p).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert!(f.plane(0).iter().all(|&v| v == 0));
    assert!(f.plane(1).iter().all(|&v| v == 128));
    let _ = &mut pkt;
}
