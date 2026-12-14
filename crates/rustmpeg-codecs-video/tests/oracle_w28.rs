//! Wave-28 batch tests:
//! - ASV1/ASV2: oracle encoders (AVI), bit-exact planes.
//! - JV/GEM/Pictor/RoQ/MDEC/LEAD: synthetic hand-built packets
//!   (no oracle encoders for these), expectations computed in-test.

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::asv::AsvDecoder;
use rustmpeg_codecs_video::gem::GemDecoder;
use rustmpeg_codecs_video::jv::JvDecoder;
use rustmpeg_codecs_video::lead::LeadDecoder;
use rustmpeg_codecs_video::mdec::MdecDecoder;
use rustmpeg_codecs_video::pictor::PictorDecoder;
use rustmpeg_codecs_video::roq::RoqDecoder;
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

fn avi_test(name: &str, encoder: &str, codec_id: i32) {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w28_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", "yuv420p", "-c:v", encoder])
            .arg(&avi_path),
        "encode asv",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&avi_path)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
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
    let mut dec: Box<dyn rustmpeg_codec_core::traits::Decoder> =
        Box::new(AsvDecoder::new(codec_id));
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
        ours.extend_from_slice(&f.plane(0));
        ours.extend_from_slice(&f.plane(1));
        ours.extend_from_slice(&f.plane(2));
    }
    assert_eq!(ours.len(), raw.len(), "{name} size ours={} raw={}", ours.len(), raw.len());
    assert_eq!(ours, raw, "{name} planes mismatch");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn asv1_avi() {
    avi_test("asv1", "asv1", AV_CODEC_ID_ASV1);
}

#[test]
fn asv2_avi() {
    avi_test("asv2", "asv2", AV_CODEC_ID_ASV2);
}

#[test]
fn jv_synthetic() {
    // 8x8, one 8x8 block: mode1 fill 0xAB; palette follows (3 bytes/pal
    // repeated) — build packet: video_size LE32, type(1), bits, palette.
    let mut pb = PutBitContext::new();
    pb.put_bits(2, 1); // mode 1
    pb.put_bits(8, 0xAB);
    pb.flush_put_bits();
    let bits = pb.output().to_vec();
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&(bits.len() as u32).to_le_bytes());
    pkt.push(1); // video_type=1
    pkt.extend_from_slice(&bits);
    // palette: 256 entries RGB (i, i, i) scaled by decoder formula
    for i in 0..256u32 {
        let pal = (i << 16) | (i << 8) | i;
        pkt.extend_from_slice(&pal.to_be_bytes()[1..]);
    }
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JV);
    par.width = 8;
    par.height = 8;
    let mut dec = JvDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert!(frame.plane(0).iter().all(|&v| v == 0xAB), "jv fill");
    // palette check: entry 0x10 -> pal=0x101010 -> 0xFF001010 | ((0x101010<<2)>>6 & 0x30303)
    let exp: u32 = 0xFF00_0000 | (0x101010u32 << 2) | ((0x101010u32 << 2) >> 6 & 0x0303_03);
    let got = u32::from_le_bytes(frame.plane(1)[0x10 * 4..0x10 * 4 + 4].try_into().unwrap());
    assert_eq!(got, exp, "jv palette");
}

#[test]
fn gem_synthetic() {
    // header_size=8 (words): planes=1, pattern=0, sar 1/1, w=64,h=2
    // (row_width=8 bytes). data at offset 16: copy 8 bytes 0xFF (row0
    // all ones), then run-8 of 0x00 (row1 zeros). PAL8 1-plane.
    let mut pkt: Vec<u8> = vec![0x47, 0x47]; // magic-ish first 2 ignored
    let be16s = [8u16, 1, 0, 1, 1, 64, 2];
    for v in be16s {
        pkt.extend_from_slice(&v.to_be_bytes());
    }
    pkt.extend_from_slice(&[0x80, 8]);
    pkt.extend_from_slice(&[0xFF; 8]);
    pkt.extend_from_slice(&[0x08]);
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_GEM);
    let mut dec = GemDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    let plane = frame.plane(0);
    assert!(plane[..64].iter().all(|&v| v == 1), "gem row0 {:x?}", &plane[..16]);
    assert!(plane[64..128].iter().all(|&v| v == 0), "gem row1 {:x?}", &plane[64..72]);
}

#[test]
fn pictor_synthetic_raw() {
    // 4x2, bpp=1 (bits_per_plane high nibble 0 -> nb_planes=1, bits=1),
    // raw mode flag 0: header(11) + etype/esize (bpp1 forces parse)
    // + le16 0 + raw rows bottom-up (2 rows of 4 bytes packed by planes:
    // width bytes per row for nb_planes=1? raw copy uses width bytes/row)
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&0x1234u16.to_le_bytes());
    pkt.extend_from_slice(&4u16.to_le_bytes());
    pkt.extend_from_slice(&2u16.to_le_bytes());
    pkt.extend_from_slice(&[0, 0, 0, 0]);
    pkt.push(0x01); // bits_per_plane=1, nb_planes=1
    // bpp==1 -> skip 2, then etype/esize
    pkt.extend_from_slice(&[0, 0]);
    pkt.extend_from_slice(&0u16.to_le_bytes()); // etype 0
    pkt.extend_from_slice(&0u16.to_le_bytes()); // esize 0
    pkt.extend_from_slice(&0u16.to_le_bytes()); // raw flag (consumed by check)
    // rows bottom-up: row1 then row0 (plane bytes are palette indices
    // after planar merge; for 1bpp 1 plane, raw bytes are the plane row)
    pkt.extend_from_slice(&[11, 12, 13, 14]);
    pkt.extend_from_slice(&[21, 22, 23, 24]);
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PICTOR);
    let mut dec = PictorDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..8], &[21, 22, 23, 24, 11, 12, 13, 14], "pictor raw");
}

#[test]
fn roq_synthetic() {
    // 16x16, codebook with 1 cell, VQ chunk with one SLD block.
    // codebook chunk: id=0x1002 size=6 arg=0x0100 -> nv1=1, nv2: (arg&0xff)=0
    // and nv1*6=6 < size? size=6 -> 6<6 false -> nv2=0.
    // cell: y=[10,20,30,40], u=100, v=200.
    // VQ chunk: id=0x1011 size=N arg=0.
    // payload: vqflg LE16: one SLD (2) at top bits: bits: pos7=2 -> value 2<<14=0x8000.
    // then qcell index byte 0 (cb4x4[0] all zero -> cb2x2[0]).
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&0x1002u16.to_le_bytes());
    pkt.extend_from_slice(&6u32.to_le_bytes());
    pkt.extend_from_slice(&0x0100u16.to_le_bytes());
    pkt.extend_from_slice(&[10, 20, 30, 40, 100, 200]);
    let mut vq: Vec<u8> = Vec::new();
    vq.extend_from_slice(&0x8000u16.to_le_bytes()); // vqflg LE: pos7=2 (SLD)
    vq.push(0); // qcell 0
    // remaining blocks in 16x16: MOT (0) repeated 3 more times via vqflg bits 0
    pkt.extend_from_slice(&0x1011u16.to_le_bytes());
    pkt.extend_from_slice(&(vq.len() as u32).to_le_bytes());
    pkt.extend_from_slice(&0u16.to_le_bytes());
    pkt.extend_from_slice(&vq);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_ROQ);
    par.width = 16;
    par.height = 16;
    let mut dec = RoqDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    // first 8x8 block filled via SLD from cb4x4[0]=cb2x2[0] four times
    assert_eq!(frame.plane(0)[0], 10);
    assert_eq!(frame.plane(0)[1], 10);
    assert_eq!(frame.plane(0)[2], 20);
    assert_eq!(frame.plane(0)[2 * 16], 30);
    assert_eq!(frame.plane(0)[6 * 16], 30);
    assert_eq!(frame.plane(1)[0], 100);
    assert_eq!(frame.plane(2)[0], 200);
}

#[test]
fn mdec_synthetic_version1() {
    // version<=2 path: DC = 2*sbits10+1024; block0 only DC=1024 (sbits 0)
    // -> flat 128 luma. AC: EOB code (0,2bits). Packet: bswap16 applied by
    // decoder, so build in decoder-space then swap pairs here.
    let mut pb = PutBitContext::new();
    pb.put_bits(32, 0x0000_0038); // preamble skipped
    pb.put_bits(16, 16); // qscale
    pb.put_bits(16, 1); // version 1
    // one MB (16x16): blocks order 5,4,0,1,2,3 (+1 spare block so the
    // final EOB is not truncated by flush padding)
    for _ in 0..7 {
        pb.put_bits(10, 0); // sbits10 = 0 -> DC 1024
        pb.put_bits(2, 2); // EOB (MPEG-1: code '10', 2 bits)
    }
    pb.flush_put_bits();
    let mut dec_space = pb.output().to_vec();
    // decoder bswaps 16-bit words: store swapped
    for c in dec_space.chunks_exact_mut(2) {
        c.swap(0, 1);
    }
    while dec_space.len() % 2 != 0 {
        dec_space.push(0);
    }
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MDEC);
    par.width = 16;
    par.height = 16;
    let mut dec = MdecDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&dec_space))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert!(frame.plane(0).iter().all(|&v| v == 128), "mdec flat: {:x?}", &frame.plane(0)[..16]);
}

#[test]
fn lead_synthetic() {
    // format 0x2000 (444), q=50. Each block: DC size code for diff 0:
    // luma_dc_len[0]=2 code: canonical first code len2 = '00'? diff=0 needs
    // no extra bits; AC EOB: luma AC val 0 -> symbol 0 with len from
    // ff_mjpeg_val_ac_luminance ordering: LUMA_AC_LEN[3]=4 (symbol 0 is
    // index 3 in val array). Canonical codes via init_from_lengths input
    // order... build bits with our own VlcTable code_of to be exact.
    use rustmpeg_bitstream::vlc::VlcTable;
    let luma_dc = VlcTable::init_from_lengths(
        9,
        &[2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9],
        None,
        0,
    )
    .unwrap();
    let (dc0_code, dc0_len) = luma_dc.code_of(0).unwrap();
    let luma_ac = VlcTable::init_from_lengths(
        10,
        &[2, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
        Some(&rustmpeg_codecs_video::jpeg_tables::AC_LUM_VAL.iter().map(|&v| v as i32).collect::<Vec<_>>()),
        0,
    )
    .unwrap();
    let (eob_code, eob_len) = luma_ac.code_of(0).unwrap();
    let mut pb = PutBitContext::new();
    // 8x8 image, 444: 3 blocks (Y,U,V) all DC-only flat
    for _ in 0..3 {
        pb.put_bits(dc0_len, dc0_code as u64);
        pb.put_bits(eob_len, eob_code as u64);
    }
    pb.flush_put_bits();
    let raw_bits = pb.output().to_vec();
    // packet: 8-byte header + XOR-escaped stream (xor 0x80; decoder drops
    // 00-after-FF). Our bits have few bytes; escape: byte^0x80, and if
    // result 0xFF followed by 0x00-after-xor, insert nothing special:
    // decoder logic: src=byte^0x80 stored; if src==0xFF and next^0x80==0
    // skip next. To avoid accidental skips, ensure no 0xFF,0x80 pair:
    let mut body: Vec<u8> = raw_bits.iter().map(|&b| b ^ 0x80).collect();
    let mut pkt: Vec<u8> = vec![0, 0, 0, 0];
    pkt.extend_from_slice(&0x2000u16.to_le_bytes());
    pkt.extend_from_slice(&50u16.to_le_bytes());
    pkt.append(&mut body);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_LEAD);
    par.width = 8;
    par.height = 8;
    par.extradata = vec![0u8; 20];
    let mut dec = LeadDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert!(frame.plane(0).iter().all(|&v| v == 128), "lead flat Y: {:x?}", &frame.plane(0)[..16]);
}
