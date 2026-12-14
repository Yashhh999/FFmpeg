//! Wave-29 batch tests: Cinepak oracle (encoder exists) + synthetic
//! packets for 8BPS, CDXL, ANM, FLIC, LOCO, C93, DXA, Escape124.

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::anm::AnmDecoder;
use rustmpeg_codecs_video::c93::C93Decoder;
use rustmpeg_codecs_video::cdxl::CdxlDecoder;
use rustmpeg_codecs_video::cinepak::CinepakDecoder;
use rustmpeg_codecs_video::dxa::DxaDecoder;
use rustmpeg_codecs_video::eightbps::EightBpsDecoder;
use rustmpeg_codecs_video::escape124::Escape124Decoder;
use rustmpeg_codecs_video::flic::FlicDecoder;
use rustmpeg_codecs_video::loco::LocoDecoder;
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

#[test]
fn cinepak_avi() {
    let dir = std::env::temp_dir().join(format!("rustmpeg_w29_cine_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avi_path = dir.join("in.avi");
    let raw_path = dir.join("ref.raw");
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6"])
            .args(["-pix_fmt", "rgb24", "-c:v", "cinepak"])
            .arg(&avi_path),
        "encode cinepak",
    );
    run_ok(
        Command::new(system_ffmpeg())
            .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&avi_path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24"])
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
    let mut dec = CinepakDecoder::new();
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
    }
    assert_eq!(ours.len(), raw.len(), "cinepak size ours={} raw={}", ours.len(), raw.len());
    if ours != raw {
        let fd = ours.iter().zip(raw.iter()).position(|(a, b)| a != b).unwrap();
        panic!(
            "cinepak mismatch first_diff={} (px={},byte={}) ours={:?} expect={:?}",
            fd,
            fd / 3,
            fd % 3,
            &ours[fd.saturating_sub(6)..(fd + 12).min(ours.len())],
            &raw[fd.saturating_sub(6)..(fd + 12).min(raw.len())]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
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
fn eightbps_synthetic() {
    // 4x2, 8bpp: header line-lengths (2 planes? no: 1 plane) -> 2*h bytes
    // lengths then PackBits rows. Row0: literal 4 bytes [1,2,3,4]:
    // count=3 (=>4 literals), dlen covers count+1.
    // Row lengths BE16 each = 5 (1 count + 4 data) and 3 (run: count 257-254=3? run of 3: byte 254 -> 257-254=3, then value)
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&5u16.to_be_bytes());
    pkt.extend_from_slice(&2u16.to_be_bytes());
    pkt.extend_from_slice(&[3, 1, 2, 3, 4]); // row0 literals
    pkt.extend_from_slice(&[254, 77]); // row1: run of 3 x 77
    let mut dec = EightBpsDecoder::new();
    dec.open(&par(AV_CODEC_ID_8BPS, 4, 2, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..8], &[1, 2, 3, 4, 77, 77, 77, 0]);
}

#[test]
fn cdxl_synthetic() {
    // type0 palette (2 colors x3 bytes), BIT_PLANAR (format 0), bpp=1,
    // 8x1 image: plane bits 10110010 -> indices 1,0,1,1,0,0,1,0
    let mut pkt = vec![0u8; 32];
    pkt[0] = 0; // type
    pkt[1] = 0; // encoding 0, format BIT_PLANAR(0)
    pkt[14..16].copy_from_slice(&8u16.to_be_bytes());
    pkt[16..18].copy_from_slice(&1u16.to_be_bytes());
    pkt[19] = 1; // bpp
    pkt[20..22].copy_from_slice(&6u16.to_be_bytes()); // palette_size 6 (aligned? upstream reads BE16 at buf+20)
    // palette is at buf+32; video after palette
    let mut full: Vec<u8> = pkt.clone();
    full.extend_from_slice(&[255, 0, 0, 0, 0, 255]); // pal
    full.push(0b1011_0010); // plane row bits MSB-first
    full.push(0); // padding bits to 16-bit alignment (upstream size check)
    let mut dec = CdxlDecoder::new();
    dec.open(&par(AV_CODEC_ID_CDXL, 8, 1, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&full))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..8], &[1, 0, 1, 1, 0, 0, 1, 0]);
}

#[test]
fn anm_synthetic() {
    // record: 0x42, 0 pad, 2 skip; fill op: type=0,count byte, pixel byte
    // fill 4 pixels of 7, then stop (type 0x80, count0, le16=0)
    let mut pkt: Vec<u8> = vec![0x42, 0, 0, 0];
    pkt.extend_from_slice(&[0x00, 4, 7]); // fill4=7
    pkt.extend_from_slice(&[0x80, 0x00, 0x00]); // stop
    pkt.resize(16, 0);
    let mut extra = vec![0u8; 16 * 8 + 4 * 256];
    for i in 0..256u32 {
        let o = 16 * 8 + i as usize * 4;
        extra[o..o + 4].copy_from_slice(&i.to_le_bytes());
    }
    let mut dec = AnmDecoder::new();
    dec.open(&par(AV_CODEC_ID_ANM, 4, 1, 8, &extra)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..4], &[7, 7, 7, 7]);
}

#[test]
fn flic_synthetic_8bpp() {
    // frame header 16B + FLI_COPY chunk: size, type16=16,
    // data rows width*height with 4-align padding per row (w=4: no pad)
    let mut pkt: Vec<u8> = Vec::new();
    let frame_size = 16 + 6 + 8;
    pkt.extend_from_slice(&(frame_size as u32).to_le_bytes());
    pkt.extend_from_slice(&0xAF11u16.to_le_bytes()); // magic
    pkt.extend_from_slice(&1u16.to_le_bytes()); // num_chunks
    pkt.extend_from_slice(&[0u8; 8]);
    // chunk
    pkt.extend_from_slice(&((6 + 8) as u32).to_le_bytes());
    pkt.extend_from_slice(&16u16.to_le_bytes()); // FLI_COPY
    pkt.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let mut extra = vec![0u8; 128];
    extra[4..6].copy_from_slice(&0xAF12u16.to_le_bytes());
    extra[12..14].copy_from_slice(&8u16.to_le_bytes());
    let mut dec = FlicDecoder::new();
    dec.open(&par(AV_CODEC_ID_FLIC, 4, 2, 8, &extra)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn loco_synthetic() {
    // mode YUY2 (1), lossy 0. Plane Y 4x2: first pixel delta 0 ->128,
    // then deltas. Bitstream via PutBitContext BE with ur-golomb-jpegls
    // encoding: value u -> write u>>k zeros? Encoder format: unary zeros
    // count = u>>k, then 1 bit, then k low bits. For delta simplicity use
    // signed mapping: v>=0 -> u=2v; v<0 -> u=-2v-1. Rice param starts:
    // sum=8,count=1 -> param: val=1; sum>1 -> val2 cnt1; >2 cnt2 val4;
    // >4 cnt3 val8; sum(8)>8? no -> k=3.
    fn put_ur(pb: &mut PutBitContext, u: u32, k: u32) {
        let zeros = u >> k;
        for _ in 0..zeros {
            pb.put_bits(1, 0);
        }
        pb.put_bits(1, 1);
        if k > 0 {
            pb.put_bits(k as i32, (u & ((1u32 << k) - 1)) as u64);
        }
    }
    // Mirror of decoder Rice state for delta=0 stream: each get_rice(0)
    // updates sum/count identically; v==0 branch also reads a run code
    // (k=2) and adjusts save/run. Simulate exactly:
    struct EncSim {
        save: i32,
        run: i32,
        run2: i32,
        sum: i32,
        count: i32,
    }
    impl EncSim {
        fn param(&self) -> u32 {
            let mut cnt = 0u32;
            let mut val = self.count;
            while self.sum > val && cnt < 9 {
                val <<= 1;
                cnt += 1;
            }
            cnt
        }
        fn update(&mut self, v: i32) {
            self.sum += v;
            self.count += 1;
            if self.count == 16 {
                self.sum >>= 1;
                self.count >>= 1;
            }
        }
        fn put_zero(&mut self, pb: &mut PutBitContext) {
            if self.run > 0 {
                self.run -= 1;
                self.update(0);
                return;
            }
            let k = self.param();
            put_ur(pb, 0, k);
            self.update(0); // (v+1)>>1 for v=0
            // v==0 branch
            if self.save >= 0 {
                put_ur(pb, 0, 2);
                self.run = 0;
                self.save -= 3;
            } else {
                self.run2 += 1;
            }
        }
    }
    // Y plane 4x2, U/V 2x2: all-zero deltas -> flat 128 planes.
    // Planes are byte-aligned in the stream (upstream advances by
    // whole decoded bytes per plane).
    let mut stream: Vec<u8> = Vec::new();
    for plane_count in [8usize, 4, 4] {
        let mut pb = PutBitContext::new();
        let mut sim = EncSim { save: 0, run: 0, run2: 0, sum: 8, count: 1 };
        for _ in 0..plane_count {
            sim.put_zero(&mut pb);
        }
        pb.flush_put_bits();
        stream.extend_from_slice(pb.output());
    }
    let mut extra = vec![0u8; 12];
    extra[0..4].copy_from_slice(&1i32.to_le_bytes()); // version 1
    extra[4..8].copy_from_slice(&1i32.to_le_bytes()); // mode YUY2
    extra[8..12].copy_from_slice(&0i32.to_le_bytes());
    let mut dec = LocoDecoder::new();
    dec.open(&par(AV_CODEC_ID_LOCO, 4, 2, 8, &extra)).unwrap();
    dec.send_packet(Some(&AVPacket::new(&stream))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert!(frame.plane(0).iter().take(8).all(|&v| v == 128), "loco Y: {:x?}", &frame.plane(0)[..8]);
}

#[test]
fn c93_synthetic() {
    // flags=0x03 (palette+first), 8x8 block at (0,0) INTRA type 0xF:
    // block-type stream byte = 0x0F (low nibble), then 64 raw bytes,
    // remaining blocks NOOP (0x0E nibbles packed), then palette 768B.
    // Block-type bytes are interleaved: bt fetched when exhausted.
    // Block0: INTRA (0xF) in low nibble; its 64 raw bytes follow;
    // remaining 39 blocks NOOP (0xE).
    let mut pkt: Vec<u8> = vec![0x03];
    pkt.push(0x0F | (0x0E << 4)); // block0 INTRA, block1 NOOP
    for i in 0..64u32 {
        pkt.push((i % 251) as u8);
    }
    // remaining 958 NOOP nibbles (960 blocks total) = 479 bytes of 0xEE
    for _ in 0..479 {
        pkt.push(0xEE);
    }
    for i in 0..256u32 {
        pkt.extend_from_slice(&[i as u8, (i * 2) as u8, (i * 3) as u8]);
    }
    let mut dec = C93Decoder::new();
    dec.open(&par(AV_CODEC_ID_C93, 320, 192, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    for i in 0..64u32 {
        assert_eq!(frame.plane(0)[(i as usize / 8) * 320 + (i as usize % 8)], (i % 251) as u8, "c93 px {i}");
    }
}

#[test]
fn dxa_synthetic() {
    // CMAP + uncompressed method 4? upstream method 4 reads decomp_buf
    // (stale) — instead test method 2 (zlib raw): packet:
    // [CMAP + 768 pal bytes][compr=2][skip4][zlib(w*h bytes)]
    let (w, h) = (8usize, 4usize);
    let raw: Vec<u8> = (0..w * h).map(|i| (i * 7 % 251) as u8).collect();
    let z = rustmpeg_bitstream::inflate::deflate_zlib_fixed(&raw);
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(b"CMAP");
    for i in 0..256u32 {
        pkt.extend_from_slice(&[(i % 251) as u8, (i * 2 % 251) as u8, (i * 3 % 251) as u8]);
    }
    pkt.push(2);
    pkt.extend_from_slice(&[0, 0, 0, 0]); // skipped 4
    pkt.extend_from_slice(&z);
    let mut dec = DxaDecoder::new();
    dec.open(&par(AV_CODEC_ID_DXA, w as i32, h as i32, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(&frame.plane(0)[..raw.len()], &raw[..]);
}

#[test]
fn escape124_synthetic() {
    // 8x8 one superblock. flags: need bits 0x114 and 0x7800000 set.
    // codebook1 flag (bit 18): depth 1 (4 bits) in stream.
    // Build: flags32, size32, cb1: depth4bits=1. cb_size=1<<1=2 entries.
    // each entry: mask4, color15, color15.
    // SB: skipcount: 1 bit '1' + 3 bits value !=7 -> skip=1+val. Use val=0
    // -> skip=1?? skip semantics: skip count of superblocks to copy-prev.
    // want 0 -> first bit 0.
    let mut pb = PutBitContext::new();
    let flags: u64 = 0x114 | 0x780_0000 | (1 << 18);
    pb.put_bits(32, flags);
    pb.put_bits(32, 0);
    pb.put_bits(4, 1); // cb[1] depth=1
    // 2 entries
    pb.put_bits(4, 0); // mask 0 -> all color0
    pb.put_bits(15, 0x1234);
    pb.put_bits(15, 0x5678);
    pb.put_bits(4, 0xF); // mask all 1 -> color1
    pb.put_bits(15, 0x1234);
    pb.put_bits(15, 0x5678);
    // superblock: skip=0 (1 bit 0)
    pb.put_bits(1, 0);
    // loop: get_bits1==0? upstream: while(get_bits1==0){ mb; mask16; ...}
    pb.put_bits(1, 0); // enter loop
    // macroblock: value bit 0 (no cb switch, stays cb idx1), block_index 1 bit = 0 -> entry0
    pb.put_bits(1, 0);
    pb.put_bits(1, 0);
    // mask16 all ones -> insert into all 16 positions
    pb.put_bits(16, 0xFFFF);
    // exit loop: get_bits1 = 1
    pb.put_bits(1, 1);
    // then: if !get_bits1 -> multi-mask path; we just wrote... upstream
    // falls: "if (!get_bits1(&gb))" reads next bit: give 1 -> skip to
    // else-if flags bit16 (not set here since flags has no 1<<16) -> done
    pb.put_bits(1, 1);
    pb.flush_put_bits();
    let mut par2 = par(AV_CODEC_ID_ESCAPE124, 8, 8, 8, &[]);
    let _ = &mut par2;
    let mut dec = Escape124Decoder::new();
    dec.open(&par(AV_CODEC_ID_ESCAPE124, 8, 8, 8, &[])).unwrap();
    dec.send_packet(Some(&AVPacket::new(pb.output()))).unwrap();
    let frame = dec.receive_frame().unwrap();
    let plane = frame.plane(0);
    // entry0 mask0 -> all pixels color0=0x1234 (LE bytes 34 12)
    assert_eq!(&plane[..16], &[0x34, 0x12, 0x34, 0x12, 0x34, 0x12, 0x34, 0x12, 0x34, 0x12, 0x34, 0x12, 0x34, 0x12, 0x34, 0x12]);
}
