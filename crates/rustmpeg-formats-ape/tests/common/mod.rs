//! Shared helpers for the APE demuxer test binaries.
#![allow(dead_code)]

use std::path::PathBuf;

use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_ape::ApeDemuxer;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

pub fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

pub fn fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

pub fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex digit"))
        .collect()
}

pub struct Demuxed {
    pub demux: ApeDemuxer,
    pub ctx: AVFormatContext,
    pub packets: Vec<AVPacket>,
}

/// Run the demuxer over `data` starting at byte `start` (simulating a
/// generic layer that already skipped leading junk such as id3v2).
pub fn demux_at(data: &[u8], start: i64) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    if start > 0 {
        io.avio_seek(start, 0).expect("seek to leading junk end");
    }
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF, got {e}");
                break;
            }
        }
    }
    Demuxed { demux, ctx, packets }
}

pub fn demux_all(data: &[u8]) -> Demuxed {
    demux_at(data, 0)
}

/// Build a modern (v3.99) APE container in the same physical layout as the
/// project's real fixtures: descriptor | header block | seek table |
/// 28 reserved bytes | wav header | audio | tag.
pub fn build_v3990(
    frames: &[Vec<u8>],
    bpf: u32,
    ffb: u32,
    wavheader: &[u8],
    extra_desc: &[u8],
    tag: &[u8],
) -> Vec<u8> {
    let tf = frames.len() as u32;
    let desc_len = 52 + extra_desc.len() as u32;
    let seek_len = 4 * tf;
    let first = desc_len + 52 + seek_len + wavheader.len() as u32;
    let mut positions = Vec::new();
    let mut audio = Vec::new();
    let mut pos = first;
    for f in frames {
        positions.push(pos);
        audio.extend_from_slice(f);
        pos += f.len() as u32;
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"MAC ");
    out.extend_from_slice(&3990u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&desc_len.to_le_bytes());
    out.extend_from_slice(&52u32.to_le_bytes());
    out.extend_from_slice(&seek_len.to_le_bytes());
    out.extend_from_slice(&(wavheader.len() as u32).to_le_bytes());
    out.extend_from_slice(&(audio.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]); // md5
    out.extend_from_slice(extra_desc);
    out.extend_from_slice(&2000u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&bpf.to_le_bytes());
    out.extend_from_slice(&ffb.to_le_bytes());
    out.extend_from_slice(&tf.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&44100u32.to_le_bytes());
    for p in &positions {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 28]);
    out.extend_from_slice(wavheader);
    out.extend_from_slice(&audio);
    out.extend_from_slice(tag);
    out
}
