//! Oracle differential for the WebM Chunk muxer (`webm_chunk.rs`, port of
//! libavformat/webm_chunk.c).
//!
//! Input: `av12.webm` (VP8 64x48 @10fps + Vorbis 44100 mono, 12 s, 1 s
//! clusters, one keyframe per second) demuxed with our Matroska demuxer.
//!
//! The expected chunk records were captured once from ffmpeg 9.1:
//!
//! ```text
//! ffmpeg -i av12.webm -map 0:0 -c copy -f webm_chunk -header video.hdr \
//!        -audio_chunk_duration 3000 video_%d.chk
//! ffmpeg -i av12.webm -map 0:1 -c copy -f webm_chunk -header audio.hdr \
//!        -audio_chunk_duration 3000 audio_%d.chk
//! ```
//!
//! and each record line is one Cluster of one chunk file:
//! `tc=<cluster timecode> n=<blocks> track:rel_ts:key:size,...`.
//!
//! The muxer logic (chunk boundaries, header/chunk split, filename
//! expansion, DASH cluster flushing, audio packet cache) is compared
//! exactly. Chunk *bytes* are not byte-identical to the oracle: the inner
//! WebM muxer is this crate's MatroskaMuxer, not a full matroskaenc.c port
//! (EBML layout, CRC-32 and codec private differ). Documented limit.

use std::path::PathBuf;

use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_matroska::ebml::{read_id, read_size, read_uint};
use rustmpeg_formats_matroska::{MatroskaDemuxer, MemoryChunkIo, WebmChunkMuxer};
use rustmpeg_util::{AVERROR_EOF, AVPacket};

const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_CLUSTER_TIMECODE: u32 = 0xE7;
const ID_SIMPLEBLOCK: u32 = 0xA3;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn fixture_text(name: &str) -> String {
    let text = String::from_utf8(fixture(name)).expect("utf8");
    text.trim_start_matches('\u{feff}').to_string()
}

/// One block of a chunk: track number, relative timestamp, key flag, payload.
#[derive(Debug, PartialEq, Eq, Clone)]
struct Block {
    track: i64,
    rel: i64,
    key: bool,
    size: usize,
}

/// A Cluster: timecode plus its blocks.
type Cluster = (i64, Vec<Block>);
/// All Clusters of one chunk file.
type ChunkRecord = Vec<Cluster>;

/// Demux `av12.webm` and keep the packets of one stream.
fn demux_stream(stream: i32) -> (AVFormatContext, Vec<AVPacket>) {
    let data = fixture("av12.webm");
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("av12.webm");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.stream_index == stream {
                    packets.push(p);
                }
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "clean EOF");
                break;
            }
        }
    }
    (ctx, packets)
}

/// Run the chunk muxer over one stream; returns (all written files, source packets).
fn run_chunk(
    stream: i32,
    template: &str,
    header: &str,
    start_index: i32,
    chunk_duration: i32,
) -> (Vec<(String, Vec<u8>)>, Vec<AVPacket>) {
    let (ctx, packets) = demux_stream(stream);
    let mut mux_ctx = AVFormatContext::new(template);
    let mut st = ctx.streams[stream as usize].clone();
    st.index = 0;
    mux_ctx.streams.push(st);

    let io = MemoryChunkIo::new();
    let handle = io.clone();
    let mut muxer = WebmChunkMuxer::new(Box::new(io));
    muxer.header_filename = Some(header.to_string());
    muxer.chunk_index = start_index;
    muxer.chunk_duration = chunk_duration;

    let mut dummy = MemoryIo::new_writable();
    muxer
        .write_header(&mut mux_ctx, &mut dummy)
        .expect("write_header");
    for p in &packets {
        let mut q = p.clone();
        q.stream_index = 0;
        muxer
            .write_packet(&mut mux_ctx, &mut dummy, &q)
            .expect("write_packet");
    }
    muxer
        .write_trailer(&mut mux_ctx, &mut dummy)
        .expect("write_trailer");

    let names = handle.names();
    let files = names
        .into_iter()
        .map(|n| {
            let data = handle.get(&n).unwrap();
            (n, data)
        })
        .collect();
    (files, packets)
}

/// Read a track-number EBML vint from a SimpleBlock payload.
fn track_vint(payload: &[u8]) -> (i64, usize) {
    let first = payload[0];
    let leading = first.leading_zeros() as usize;
    let len = leading + 1;
    let mut v = (first as u64) & ((1u64 << (7 - leading)) - 1);
    for i in 1..len {
        v = (v << 8) | payload[i] as u64;
    }
    (v as i64, len)
}

/// Parse the Clusters/SimpleBlocks of one chunk file.
fn parse_chunk(data: &[u8]) -> ChunkRecord {
    let mut out: ChunkRecord = Vec::new();
    let mut p = 0usize;
    while p < data.len() {
        let (id, n) = read_id(data, p).expect("element id");
        p += n;
        let (sz, m) = read_size(data, p).expect("element size");
        p += m;
        let end = if sz < 0 { data.len() } else { p + sz as usize };
        if id == ID_CLUSTER {
            let mut tc = 0i64;
            let mut blocks = Vec::new();
            let mut q = p;
            while q < end {
                let (cid, cn) = read_id(data, q).expect("child id");
                q += cn;
                let (csz, cm) = read_size(data, q).expect("child size");
                q += cm;
                let cend = q + csz as usize;
                match cid {
                    ID_CLUSTER_TIMECODE => tc = read_uint(&data[q..cend]) as i64,
                    ID_SIMPLEBLOCK => {
                        let payload = &data[q..cend];
                        let (track, tlen) = track_vint(payload);
                        let rel = i16::from_be_bytes([payload[tlen], payload[tlen + 1]]) as i64;
                        let flags = payload[tlen + 2];
                        assert_eq!((flags >> 1) & 3, 0, "test fixtures are unlaced");
                        blocks.push(Block {
                            track,
                            rel,
                            key: flags & 0x80 != 0,
                            size: payload.len() - tlen - 3,
                        });
                    }
                    _ => {}
                }
                q = cend;
            }
            out.push((tc, blocks));
        }
        p = end;
    }
    out
}

/// Parse a record fixture: one file per `#` line, one Cluster per `tc=` line.
fn parse_record(text: &str) -> Vec<ChunkRecord> {
    let mut out: Vec<ChunkRecord> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            out.push(Vec::new());
            continue;
        }
        let mut it = line.split(' ');
        let tc: i64 = it
            .next()
            .unwrap()
            .strip_prefix("tc=")
            .unwrap()
            .parse()
            .unwrap();
        let n: usize = it
            .next()
            .unwrap()
            .strip_prefix("n=")
            .unwrap()
            .parse()
            .unwrap();
        let body = it.next().unwrap_or("");
        let blocks: Vec<Block> = body
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                let mut f = s.split(':');
                Block {
                    track: f.next().unwrap().parse().unwrap(),
                    rel: f.next().unwrap().parse().unwrap(),
                    key: f.next().unwrap() == "1",
                    size: f.next().unwrap().parse().unwrap(),
                }
            })
            .collect();
        assert_eq!(blocks.len(), n, "record block count");
        out.last_mut()
            .expect("record line before '#'")
            .push((tc, blocks));
    }
    out
}

/// Chunk files sorted by their numeric index.
fn chunk_files(files: &[(String, Vec<u8>)]) -> Vec<(i32, Vec<u8>)> {
    let mut out: Vec<(i32, Vec<u8>)> = files
        .iter()
        .filter(|(n, _)| n.ends_with(".chk") && n != "header")
        .map(|(n, d)| {
            let stem = n.trim_end_matches(".chk");
            let num: i32 = stem
                .rsplit(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap()
                .parse()
                .unwrap();
            (num, d.clone())
        })
        .collect();
    out.sort_by_key(|(i, _)| *i);
    out
}

fn assert_chunks_match(files: &[(String, Vec<u8>)], expected: &[ChunkRecord], start_index: i32) {
    let chunks = chunk_files(files);
    assert_eq!(chunks.len(), expected.len(), "chunk count");
    for (i, (num, data)) in chunks.iter().enumerate() {
        assert_eq!(*num, start_index + i as i32, "chunk filename index");
        let ours = parse_chunk(data);
        assert_eq!(
            &ours, &expected[i],
            "chunk {num} cluster/block layout\nours: {ours:?}\noracle: {:?}",
            expected[i]
        );
    }
}

#[test]
fn video_chunk_layout_matches_oracle() {
    let (files, packets) = run_chunk(0, "video_%d.chk", "video.hdr", 0, 3000);
    assert_eq!(packets.len(), 120, "source video packets");
    assert!(
        files.iter().any(|(n, _)| n == "video.hdr"),
        "header chunk written"
    );
    let expected = parse_record(&fixture_text("webm_chunk_video_record.txt"));
    assert_eq!(expected.len(), 12, "oracle chunk count");
    assert_chunks_match(&files, &expected, 0);
}

#[test]
fn audio_chunk_layout_matches_oracle() {
    let (files, packets) = run_chunk(1, "audio_%d.chk", "audio.hdr", 0, 3000);
    assert_eq!(packets.len(), 519, "source audio packets");
    let expected = parse_record(&fixture_text("webm_chunk_audio_record.txt"));
    assert_eq!(expected.len(), 4, "oracle chunk count");
    assert_chunks_match(&files, &expected, 0);
}

#[test]
fn chunk_start_index_renames_files() {
    let (files, _) = run_chunk(0, "part_%03d.chk", "part.hdr", 3, 3000);
    let chunks = chunk_files(&files);
    assert_eq!(chunks.len(), 12);
    assert_eq!(chunks[0].0, 3);
    assert_eq!(chunks[11].0, 14);
    // Content is index independent.
    let expected = parse_record(&fixture_text("webm_chunk_video_record.txt"));
    for (i, (_, data)) in chunks.iter().enumerate() {
        assert_eq!(parse_chunk(data), expected[i], "chunk {i}");
    }
}

fn concat_header_and_chunks(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&files.iter().find(|(n, _)| n.ends_with(".hdr")).unwrap().1);
    for (_, data) in chunk_files(files) {
        out.extend_from_slice(&data);
    }
    out
}

fn demux_bytes(data: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("joined.webm");
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .expect("read joined header");
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    (ctx, packets)
}

#[test]
fn header_plus_chunks_demux_to_the_original_packets() {
    for (stream, codec_type) in [(0i32, "video"), (1i32, "audio")] {
        let template = format!("{codec_type}_%d.chk");
        let header = format!("{codec_type}.hdr");
        let (files, source) = run_chunk(stream, &template, &header, 0, 3000);
        let joined = concat_header_and_chunks(&files);
        let (ctx, packets) = demux_bytes(&joined);
        assert_eq!(ctx.streams.len(), 1, "{codec_type}: one stream");
        let src_codec = {
            let (sctx, _) = demux_stream(stream);
            sctx.streams[stream as usize].codecpar.codec_id
        };
        assert_eq!(
            ctx.streams[0].codecpar.codec_id, src_codec,
            "{codec_type}: codec id"
        );
        assert_eq!(packets.len(), source.len(), "{codec_type}: packet count");
        for (i, (a, b)) in source.iter().zip(packets.iter()).enumerate() {
            assert_eq!(a.data(), b.data(), "{codec_type}: packet {i} payload");
            assert_eq!(a.pts, b.pts, "{codec_type}: packet {i} pts");
        }
    }
}
