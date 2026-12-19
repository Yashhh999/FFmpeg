//! Oracle differential for the WebM DASH Manifest muxer
//! (`webmdashenc.rs`, port of libavformat/webmdashenc.c).
//!
//! The muxer's input contract is a context whose streams carry the metadata
//! that the `webm_dash_manifest` demuxer mode of matroskadec.c produces. Our
//! Matroska demuxer supplies the stream/codec parameters from a real WebM
//! file (`av12.webm`: VP8 64x48 + Vorbis 44100 mono); the metadata records
//! were captured once from the oracle with
//!
//! ```text
//! ffprobe -f webm_dash_manifest -show_entries stream_tags av12.webm
//! ffprobe -f webm_dash_manifest -show_entries stream_tags audio12.webm
//! ```
//!
//! and the expected XML files are the exact bytes written by ffmpeg 9.1:
//!
//! ```text
//! ffmpeg -f webm_dash_manifest -i av12.webm -f webm_dash_manifest -i audio12.webm \
//!        -map 0:0 -map 1:0 -c copy -f webm_dash_manifest \
//!        -adaptation_sets "id=0,streams=0 id=1,streams=1" dash_manifest_2as.xml
//! ffmpeg ... -adaptation_sets "id=0,streams=0,1" dash_manifest_1as.xml
//! ffmpeg -f webm_dash_manifest -i chunk_0.webm -map 0:0 -c copy \
//!        -fflags +bitexact -f webm_dash_manifest -live 1 -chunk_start_index 3 \
//!        -chunk_duration_ms 1500 -utc_timing_url http://example.com/time \
//!        -time_shift_buffer_depth 30 -minimum_update_period 5 \
//!        -adaptation_sets "id=0,streams=0" dash_manifest_live.xml
//! ```
//!
//! The comparison is byte-identical for all three manifests.

use std::path::PathBuf;

use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat, flags};
use rustmpeg_formats_matroska::{MatroskaDemuxer, WebmDashManifestMuxer};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

/// Parse `dash_manifest_meta.txt`: `[stream]` sections of `key=value` lines.
fn metadata_records() -> Vec<Vec<(String, String)>> {
    let text = String::from_utf8(fixture("dash_manifest_meta.txt")).expect("utf8");
    let mut out: Vec<Vec<(String, String)>> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            let idx: usize = rest.strip_suffix(']').unwrap().parse().unwrap();
            assert_eq!(idx, out.len(), "sections are 0,1,...");
            out.push(Vec::new());
        } else {
            let (k, v) = line.split_once('=').expect("key=value");
            out.last_mut().unwrap().push((k.to_string(), v.to_string()));
        }
    }
    out
}

/// Demux `av12.webm` with our Matroska demuxer and attach the recorded
/// webm_dash_manifest metadata.
fn build_ctx() -> AVFormatContext {
    let data = fixture("av12.webm");
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("av12.webm");
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .expect("demux av12.webm");
    assert_eq!(ctx.streams.len(), 2);
    for (st, md) in ctx.streams.iter_mut().zip(metadata_records()) {
        st.metadata = md;
    }
    ctx
}

fn set_metadata(ctx: &mut AVFormatContext, stream: usize, key: &str, value: &str) {
    let md = &mut ctx.streams[stream].metadata;
    match md.iter_mut().find(|(k, _)| k == key) {
        Some((_, v)) => *v = value.to_string(),
        None => md.push((key.to_string(), value.to_string())),
    }
}

fn mux_manifest(
    ctx: &mut AVFormatContext,
    configure: impl FnOnce(&mut WebmDashManifestMuxer),
) -> Result<Vec<u8>, i32> {
    let mut muxer = WebmDashManifestMuxer::new();
    configure(&mut muxer);
    let mut out = MemoryIo::new_writable();
    muxer.write_header(ctx, &mut out)?;
    Ok(out.into_bytes())
}

fn assert_xml(bytes: Vec<u8>, expected: &str) {
    let expected = fixture(expected);
    assert_eq!(
        bytes,
        expected,
        "manifest XML differs from the oracle:\n--- ours ---\n{}\n--- oracle ---\n{}",
        String::from_utf8_lossy(&bytes),
        String::from_utf8_lossy(&expected)
    );
}

#[test]
fn static_two_adaptation_sets_manifest_is_byte_identical() {
    let mut ctx = build_ctx();
    let bytes = mux_manifest(&mut ctx, |m| {
        m.adaptation_sets = Some("id=0,streams=0 id=1,streams=1".to_string());
    })
    .unwrap();
    assert_xml(bytes, "dash_manifest_2as.xml");
}

#[test]
fn static_one_adaptation_set_manifest_is_byte_identical() {
    let mut ctx = build_ctx();
    let bytes = mux_manifest(&mut ctx, |m| {
        m.adaptation_sets = Some("id=0,streams=0,1".to_string());
    })
    .unwrap();
    assert_xml(bytes, "dash_manifest_1as.xml");
}

#[test]
fn live_manifest_is_byte_identical() {
    let mut ctx = build_ctx();
    // The oracle run had one input stream and a chunk file name.
    ctx.streams.truncate(1);
    set_metadata(&mut ctx, 0, "webm_dash_manifest_file_name", "chunk_0.webm");
    ctx.flags |= flags::BITEXACT;
    let bytes = mux_manifest(&mut ctx, |m| {
        m.adaptation_sets = Some("id=0,streams=0".to_string());
        m.is_live = true;
        m.chunk_start_index = 3;
        m.chunk_duration = 1500;
        m.utc_timing_url = Some("http://example.com/time".to_string());
        m.time_shift_buffer_depth = 30.0;
        m.minimum_update_period = 5;
    })
    .unwrap();
    assert_xml(bytes, "dash_manifest_live.xml");
}

#[test]
fn packet_write_is_eof_like_upstream() {
    use rustmpeg_util::AVERROR_EOF;
    let mut ctx = build_ctx();
    let mut muxer = WebmDashManifestMuxer::new();
    muxer.adaptation_sets = Some("id=0,streams=0".to_string());
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut ctx, &mut out).unwrap();
    let mut pkt = rustmpeg_util::AVPacket::new(&[1, 2, 3]);
    pkt.stream_index = 0;
    assert_eq!(
        muxer.write_packet(&mut ctx, &mut out, &pkt),
        Err(AVERROR_EOF)
    );
    assert_eq!(muxer.write_trailer(&mut ctx, &mut out), Ok(()));
    let _ = out.avio_flush();
}

#[test]
fn rejects_missing_adaptation_sets_and_unknown_codec() {
    let mut ctx = build_ctx();
    assert_eq!(
        mux_manifest(&mut ctx, |_| {}),
        Err(rustmpeg_util::error::averror(22))
    );
    ctx.streams[0].codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
    assert_eq!(
        mux_manifest(&mut ctx, |m| m.adaptation_sets =
            Some("id=0,streams=0".into())),
        Err(rustmpeg_util::error::averror(22))
    );
}

#[test]
fn parse_adaptation_sets_edge_cases() {
    let mut ctx = build_ctx();
    // malformed id (no comma)
    assert!(mux_manifest(&mut ctx, |m| m.adaptation_sets = Some("id=0".into())).is_err());
    // id too long for char[10]
    assert!(
        mux_manifest(&mut ctx, |m| m.adaptation_sets =
            Some("id=0123456789,streams=0".into()))
        .is_err()
    );
    // stream index out of range
    assert!(
        mux_manifest(&mut ctx, |m| m.adaptation_sets =
            Some("id=0,streams=2".into()))
        .is_err()
    );
    // spaces between sets, comma inside streams
    let bytes = mux_manifest(&mut ctx, |m| {
        m.adaptation_sets = Some("id=0,streams=0,1".into())
    });
    assert!(bytes.is_ok());
}
