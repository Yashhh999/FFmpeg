//! `rustmpeg-formats-matroska` — Matroska/WebM demuxer & muxer.
//! EBML reader/writer, header/info/tracks parsing, cluster SimpleBlock
//! reading (no lacing in wave-5 mux output; demux handles Xiph/fixed/
//! EBML lacing per matroskadec), SeekHead pointing at Info/Tracks/Cues.
//!
//! Additional libavformat WebM tools ported from release/9.1:
//! - [`webm_chunk`]: `webm_chunk.c`, the DASH chunk muxer (header chunk +
//!   one file per chunk over the crate's Matroska/WebM muxer).
//! - [`webmdashenc`]: `webmdashenc.c`, the WebM DASH Manifest XML muxer
//!   consuming `webm_dash_manifest_*` stream metadata.

#![forbid(unsafe_code)]

pub mod codec_tags;
pub mod demux;
pub mod ebml;
pub mod mux;
pub mod webm_chunk;
pub mod webmdashenc;

pub use demux::MatroskaDemuxer;
pub use mux::MatroskaMuxer;
pub use webm_chunk::{ChunkIo, FileChunkIo, MemoryChunkIo, WebmChunkMuxer};
pub use webmdashenc::WebmDashManifestMuxer;
