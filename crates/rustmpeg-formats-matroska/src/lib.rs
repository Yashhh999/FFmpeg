//! `rustmpeg-formats-matroska` — Matroska/WebM demuxer & muxer.
//! EBML reader/writer, header/info/tracks parsing, cluster SimpleBlock
//! reading (no lacing in wave-5 mux output; demux handles Xiph/fixed/
//! EBML lacing per matroskadec), SeekHead pointing at Info/Tracks/Cues.

#![forbid(unsafe_code)]

pub mod codec_tags;
pub mod demux;
pub mod ebml;
pub mod mux;

pub use demux::MatroskaDemuxer;
pub use mux::MatroskaMuxer;
