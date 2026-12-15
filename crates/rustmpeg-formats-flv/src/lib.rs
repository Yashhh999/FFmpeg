//! `rustmpeg-formats-flv` — FLV (Flash Video) demuxer & muxer.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/flv.h` (shared tag/flag/AMF constants, [`tags`])
//! - `libavformat/flvdec.c` (demuxer: probe, header, tag stream, AMF0
//!   onMetaData parsing, audio/video/script/data tag handling, codec
//!   discovery, extradata extraction, DTS/PTS with composition time)
//! - `libavformat/flvenc.c` (muxer: header + PreviousTagSize0, basic
//!   onMetaData, codec sequence headers, audio/video tags with ms
//!   timestamps and previous-tag-size fields)
//!
//! AMF0 is implemented in [`amf`] (a minimal port of the AMF subset used by
//! `flvdec.c`/`flvenc.c`).

#![forbid(unsafe_code)]

pub mod amf;
pub mod demux;
pub mod mux;
pub mod tags;

pub use demux::{FlvDemuxer, FlvMetadata};
pub use mux::FlvMuxer;
