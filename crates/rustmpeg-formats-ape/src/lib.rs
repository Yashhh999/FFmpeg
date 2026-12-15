//! `rustmpeg-formats-ape` — Monkey's Audio (APE) demuxer and APE tag reader.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/ape.c` (demuxer: probe, descriptor/header parsing for the
//!   modern (>= 3.98) and legacy (< 3.98) container layouts, seek table,
//!   frame table construction, packet emission `[nblocks LE][skip LE]` +
//!   word-aligned frame data, seektable-based seek)
//! - `libavformat/apetag.c` (APE tag footer/header parsing for tags at the
//!   end of the file; text fields are exposed on [`ApeDemuxer::tags`])
//!
//! The APE decoder (`rustmpeg-codecs-audio::apedec`) consumes exactly the
//! packets produced here: an 8-byte prefix with the block count and initial
//! byte skip, followed by the raw (word-swapped) frame payload.

#![forbid(unsafe_code)]

mod bytes;
pub mod ape_tag;
pub mod demux;

pub use ape_tag::{
    ape_parse_tag, APE_TAG_FOOTER_BYTES, APE_TAG_HEADER_BYTES, APE_TAG_PREAMBLE, APE_TAG_VERSION,
};
pub use demux::{
    ApeDemuxer, ApeFrame, ApeHeader, APE_EXTRADATA_SIZE, APE_MAX_VERSION, APE_MIN_VERSION,
};
