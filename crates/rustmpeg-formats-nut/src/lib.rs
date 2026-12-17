//! libavformat/nutdec.c + nutenc.c - NUT demuxer & muxer.
//!
//! Literal ports of the NUT container code from FFmpeg release/9.1:
//! - [`nut`]: shared definitions from `nut.h` / `nut.c` (start codes,
//!   frame-code flags, contexts, codec tag tables, metadata conversion).
//! - [`nutdec`]: `nutdec.c` - main header, stream headers, info packets,
//!   sync points, frame headers/checksums, packet reconstruction, index
//!   decoding and seeking.
//! - [`nutenc`]: `nutenc.c` - header writing (main/stream headers with
//!   fourcc tags), frame writing, sync points and index writing.
//! - [`codec_utils`]: `av_get_audio_frame_duration2` and
//!   `ff_parse_specific_params` (audio frame size math used by the muxer).
//!
//! The C code talks to `AVIOContext`; here the demuxer uses `AvioRead` and
//! the muxer `AvioWrite` through thin wrappers that reproduce AVIO's
//! checksum and EOF bookkeeping.

#![forbid(unsafe_code)]
// The port mirrors C integer conversions with explicit `as` casts; the
// pedantic cast lints flag exactly those intentional narrowings.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod codec_utils;
pub mod nut;
pub mod nutdec;
pub mod nutenc;

pub use nutdec::NutDemuxer;
pub use nutenc::{NutMuxer, NutMuxerOptions};
