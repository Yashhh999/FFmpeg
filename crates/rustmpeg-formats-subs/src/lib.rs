//! Text subtitle formats - ports of the `libavformat` subtitle
//! demuxers/muxers.
//!
//! Scaffold only; implementations by Agent-Subs-A / Agent-Subs-B (wave-58).
#![forbid(unsafe_code)]

pub mod ass;
pub mod jacosub;
pub mod microdvd;
pub mod sami;
pub mod scc;
pub mod srt;
pub mod webvtt;
