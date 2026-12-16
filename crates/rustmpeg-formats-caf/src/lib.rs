//! Apple CAF (Core Audio Format) demuxer & muxer — ports of
//! `libavformat/caf.c`, `cafdec.c`, and `cafenc.c`.

#![forbid(unsafe_code)]

pub mod caf;
pub mod demux;
pub mod mux;

pub use demux::{CafDemuxer, CafDemuxState};
pub use mux::{CafMuxer, CafMuxState};
