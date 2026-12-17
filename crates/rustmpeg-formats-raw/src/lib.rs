//! `rustmpeg-formats-raw` — rawvideo container (demux/mux) and the
//! PPM image2 pipe codec used by the oracle differential tests
//! (upstream: `libavformat/rawdec.c` ff_rawvideo_demuxer,
//! `rawenc.c` ff_rawvideo_muxer, `libavcodec/ppmenc.c` image2 P6 writer).

#![forbid(unsafe_code)]

pub mod g722;
pub mod gsm;
pub mod shorten;
pub mod g726;
pub mod ppm;
pub mod rawvideo;
pub mod sol;
pub mod wavarc;
pub mod yuv4mpeg;

pub use g722::{G722Demuxer, G722Muxer};
pub use gsm::GsmDemuxer;
pub use shorten::{ShortenDemuxer, ShortenMuxer};
pub use g726::{G726Demuxer, G726Muxer};
pub use sol::SolDemuxer;
pub use wavarc::WavArcDemuxer;
pub use ppm::{ppm_mux_packet, ppm_parse_header, PpmHeader};
pub use rawvideo::{RawvideoDemuxer, RawvideoMuxer};
pub use yuv4mpeg::{Yuv4mpegDemuxer, Yuv4mpegHeader, Yuv4mpegMuxer};
