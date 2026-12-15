//! `rustmpeg-formats-mpegps` — MPEG-PS/VOB program stream demuxer.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/mpeg.c` (`mpegps_*` half): probe heuristics, PES header
//!   parsing for MPEG-1 and MPEG-2 program streams, program stream map
//!   parsing, DVD `PRIVATE_STREAM_1`/`PRIVATE_STREAM_2` (NAV, AC-3, LPCM,
//!   MLP, DTS) handling, Sofdec/IMKH sniffing, stream discovery.
//! - `libavformat/mpeg.h` (start codes, `ff_parse_pes_pts`,
//!   `lpcm_freq_tab`).
//! - Elementary packetization mirroring `AVSTREAM_PARSE_FULL`
//!   (`mpegvideo_parser.c`, `mpegaudio_parser.c`, `ac3_parser.c`) and the
//!   timestamp interpolation pipeline in `libavformat/demux.c`
//!   (`parse_packet`/`compute_pkt_fields`).

#![forbid(unsafe_code)]

pub mod demux;
pub mod elementary;
pub mod parsers;

pub use demux::{
    MpegDemuxContext, MpegPsDemuxer, PACK_START_CODE, PADDING_STREAM, PRIVATE_STREAM_1,
    PRIVATE_STREAM_2, PROGRAM_STREAM_MAP, PesHeader, SYSTEM_HEADER_START_CODE, parse_pes_pts,
};
pub use parsers::{ElementarySplitter, SplitOutput};
