//! `rustmpeg-formats-mp4` — ISOBMFF demuxer (mov.c core paths):
//! ftyp sniffing, moov/mvhd/trak/mdia/mdhd/hdlr/minf/stbl sample-table
//! parsing (stsd/stts/stsc/stsz/stco/co64/stss), mdat packet extraction
//! with correct DTS/PTS (composition offsets), AAC AudioSpecificConfig
//! extradata from mp4a/esds.

#![forbid(unsafe_code)]

pub mod demux;
pub mod dovi_isom;
pub mod isom;
pub mod mov_chan;
pub mod mov_esds;
pub mod mux;

pub use demux::MovDemuxer;
pub use mux::{finish_buffer, mov_flags, MovMode, MovMuxOptions, MovMuxer};
