//! `rustmpeg-formats-ogg` — Ogg container demuxer.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/oggdec.c` + `oggdec.h`: probe ("OggS" + version), page
//!   parsing (capture pattern resync, version/header-type/granule/serial/
//!   page-seq fields, CRC-32 with polynomial 0x04C11DB7), segment-table
//!   driven packet assembly across pages, per-serial stream discovery,
//!   chained-stream replacement, granule→PTS mapping and the
//!   save/restore based duration probe (`ogg_get_length`).
//! - `libavformat/oggparsevorbis.c` (+ `vorbiscomment.c`): Vorbis
//!   identification/comment/setup headers, Xiph-laced extradata, comment
//!   metadata and the packet duration/trimming logic.
//! - `libavcodec/vorbis_parser.c`: mode/block-size parsing used for Vorbis
//!   packet durations.
//! - `libavformat/oggparseopus.c`: OpusHead/OpusTags, pre-skip and packet
//!   duration/end-trimming.
//! - `libavformat/oggparseflac.c`: the `\177FLAC` mapping, STREAMINFO
//!   extradata and comment blocks (plus the FLAC frame-header block-size
//!   scan that the reference CLI's parser performs for packet durations).
//! - `libavformat/oggparsetheora.c`: Theora headers, extradata chain,
//!   granule→PTS and packet durations.
//!
//! Unsupported codecs (Skeleton, Dirac, Speex, VP8, OGM, old FLAC) are not
//! registered; their streams are skipped exactly like an unknown codec.

#![forbid(unsafe_code)]

pub mod codecs;
pub mod demux;
pub mod flac;
pub mod opus;
pub mod theora;
pub mod vorbis;
pub mod vorbiscomment;

pub use demux::OggDemuxer;
