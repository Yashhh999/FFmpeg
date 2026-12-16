//! `rustmpeg-formats-ogg` — Ogg container demuxer and muxer.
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
//! - `libavformat/oggparsevp8.c`: the `OVP80` VP8 mapping (identification
//!   header width/height/SAR/framerate, comment header, granule unpacking
//!   and packet durations).
//! - `libavformat/oggparsespeex.c`: the `Speex   ` mapping (identification
//!   header rate/channels/frame size, Vorbis comment header, packet
//!   durations and the granule-based first/final packet timestamp fixes).
//! - `libavformat/oggparseogm.c`: the OGM mappings (`\001video`,
//!   `\001audio`, `\001text` and the old `DirectShow` Samples codec):
//!   identification headers, codec tags, timing, audio extradata and the
//!   duration-byte packet header.
//! - `libavformat/oggparseskeleton.c`: Skeleton `fishead`/`fisbone`
//!   metadata, presentation start time and per-stream start granules.
//! - `libavformat/oggparsedirac.c` + `libavcodec/dirac.c`: the `BBCD` and
//!   old `KW-DIRAC` mappings, the Dirac sequence-header parser (including
//!   the interleaved exp-Golomb reader) and the granule→PTS packing.
//! - `libavformat/oggparsetheora.c`: Theora headers, extradata chain,
//!   granule→PTS and packet durations.
//! - `libavformat/oggenc.c`: the Ogg page writer ("OggS" capture pattern,
//!   lacing values and continued pages, CRC-32 0x04C11DB7, granule-ordered
//!   page queue with stream interleaving, EOS pages) and the
//!   Vorbis/Opus/FLAC/Theora/VP8/Speex header builders.
//! - `libavformat/vorbiscomment.c` (write path): vendor string and
//!   `key=value` comment serialization used by the header builders.
//!
//! The old FLAC (`\177FLAC` with the Ogg mapping of the pre-standard
//! encapsulation) codec is not registered; such streams are skipped exactly
//! like an unknown codec. The muxer does not implement seeking (Ogg output is
//! sequential) and writes none of the OGM/Skeleton/Dirac mappings.

#![forbid(unsafe_code)]

pub mod codecs;
pub mod demux;
pub mod dirac;
pub mod flac;
pub mod mux;
pub mod ogm;
pub mod opus;
pub mod skeleton;
pub mod speex;
pub mod theora;
pub mod vorbis;
pub mod vorbiscomment;
pub mod vp8;

pub use demux::OggDemuxer;
pub use mux::OggMuxer;
