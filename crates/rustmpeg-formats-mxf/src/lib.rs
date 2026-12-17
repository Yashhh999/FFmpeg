//! MXF (Material eXchange Format) demuxer and muxer - literal ports of
//! `libavformat/mxfdec.c` + `mxf.c` and `libavformat/mxfenc.c` from FFmpeg
//! release/9.1.
//!
//! The demuxer port covers KLV parsing, the primer pack and dynamic local
//! tags, metadata sets (packages, tracks, sequences, structural components,
//! descriptors, index table segments, essence container data), codec
//! parameter mapping for the UL tables in [`mxf`], edit-unit/index-table
//! decoding, packet extraction (frame- and clip-wrapped, D-10 AES3,
//! S436M/EIA-608, encrypted triplets without a key), seeking, probing and
//! the upstream error paths.
//!
//! The muxer port ([`mxfenc`]) provides the `mxf` (OP1a), `mxf_opatom` and
//! `mxf_d10` variants, the header partition with primer pack and metadata
//! sets, essence descriptors (CDCI/RGBA/MPEG video/WAV/AES3/generic
//! sound/S436M ANC plus AVC, JPEG 2000 and FFV1 sub descriptors), index
//! table segments, body partitions, the footer and random index pack, KLV
//! fill, edit unit byte counts, the packet interleaver and the muxer
//! options. Seek-back writes are replayed by [`mxfenc::MxfMuxer::patch_header`]
//! on write-only IO.
//!
//! Deliberate limits (things the surrounding `rustmpeg-format-core` /
//! `rustmpeg-codec-core` types cannot carry, or infrastructure not ported):
//! - `need_parsing` / parser stages are not represented: packets are the raw
//!   demuxer output, exactly as `mxf_read_packet` produces them.
//! - Stream display aspect ratio, mastering-display and content-light side
//!   data, audio service-type side data and MCA custom channel maps have no
//!   field; the MCA parser only fills the native-mask approximation. Without
//!   mastering-display side data the muxer declares the 0x8301-0x8304 primer
//!   entries unused, exactly like upstream does when the data is absent.
//! - `AVFormatContext` has no metadata dictionary: context metadata is
//!   exposed through [`mxfdec::MxfDemuxer::metadata`] and taken by the muxer
//!   from [`mxfenc::MxfMuxer::metadata`]. Language conversion uses the
//!   ISO 639-2/B pass-through (the avlanguage table is not ported).
//! - The AES decryption key (`AVFormatContext.key`) is not plumbed, so
//!   encrypted triplets follow the upstream no-key path (`aesc` absent).
//! - `error_recognition`/`AV_EF_EXPLODE` and the `discard` stream flag are
//!   not part of the API (defaults).
//! - Bitstream filters are not part of the muxer API (`pcm_rechunk`,
//!   `eia608_to_smpte436m`, `h264_mp4toannexb`): callers hand over packets
//!   already in the shape the filters would produce.

#![forbid(unsafe_code)]
// The port mirrors C integer conversions with explicit `as` casts; the
// pedantic cast lints flag exactly those intentional narrowings.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod mxf;
pub mod mxfdec;
pub mod mxfenc;
pub mod timecode;
pub mod utils;

pub use mxfdec::MxfDemuxer;
pub use mxfenc::MxfMuxer;
