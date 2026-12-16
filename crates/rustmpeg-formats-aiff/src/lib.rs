//! AIFF / AIFF-C demuxer & muxer — ports of `libavformat/aiff.c`,
//! `aiffdec.c`, and `aiffenc.c`.
//!
//! Scope: AIFF and AIFF-C chunk parsing (FVER, COMM, SSND, NAME/AUTH/
//! (c) /ANNO metadata, wave extradata, CHAN native/bitmap layouts, APCM,
//! APPL/stoc VADPCMCODES), PCM/float/A-law/mu-law/ADPCM/GSM/QDM/QCELP
//! tag mapping, exact `ff_pcm_read_seek` block-aligned seeking, and
//! upstream-identical AIFF/AIFF-C muxing (header, metadata chunks,
//! sample-rate 80-bit extended float, CHAN, trailer fixups).
//! Deliberately skipped: ID3v2 chunk parsing and ID3v2/APIC writing
//! (documented in `demux.rs`/`mux.rs`).

#![forbid(unsafe_code)]

pub mod aiff;
pub mod demux;
pub mod mux;

pub use demux::{AiffDemuxer, AiffDemuxState};
pub use mux::{AiffMuxer, AiffMuxState};
