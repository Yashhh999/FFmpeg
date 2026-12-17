//! libavformat/asf dec + enc - ASF/WMV/WMA container.
//!
//! Literal ports of the ASF container code from FFmpeg release/9.1:
//! - [`asf`]: shared definitions from `asf.h` / `asf.c` (main header, index
//!   entries, metadata conversion, UTF-16 helpers).
//! - [`guid`]: the GUID object identifiers from `asf_tags.c`.
//! - [`riff`]: the ASF-relevant paths of `riffdec.c` / `riffenc.c` / `riff.c`
//!   (WAVEFORMATEX and BITMAPINFOHEADER handling, codec tag tables).
//! - [`lang`]: `avlanguage.c` (RFC1766 <-> ISO 639 conversion).
//! - [`asfdec`]: `asfdec_f.c` - header objects, packet parsing, index and
//!   seeking.
//! - [`asfenc`]: `asfenc.c` - header objects, data packets, index writing
//!   and the seek-back header patch.
//!
//! `asfcrypt.c` (DRM payload decryption) is documented as unsupported: DES
//! and RC4 are not part of this crate, so encrypted payloads are returned
//! unmodified.

#![forbid(unsafe_code)]
// The port mirrors C integer conversions with explicit `as` casts; the
// pedantic cast lints flag exactly those intentional narrowings.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod asf;
pub mod asfdec;
pub mod asfenc;
pub mod guid;
pub mod lang;
pub mod reader;
pub mod riff;

pub use asfdec::AsfDemuxer;
pub use asfenc::{AsfMuxer, AsfMuxerOptions};
