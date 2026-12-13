//! `rustmpeg-codecs-video` — video codecs (rawvideo first).

#![forbid(unsafe_code)]

pub mod rawvideo;

pub use rawvideo::{RawvideoDecoder, RawvideoEncoder};
