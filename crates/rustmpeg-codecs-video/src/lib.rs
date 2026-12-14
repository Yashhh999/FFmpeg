//! `rustmpeg-codecs-video` â€” video codecs (rawvideo first).

#![forbid(unsafe_code)]

pub mod jpeg_tables;
pub mod mjpeg;
pub mod rawvideo;

pub use mjpeg::MjpegDecoder;
pub use rawvideo::{RawvideoDecoder, RawvideoEncoder};
pub mod mjpeg_enc;
pub use mjpeg_enc::JpegEncoder;
