//! `rustmpeg-codecs-video` â€” video codecs (rawvideo first).

#![forbid(unsafe_code)]

pub mod jpeg_tables;
pub mod mjpeg;
pub mod huffyuv;
pub mod rawvideo;
pub mod utvideo;

pub use huffyuv::HuffyuvDecoder;
pub use mjpeg::MjpegDecoder;
pub use utvideo::UtvideoDecoder;
pub use rawvideo::{RawvideoDecoder, RawvideoEncoder};
pub mod mjpeg_enc;
pub use mjpeg_enc::JpegEncoder;
