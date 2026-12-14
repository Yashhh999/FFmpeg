//! `rustmpeg-codecs-video` â€” video codecs (rawvideo first).

#![forbid(unsafe_code)]

pub mod aliaspix;
pub mod jpeg_tables;
pub mod lcl;
pub mod mjpeg;
pub mod msrle;
pub mod huffyuv;
pub mod qoi;
pub mod rawvideo;
pub mod utvideo;

pub use aliaspix::AliasPixDecoder;
pub use huffyuv::HuffyuvDecoder;
pub use lcl::LclDecoder;
pub use msrle::MsrleDecoder;
pub use qoi::QoiDecoder;
pub use mjpeg::MjpegDecoder;
pub use utvideo::UtvideoDecoder;
pub use rawvideo::{RawvideoDecoder, RawvideoEncoder};
pub mod mjpeg_enc;
pub use mjpeg_enc::JpegEncoder;
