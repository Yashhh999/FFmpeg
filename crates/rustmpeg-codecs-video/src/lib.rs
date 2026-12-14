//! `rustmpeg-codecs-video` â€” video codecs (rawvideo first).

#![forbid(unsafe_code)]

pub mod aliaspix;
pub mod avui;
pub mod bitpacked;
pub mod cljr;
pub mod fits;
pub mod jpeg_tables;
pub mod kgv1;
pub mod lcl;
pub mod lscr;
pub mod r210;
pub mod mjpeg;
pub mod msrle;
pub mod huffyuv;
pub mod qoi;
pub mod rawvideo;
pub mod utvideo;

pub use aliaspix::AliasPixDecoder;
pub use huffyuv::HuffyuvDecoder;
pub use avui::AvuiDecoder;
pub use bitpacked::BitpackedDecoder;
pub use cljr::CljrDecoder;
pub use fits::FitsDecoder;
pub use kgv1::Kgv1Decoder;
pub use lcl::LclDecoder;
pub use lscr::LscrDecoder;
pub use msrle::MsrleDecoder;
pub use qoi::QoiDecoder;
pub use r210::R210Decoder;
pub use mjpeg::MjpegDecoder;
pub use utvideo::UtvideoDecoder;
pub use rawvideo::{RawvideoDecoder, RawvideoEncoder};
pub mod mjpeg_enc;
pub use mjpeg_enc::JpegEncoder;
