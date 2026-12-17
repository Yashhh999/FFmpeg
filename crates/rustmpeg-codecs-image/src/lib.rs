//! `rustmpeg-codecs-image` — image codecs (PNG).

#![forbid(unsafe_code)]

pub mod aliaspix;
pub mod dpx;
pub mod jpegls;
pub mod ljpeg;
pub mod pcx;
pub mod png;
pub mod pnm;
pub mod webp;
pub mod qoi;
pub mod vbn;
pub mod xface;
pub mod xface_tables;
pub mod xwd;

pub use png::{decode_png, encode_png, PngDecoder, PngEncoder};
pub use webp::{
    decode_webp, WebpAnimDecoder, WebpAnimReader, WebpDecoder, WebpImage, WebpParser,
};

pub mod bmp;
pub mod gif;
pub mod wbmp;
pub mod jpeg2000;
pub mod tiff;
pub mod exr;
pub mod sgi;
pub mod sunrast;
pub mod xbm;
pub mod pixlet;

pub use bmp::{decode_bmp, encode_bmp, BmpDecoder, BmpEncoder};
pub use pixlet::{decode_pixlet, PixletDecoder};
pub use gif::{decode_gif, GifDecoder};
pub use sgi::SgiDecoder;
pub use aliaspix::AliasPixEncoder;
pub use dpx::DpxDecoder;
pub use dpx::DpxEncoder;
pub use jpegls::JpeglsEncoder;
pub use pcx::PcxDecoder;
pub use pnm::{PamEncoder, PnmDecoder, PnmEncoder};
pub use qoi::QoiEncoder;
pub use ljpeg::LjpegEncoder;
pub use vbn::VbnDecoder;
pub use wbmp::WbmpDecoder;
pub use xface::XfaceDecoder;
pub use xwd::XwdDecoder;
pub use sunrast::SunrastDecoder;
pub use xbm::XbmDecoder;
