//! `rustmpeg-codecs-image` — image codecs (PNG).

#![forbid(unsafe_code)]

pub mod png;

pub use png::{decode_png, encode_png, PngDecoder, PngEncoder};

pub mod bmp;
pub mod gif;
pub mod sgi;
pub mod sunrast;
pub mod xbm;

pub use bmp::{decode_bmp, BmpDecoder};
pub use gif::{decode_gif, GifDecoder};
pub use sgi::SgiDecoder;
pub use sunrast::SunrastDecoder;
pub use xbm::XbmDecoder;
