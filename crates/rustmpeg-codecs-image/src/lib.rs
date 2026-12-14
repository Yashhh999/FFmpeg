//! `rustmpeg-codecs-image` — image codecs (PNG).

#![forbid(unsafe_code)]

pub mod png;

pub use png::{decode_png, encode_png, PngDecoder, PngEncoder};

pub mod bmp;
pub mod gif;

pub use bmp::{decode_bmp, BmpDecoder};
pub use gif::{decode_gif, GifDecoder};
