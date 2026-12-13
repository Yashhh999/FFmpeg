//! `rustmpeg-codecs-image` — image codecs (PNG).

#![forbid(unsafe_code)]

pub mod png;

pub use png::{decode_png, encode_png, PngDecoder, PngEncoder};
