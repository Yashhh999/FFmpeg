//! `rustmpeg-codec-core` â€” libavcodec core surface: codec IDs, stream
//! parameters, and the send/receive Decoder/Encoder/Parser/BSF traits
//! with a first-match registry (mirroring `avcodec_find_decoder/encoder`).
//!
//! Concrete codecs live in the sharded `rustmpeg-codecs-*` crates.

#![forbid(unsafe_code)]

pub mod codec_id;
pub mod codec_par;
pub mod traits;

pub use codec_par::{ChannelLayout, AVCodecParameters};
pub use traits::{
    BitstreamFilter, CodecRegistry, Decoder, Encoder, IdentityPcmDecoder, IdentityPcmEncoder,
    Parser, AVERROR_EAGAIN,
};
