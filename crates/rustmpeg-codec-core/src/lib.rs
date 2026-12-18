//! `rustmpeg-codec-core` â€” libavcodec core surface: codec IDs, stream
//! parameters, and the send/receive Decoder/Encoder/Parser/BSF traits
//! with a first-match registry (mirroring `avcodec_find_decoder/encoder`).
//!
//! Concrete codecs live in the sharded `rustmpeg-codecs-*` crates.

#![forbid(unsafe_code)]

pub mod codec_desc;
pub mod codec_id;
pub mod codec_par;
pub mod profiles;
pub mod traits;

pub use codec_desc::{
    avcodec_descriptor_get, avcodec_descriptor_get_by_name, avcodec_descriptor_next,
    avcodec_get_name, avcodec_get_type, avcodec_profile_name, AVCodecDescriptor,
    CODEC_DESCRIPTORS,
};
pub use profiles::AVProfile;
pub use codec_par::{ChannelLayout, AVCodecParameters};
pub use traits::{
    BitstreamFilter, CodecRegistry, Decoder, Encoder, IdentityPcmDecoder, IdentityPcmEncoder,
    Parser, AVERROR_EAGAIN,
};
