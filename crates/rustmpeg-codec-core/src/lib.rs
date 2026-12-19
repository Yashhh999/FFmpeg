//! `rustmpeg-codec-core` â€” libavcodec core surface: codec IDs, stream
//! parameters, and the send/receive Decoder/Encoder/Parser/BSF traits
//! with a first-match registry (mirroring `avcodec_find_decoder/encoder`).
//!
//! Concrete codecs live in the sharded `rustmpeg-codecs-*` crates.

#![forbid(unsafe_code)]

pub mod avcodec;
pub mod bsf;
pub mod codec_desc;
pub mod codec_id;
pub mod codec_par;
pub mod decode;
pub mod encode;
pub mod hashtable;
pub mod mpeg4audio;
pub mod options;
pub mod packet;
pub mod parser;
pub mod profiles;
pub mod traits;
pub mod utils;

pub use codec_desc::{
    avcodec_descriptor_get, avcodec_descriptor_get_by_name, avcodec_descriptor_next,
    avcodec_get_name, avcodec_get_type, avcodec_profile_name, AVCodecDescriptor,
    CODEC_DESCRIPTORS,
};
pub use avcodec::{
    avcodec_alloc_context3, avcodec_close, avcodec_find_decoder, avcodec_find_decoder_by_name,
    avcodec_find_encoder, avcodec_find_encoder_by_name, avcodec_flush_buffers, avcodec_free_context,
    avcodec_is_open, avcodec_open2, avcodec_parameters_from_context,
    avcodec_parameters_to_context, avcodec_receive_frame, avcodec_receive_packet,
    avcodec_send_frame, avcodec_send_packet, ff_codec_close, AVCodec, AVCodecContext,
    AVCodecHandle, AVCodecInstance, AVCodecInternal, AVCodecKind,
};
pub use options::{avcodec_get_class, avcodec_options, CtxField};
pub use profiles::AVProfile;
pub use codec_par::{ChannelLayout, AVCodecParameters};
pub use traits::{
    BitstreamFilter, CodecRegistry, Decoder, Encoder, IdentityPcmDecoder, IdentityPcmEncoder,
    Parser, AVERROR_EAGAIN,
};
