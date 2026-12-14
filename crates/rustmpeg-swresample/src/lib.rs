//! `rustmpeg-swresample` â€” libswresample: sample-format conversion
//! (audioconvert matrix), channel rematrix, and resampling context.
//!
//! Format conversion is a literal port of `audioconvert.c`'s CONV_FUNC
//! table. The resampler core (Kaiser sinc / soxr shapes) is phased:
//! same-rate conversion is bit-exact today; rate conversion uses linear
//! interpolation pending the sinc wave (documented in `context.rs`).

#![forbid(unsafe_code)]

pub mod context;
pub mod convert;
pub mod rematrix;
pub mod resample;

pub use context::{channel_count, convert_packed, SwrContext, SWR_FLAG_RESAMPLE};
pub use convert::{convert_buffer, convert_sample, pair_supported, silence_byte};
pub use rematrix::{apply_matrix_f32, build_remix_matrix, default_matrix, normalize_matrix};
pub use resample::{
    output_sample_count, resample_planar, FilterType, SincResampler, SincResamplerConfig,
};
