//! `rustmpeg-swresample` - libswresample: sample-format conversion
//! (audioconvert), channel rematrix, dither/noise shaping and the
//! polyphase resampler. Literal ports of release/9.1 C sources; the scalar
//! C kernels are reproduced bit-exactly (no SIMD).
//!
//! Modules mirror the C files:
//! - [`convert`] - `audioconvert.c`, `dsd2pcm.c`
//! - [`rematrix`] - `rematrix.c`
//! - [`dither`] - `dither.c`, `noise_shaping_data.c`
//! - [`resample`] / [`resample_dsp`] - `resample.c`, `resample_template.c`
//! - [`context`] - `swresample.c`, `options.c`
//! - [`channel_layout`] - the `libavutil/channel_layout.c` subset used here

#![forbid(unsafe_code)]
// Literal C ports: casts, magic constants and repeated small helpers are
// inherent to matching the reference bit-for-bit.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::wildcard_imports,
    clippy::doc_markdown,
    clippy::manual_div_ceil,
    clippy::items_after_statements,
    clippy::float_cmp,
    clippy::if_same_then_else
)]

pub mod channel_layout;
pub mod context;
pub mod convert;
pub mod dither;
pub mod rematrix;
pub mod resample;
pub mod resample_dsp;

pub use context::{channel_count, convert_packed, SwrContext, SWR_FLAG_RESAMPLE};
pub use convert::{convert_buffer, convert_sample, pair_supported, silence_byte};
pub use resample::{FilterBank, FilterType, ResampleContext, ResampleParams};
