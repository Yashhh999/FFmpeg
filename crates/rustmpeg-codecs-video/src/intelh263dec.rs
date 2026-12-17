//! Intel H.263 decoder (`AV_CODEC_ID_H263I`).
//!
//! Literal port of FFmpeg release/9.1 `libavcodec/intelh263dec.c`.
//!
//! Upstream, `intelh263dec.c` only provides
//! `ff_intel_h263_decode_picture_header`; `ff_h263_decode_init` /
//! `ff_h263_decode_frame` come from `h263dec.c`. The H.263 decode core
//! already lives in [`crate::h263`] (`h263_impl.rs`), so this file is the
//! codec-facing wrapper and the picture-header parser is
//! `State::decode_picture_header_intel` next to the standard
//! `ff_h263_decode_picture_header` port (the decoder state is private to
//! that module).
//!
//! Behavioural notes carried over from the C header parser:
//! - 8-byte packets (exactly 64 bits left) are dummy frames and produce no
//!   output frame (`FRAME_SKIPPED`).
//! - free-format pictures (`format == 0` or `6` on the first field,
//!   `format == 0` or `7` on the second) are rejected.
//! - the extended header path does not set width/height; they stay at the
//!   container-provided values (unless a previous frame changed them).
//! - `sample_aspect_ratio` is parsed but not attached to frames (the
//!   rustmpeg `AVFrame` has no SAR field) - display-only metadata.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H263I;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{AVFrame, AVPacket};

use crate::h263::H263Decoder;

/// Intel H.263 decoder.
pub struct H263iDecoder {
    inner: H263Decoder,
}

impl Default for H263iDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H263iDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: H263Decoder::new_intel(),
        }
    }
}

impl Decoder for H263iDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.inner.open(par)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        self.inner.send_packet(packet)
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        self.inner.receive_frame()
    }

    fn flush(&mut self) {
        self.inner.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H263I
    }

    fn name(&self) -> &'static str {
        "h263i"
    }
}
