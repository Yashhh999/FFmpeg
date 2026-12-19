//! RealVideo 1.0 / 2.0 decoder - port of `libavcodec/rv10.c`.
//!
//! The slice/MB machinery reuses the H.263 frame decoder (`h263_impl.rs`,
//! a port of `h263dec.c` + `ituh263dec.c`); `rv10.c` itself supplies the
//! RV picture headers, the RV DC VLC tables and the per-packet slice loop.
//!
//! Deliberate limits (documented like the H.263 module):
//! - `error_resilience.c` is not ported; clean streams decode bit-exactly.
//! - PB-frames (RV10) are rejected with `AVERROR_PATCHWELCOME`, as upstream.
//! - The RV20 resolution-change path reinitialises the frame context but
//!   drops the sample-aspect-ratio bookkeeping (AVFrame has no SAR here).

use crate::h263::H263Decoder;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_RV10, AV_CODEC_ID_RV20};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{AVFrame, AVPacket};

/// RV10/RV20 decoder (`ff_rv10_decoder` / `ff_rv20_decoder`).
pub struct Rv10Decoder {
    rv20: bool,
    inner: H263Decoder,
}

impl Default for Rv10Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Rv10Decoder {
    /// `AV_CODEC_ID_RV10` decoder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rv20: false,
            inner: H263Decoder::new_rv(false),
        }
    }

    /// `AV_CODEC_ID_RV20` decoder.
    #[must_use]
    pub fn new_rv20() -> Self {
        Self {
            rv20: true,
            inner: H263Decoder::new_rv(true),
        }
    }
}

impl Decoder for Rv10Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.inner.rv_open(par)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        self.inner.rv_send_packet(packet)
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        self.inner.receive_frame()
    }

    fn flush(&mut self) {
        self.inner.flush();
    }

    fn codec_id(&self) -> i32 {
        if self.rv20 {
            AV_CODEC_ID_RV20
        } else {
            AV_CODEC_ID_RV10
        }
    }

    fn name(&self) -> &'static str {
        if self.rv20 { "rv20" } else { "rv10" }
    }
}
