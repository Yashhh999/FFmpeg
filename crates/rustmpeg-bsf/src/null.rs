//! `null` bitstream filter (`libavcodec/bsf/null.c`).
//!
//! Passes the input through unchanged (`filter = ff_bsf_get_packet_ref`).
//! There are no private options; the generic BSF "eof_action" option is not
//! part of the filter itself and this trait has no option plumbing, so the
//! default (pass) behavior is what is modeled.

use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::AVPacket;

/// The `null` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullBsf;

impl NullBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BitstreamFilter for NullBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        // ff_bsf_get_packet_ref: move the reference through untouched.
        Ok(Some(packet.clone()))
    }

    fn name(&self) -> &'static str {
        "null"
    }
}
