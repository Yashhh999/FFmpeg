//! `chomp` bitstream filter (`libavcodec/bsf/chomp.c`).
//!
//! Removes a string of NUL bytes from the end of a packet:
//!
//! ```c
//! while (pkt->size > 0 && !pkt->data[pkt->size - 1])
//!     pkt->size--;
//! ```
//!
//! Upstream only shrinks the packet size in place; every other field (and the
//! side data) is left untouched. The Rust packet model has no separate size
//! field, so the trimmed payload is materialized when (and only when) bytes
//! were actually dropped; otherwise the packet is passed through sharing the
//! original buffer.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::AVPacket;

/// The `chomp` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct ChompBsf;

impl ChompBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BitstreamFilter for ChompBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        let mut size = data.len();
        while size > 0 && data[size - 1] == 0 {
            size -= 1;
        }
        if size == data.len() {
            Ok(Some(packet.clone()))
        } else {
            Ok(Some(crate::packet_with_data(packet, data[..size].to_vec())))
        }
    }

    fn name(&self) -> &'static str {
        "chomp"
    }
}
