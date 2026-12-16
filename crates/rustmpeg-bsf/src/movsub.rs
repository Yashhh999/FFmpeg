//! `text2movsub` / `mov2textsub` bitstream filters
//! (`libavcodec/bsf/movsub.c`, release/9.1).
//!
//! QuickTime/mov subtitle payloads are length-prefixed with a big-endian
//! 16-bit size; the two filters convert between that container form and the
//! bare text form:
//!
//! * [`Text2MovSubBsf`] (`text2movsub`): prepends the 16-bit size of the
//!   input payload. Fails with `AVERROR_INVALIDDATA` when the payload is
//!   larger than `0xffff`.
//! * [`Mov2TextSubBsf`] (`mov2textsub`): drops the first two bytes and keeps
//!   `min(size - 2, AV_RB16(data))` bytes. Fails with
//!   `AVERROR_INVALIDDATA` when the packet is shorter than two bytes.
//!
//! Both keep every packet property (`av_packet_copy_props`); the payload is
//! rebuilt as a new packet here instead of shifting the C data pointer.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, error::AVERROR_INVALIDDATA};

/// The `text2movsub` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct Text2MovSubBsf;

impl Text2MovSubBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BitstreamFilter for Text2MovSubBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let size = packet.size();
        if size > 0xffff {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut data = Vec::with_capacity(size + 2);
        // AV_WB16(out->data, in->size)
        data.extend_from_slice(&(size as u16).to_be_bytes());
        data.extend_from_slice(packet.data());
        Ok(Some(crate::packet_with_data(packet, data)))
    }

    fn name(&self) -> &'static str {
        "text2movsub"
    }
}

/// The `mov2textsub` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct Mov2TextSubBsf;

impl Mov2TextSubBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BitstreamFilter for Mov2TextSubBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        // pkt->size = FFMIN(pkt->size - 2, AV_RB16(pkt->data)); pkt->data += 2;
        let declared = crate::rb16(data) as usize;
        let size = (data.len() - 2).min(declared);
        Ok(Some(crate::packet_with_data(
            packet,
            data[2..2 + size].to_vec(),
        )))
    }

    fn name(&self) -> &'static str {
        "mov2textsub"
    }
}
