//! `imxdump` bitstream filter
//! (`libavcodec/bsf/imx_dump_header.c`, release/9.1).
//!
//! Modifies the MPEG-2 bitstream so it fits in mov and can be decoded by the
//! Final Cut Pro decoder: every packet is prefixed with the 16-byte MXF
//! essence element key, a `0x83` KLV BER long-form length byte and the
//! 24-bit big-endian packet size, followed by the original payload:
//!
//! ```text
//! 06 0e 2b 34 01 02 01 01 0d 01 03 01 05 01 01 00 83 <size:24> <payload>
//! ```
//!
//! The filter accepts only `AV_CODEC_ID_MPEG2VIDEO` (`codec_ids` list in C,
//! checked by `av_bsf_init`; enforced in [`BitstreamFilter::init`] here).
//! `bytestream_put_be24` truncates the size to 24 bits while the allocated
//! packet is still `size + 20` bytes, exactly like upstream.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG2VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, error::averror};

/// MXF essence element key written in front of every packet.
const IMX_HEADER: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x05, 0x01, 0x01, 0x00,
];

/// The `imxdump` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct ImxDumpHeaderBsf;

impl ImxDumpHeaderBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BitstreamFilter for ImxDumpHeaderBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // codec_ids = { AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE }
        if par.codec_id != AV_CODEC_ID_MPEG2VIDEO {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let size = packet.size();
        let mut data = Vec::with_capacity(size + 20);
        data.extend_from_slice(&IMX_HEADER);
        data.push(0x83); // KLV BER long form
        // bytestream_put_be24: the low 24 bits of the (int) size.
        data.push((size >> 16) as u8);
        data.push((size >> 8) as u8);
        data.push(size as u8);
        data.extend_from_slice(packet.data());
        Ok(Some(crate::packet_with_data(packet, data)))
    }

    fn name(&self) -> &'static str {
        "imxdump"
    }
}
