//! `ahx_to_mp2` bitstream filter (`libavcodec/bsf/ahx_to_mp2.c`, release/9.1).
//!
//! Converts AHX packets into fixed-size MP2 packets.  The C filter never
//! touches the payload bytes themselves: it only grows every packet shorter
//! than 1044 bytes to exactly 1044 bytes, zero-filling the tail:
//!
//! ```c
//! if (pkt->size < 1044) {
//!     int original_size = pkt->size;
//!     ret = av_grow_packet(pkt, 1044-pkt->size);
//!     ...
//!     memset(pkt->data + original_size, 0, 1044 - original_size);
//! }
//! ```
//!
//! `init` also sets `par_out->codec_id = AV_CODEC_ID_MP2`; the shared
//! [`BitstreamFilter`] trait has no `par_out`, so the result is exposed
//! through [`AhxToMp2Bsf::codec_id_out`].

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MP2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::AVPacket;

/// `pkt->size < 1044` threshold in the C filter.
pub const AHX_TO_MP2_PACKET_SIZE: usize = 1044;

/// The `ahx_to_mp2` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct AhxToMp2Bsf;

impl AhxToMp2Bsf {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// `AVBSFContext.par_out.codec_id` after `init`
    /// (`AV_CODEC_ID_MP2`; there is no `par_out` in the shared trait).
    #[must_use]
    pub const fn codec_id_out(&self) -> i32 {
        AV_CODEC_ID_MP2
    }
}

impl BitstreamFilter for AhxToMp2Bsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // ahx_to_mp2_init: ctx->par_out->codec_id = AV_CODEC_ID_MP2;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        if data.len() >= AHX_TO_MP2_PACKET_SIZE {
            // av_grow_packet is a no-op; the packet is passed through as is.
            return Ok(Some(packet.clone()));
        }
        // av_grow_packet + memset of the new area: the original bytes are
        // preserved and the tail is zero-filled to 1044 bytes.
        let mut out = Vec::with_capacity(AHX_TO_MP2_PACKET_SIZE);
        out.extend_from_slice(data);
        out.resize(AHX_TO_MP2_PACKET_SIZE, 0);
        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "ahx_to_mp2"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_short_packets_and_passes_long_ones() {
        let mut bsf = AhxToMp2Bsf::new();
        bsf.init(&AVCodecParameters::new(1, 0)).unwrap();

        let short = AVPacket::new(&[1, 2, 3]);
        let out = bsf.filter(&short).unwrap().unwrap();
        assert_eq!(out.data().len(), 1044);
        assert_eq!(&out.data()[..3], &[1, 2, 3]);
        assert!(out.data()[3..].iter().all(|&b| b == 0));

        let long = vec![7u8; 2000];
        let pkt = AVPacket::new(&long);
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), &long[..]);
    }
}
