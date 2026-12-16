//! `dca_core` bitstream filter (`libavcodec/bsf/dca_core.c`, release/9.1).
//!
//! Strips DTS-HD extensions from DTS packets, keeping only the
//! backward-compatible core: the 14-bit frame size field of the DTS core
//! header is extracted and the packet is truncated to it.
//!
//! ```c
//! syncword = bytestream2_get_be32(&gb);
//! bytestream2_skip(&gb, 1);
//! switch (syncword) {
//! case DCA_SYNCWORD_CORE_BE:
//!     core_size = ((bytestream2_get_be24(&gb) >> 4) & 0x3fff) + 1;
//!     break;
//! }
//! if (core_size > 0 && core_size <= pkt->size)
//!     pkt->size = core_size;
//! ```
//!
//! Only the BE core sync word (`0x7FFE8001`) is recognised; packets that do
//! not start with it (LE / 14-bit cores, pure extension substreams, junk) and
//! packets shorter than the computed core size are passed through unchanged.
//! No CRC is involved - the C filter never validates the core CRC.
//!
//! The C `init` sets `par_out->profile = AV_PROFILE_UNKNOWN`; the shared
//! [`BitstreamFilter`] trait only carries `par_in`, so the resulting output
//! profile is exposed through [`DcaCoreBsf::profile_out`]. The codec-id check
//! (`AV_CODEC_ID_DTS`) mirrors the `codec_ids` list enforced by `av_bsf_init`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS;
use rustmpeg_codec_core::codec_par::{AV_PROFILE_UNKNOWN, AVCodecParameters};
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, error::averror};

/// `DCA_SYNCWORD_CORE_BE` (`libavcodec/dca_syncwords.h`).
const DCA_SYNCWORD_CORE_BE: u32 = 0x7FFE_8001;

/// The `dca_core` bitstream filter.
#[derive(Debug, Clone)]
pub struct DcaCoreBsf {
    profile_out: i32,
}

impl Default for DcaCoreBsf {
    fn default() -> Self {
        Self {
            profile_out: AV_PROFILE_UNKNOWN,
        }
    }
}

impl DcaCoreBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVBSFContext.par_out.profile` after `init` (always
    /// `AV_PROFILE_UNKNOWN`; there is no `par_out` in the shared trait).
    #[must_use]
    pub fn profile_out(&self) -> i32 {
        self.profile_out
    }
}

impl BitstreamFilter for DcaCoreBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_DTS {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        // dca_core_init: ctx->par_out->profile = AV_PROFILE_UNKNOWN;
        self.profile_out = AV_PROFILE_UNKNOWN;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        let syncword = crate::rb32(data);
        // bytestream2_skip(&gb, 1) only advances the read position; the
        // following bytestream2_get_be24 is emulated by rb24 over data[5..]
        // (zero-filled past the end, like the checked bytestream reader).
        let mut core_size = 0usize;
        if syncword == DCA_SYNCWORD_CORE_BE {
            let size_field = crate::rb24(data.get(5..).unwrap_or(&[]));
            core_size = (((size_field >> 4) & 0x3fff) + 1) as usize;
        }

        if core_size > 0 && core_size <= data.len() {
            Ok(Some(crate::packet_with_data(
                packet,
                data[..core_size].to_vec(),
            )))
        } else {
            Ok(Some(packet.clone()))
        }
    }

    fn name(&self) -> &'static str {
        "dca_core"
    }
}
