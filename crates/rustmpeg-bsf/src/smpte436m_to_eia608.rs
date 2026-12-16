//! `smpte436m_to_eia608` bitstream filter
//! (`libavcodec/bsf/smpte436m_to_eia608.c`, release/9.1).
//!
//! Unwraps a SMPTE 436M ANC frame into EIA-608/CTA-708 triples: every ANC
//! packet in the frame is decoded from SMPTE 291M 8-bit form and its CDP is
//! parsed for the cc_data section. The first ANC packet carrying CTA-708
//! data produces one output packet (a single input packet may therefore
//! yield at most one output packet); packets that carry none are consumed
//! with no output (`AVERROR(EAGAIN)` upstream, `Ok(None)` here).
//!
//! `par_out` becomes `AVMEDIA_TYPE_SUBTITLE`/`AV_CODEC_ID_EIA_608`
//! (`output_codec_id`). Input codec must be `AV_CODEC_ID_SMPTE_436M_ANC`,
//! else `AVERROR(EINVAL)`.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_EIA_608, AV_CODEC_ID_SMPTE_436M_ANC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{AVPacket, error::averror};

use crate::smpte_436m::{
    Anc8bit, anc_8bit_decode, anc_8bit_extract_cta_708, anc_iter_init,
};

/// The `smpte436m_to_eia608` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct Smpte436mToEia608Bsf;

impl Smpte436mToEia608Bsf {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// `AVBSFContext.par_out.codec_id` after `init`.
    #[must_use]
    pub fn output_codec_id(&self) -> i32 {
        AV_CODEC_ID_EIA_608
    }

    /// `AVBSFContext.par_out.codec_type` after `init`
    /// (`AVMEDIA_TYPE_SUBTITLE`).
    #[must_use]
    pub fn output_codec_type(&self) -> i32 {
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_SUBTITLE
    }
}

impl BitstreamFilter for Smpte436mToEia608Bsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_SMPTE_436M_ANC {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut iter = anc_iter_init(packet.data())?;
        loop {
            match iter.next() {
                Ok(Some(coded_anc)) => {
                    let mut anc = Anc8bit::default();
                    let ret = anc_8bit_decode(
                        &mut anc,
                        coded_anc.payload_sample_coding,
                        coded_anc.payload_sample_count,
                        &coded_anc.payload,
                    );
                    if ret < 0 {
                        return Err(ret);
                    }
                    match anc_8bit_extract_cta_708(&anc, None) {
                        Err(e) if e == AVERROR_EAGAIN => continue,
                        Err(e) => return Err(e),
                        Ok(cc_count) => {
                            let mut out = vec![0u8; 3 * cc_count as usize];
                            // verified it won't fail by running it above
                            let ret = anc_8bit_extract_cta_708(&anc, Some(&mut out));
                            debug_assert!(ret.is_ok());
                            return Ok(Some(crate::packet_with_data(packet, out)));
                        }
                    }
                }
                // AVERROR_EOF: nothing extractable in this packet.
                Ok(None) => return Ok(None),
                Err(e) => return Err(e),
            }
        }
    }

    fn name(&self) -> &'static str {
        "smpte436m_to_eia608"
    }
}
