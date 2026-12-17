//! `opus_metadata` bitstream filter
//! (`libavcodec/bsf/opus_metadata.c`, release/9.1).
//!
//! Rewrites the output gain field of the Opus identification header:
//! `init` requires at least 19 bytes of extradata and stores the `gain`
//! option (an `int`, default 0, range `[-32768, 32767]`) as a little-endian
//! 16-bit value at extradata offset 16.  The packet filter is a plain
//! pass-through (`ff_bsf_get_packet_ref`).
//!
//! The C filter edits `AVBSFContext.par_out.extradata`; the shared
//! [`BitstreamFilter`] trait only carries `par_in`, so the rewritten
//! extradata is exposed through [`OpusMetadataBsf::extradata_out`].

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_OPUS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::averror, error::AVERROR_INVALIDDATA, AVPacket};

/// The `opus_metadata` bitstream filter.
#[derive(Debug, Clone, Default)]
pub struct OpusMetadataBsf {
    /// `gain` option (`int`, default 0): amplification is
    /// `pow(10, gain / (20 * 256))`.
    gain: i32,
    /// `AVBSFContext.par_out.extradata` after `init`.
    extradata_out: Vec<u8>,
}

impl OpusMetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `gain` option: value stored at extradata offset 16 (little-endian).
    #[must_use]
    pub fn gain(mut self, gain: i32) -> Self {
        self.gain = gain;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init` (the Opus
    /// identification header with the new gain patched in).
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }
}

impl BitstreamFilter for OpusMetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_OPUS {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        // opus_metadata_init:
        //   if (bsfc->par_out->extradata_size < 19)
        //       return AVERROR_INVALIDDATA;
        //   AV_WL16(bsfc->par_out->extradata + 16, s->gain);
        if par.extradata.len() < 19 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.extradata_out = par.extradata.clone();
        let gain = (self.gain as u32 & 0xFFFF) as u16; // AV_WL16 truncates
        self.extradata_out[16..18].copy_from_slice(&gain.to_le_bytes());
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        // .filter = ff_bsf_get_packet_ref: pass the packet through.
        Ok(Some(packet.clone()))
    }

    fn name(&self) -> &'static str {
        "opus_metadata"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AC3;

    fn par(extradata: &[u8]) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(1, AV_CODEC_ID_OPUS);
        p.extradata = extradata.to_vec();
        p
    }

    #[test]
    fn short_extradata_is_rejected() {
        let mut bsf = OpusMetadataBsf::new();
        assert_eq!(bsf.init(&par(&[0u8; 18])), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn gain_is_written_le16_and_truncated() {
        let mut ed = [0u8; 19];
        ed[16] = 0xAA;
        ed[17] = 0xBB;
        let mut bsf = OpusMetadataBsf::new().gain(0x12345);
        bsf.init(&par(&ed)).unwrap();
        assert_eq!(&bsf.extradata_out()[16..18], &[0x45, 0x23]);
        // Other bytes untouched.
        assert_eq!(bsf.extradata_out()[..16], ed[..16]);
    }

    #[test]
    fn negative_gain_wraps_like_av_wl16() {
        let mut bsf = OpusMetadataBsf::new().gain(-1000);
        bsf.init(&par(&[0u8; 19])).unwrap();
        assert_eq!(&bsf.extradata_out()[16..18], &(-1000i16).to_le_bytes());
    }

    #[test]
    fn packet_passes_through() {
        let mut bsf = OpusMetadataBsf::new();
        bsf.init(&par(&[0u8; 19])).unwrap();
        let pkt = AVPacket::new(&[1, 2, 3]);
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), pkt.data());
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = OpusMetadataBsf::new();
        let mut p = AVCodecParameters::new(1, AV_CODEC_ID_AC3);
        p.extradata = vec![0u8; 19];
        assert_eq!(bsf.init(&p), Err(averror(22)));
    }
}
