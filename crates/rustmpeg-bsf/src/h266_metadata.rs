//! `vvc_metadata` bitstream filter (`libavcodec/bsf/h266_metadata.c`,
//! release/9.1).
//!
//! Inserts or removes the Access Unit Delimiter NAL unit of every VVC access
//! unit.  On insertion the AUD is derived from the access unit:
//! `aud_pic_type` from the slice types (I = 0, P = 1, B = 2),
//! `aud_irap_or_gdr_flag` from the picture header's
//! `ph_gdr_or_irap_pic_flag`, and the NAL header layer/temporal ids from the
//! slices (temporal id = the minimum over the units).
//!
//! The `aud` option uses the `BSF_ELEMENT_*` values: `pass` (0, default),
//! `insert` (1), `remove` (2).
//!
//! Extradata is run through the same CBS path in `init` and the rewritten
//! Annex B extradata is exposed through
//! [`H266MetadataBsf::extradata_out`] (`AVBSFContext.par_out.extradata`).
//!
//! The CBS subset is in [`crate::h266_cbs`]; see its documentation for the
//! ported syntax and the documented limits (single-layer streams, raw-carried
//! non-parameter-set payloads).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::h264_cbs::{CbsWriter, write_rbsp_trailing_bits};
use crate::h266_cbs::{
    H266Cbs, H266Ph, H266Unit, VVC_AUD_NUT, VVC_PH_NUT, VVC_SLICE_TYPE_B, VVC_SLICE_TYPE_P,
    is_slice,
};

/// `BSF_ELEMENT_*` (`libavcodec/cbs_bsf.h`).
pub mod bsf_element {
    pub const PASS: i32 = 0;
    pub const INSERT: i32 = 1;
    pub const REMOVE: i32 = 2;
}

/// The AUD NAL content written by `cbs_h266_write_aud`.
#[derive(Clone, Copy, Debug, Default)]
struct H266Aud {
    layer_id: u8,
    temporal_id_plus1: u8,
    aud_irap_or_gdr_flag: u8,
    aud_pic_type: u8,
}

/// `cbs_h266_write_aud`.
fn write_aud(aud: &H266Aud) -> Result<Vec<u8>, i32> {
    let mut w = CbsWriter::new();

    // nal_unit_header(expected_nal_unit_type = VVC_AUD_NUT)
    w.fixed(1, 0)?; // forbidden_zero_bit
    w.flag(0)?; // nuh_reserved_zero_bit
    w.u(6, u32::from(aud.layer_id), 0, 55)?;
    w.u(5, VVC_AUD_NUT, VVC_AUD_NUT, VVC_AUD_NUT)?;
    w.u(3, u32::from(aud.temporal_id_plus1), 1, 7)?;

    w.flag(aud.aud_irap_or_gdr_flag)?;
    w.u(3, u32::from(aud.aud_pic_type), 0, 2)?;

    write_rbsp_trailing_bits(&mut w)?;

    Ok(w.into_bytes())
}

/// `CodedBitstreamUnit` types that have a content structure for H.266
/// (`cbs_h266_unit_types`): used for the `if (!nal) continue` check of the
/// update function.
fn has_content(type_: u32) -> bool {
    matches!(
        type_,
        12..=20 // OPI, DCI, VPS, SPS, PPS, APS, PH, AUD
            | 23 | 24 // prefix/suffix SEI
    ) || (0..=3).contains(&type_)
        || (7..=10).contains(&type_)
}


/// The `vvc_metadata` bitstream filter.
#[derive(Debug, Clone)]
pub struct H266MetadataBsf {
    aud: i32,
    cbs: H266Cbs,
    extradata_out: Vec<u8>,
}

impl Default for H266MetadataBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl H266MetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            aud: bsf_element::PASS,
            cbs: H266Cbs::default(),
            extradata_out: Vec::new(),
        }
    }

    /// `aud` option (`bsf_element::*`).
    #[must_use]
    pub fn aud(mut self, value: i32) -> Self {
        self.aud = value;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `h266_metadata_update_fragment` (`pkt_present` = the `pkt` argument).
    fn update_fragment(&mut self, units: &mut Vec<H266Unit>, pkt_present: bool) -> Result<(), i32> {
        // If an AUD is present, it must be the first NAL unit.
        if !units.is_empty() && units[0].type_ == VVC_AUD_NUT {
            if self.aud == bsf_element::REMOVE {
                units.remove(0);
            }
        } else if pkt_present && self.aud == bsf_element::INSERT {
            let mut pic_type = 0u8;
            let mut temporal_id: i32 = 8;
            let mut layer_id = 0u8;
            let mut first_slice = false;
            let mut ph: Option<H266Ph> = None;

            for unit in units.iter() {
                if !has_content(unit.type_) {
                    continue;
                }
                if i32::from(unit.temporal_id_plus1) < temporal_id + 1 {
                    temporal_id = i32::from(unit.temporal_id_plus1) - 1;
                }

                if unit.type_ == VVC_PH_NUT {
                    if let Some(p) = unit.ph {
                        ph = Some(p);
                    }
                } else if is_slice(unit.type_) {
                    let Some(slice) = unit.slice else {
                        continue;
                    };
                    layer_id = unit.layer_id;
                    if slice.sh_slice_type == VVC_SLICE_TYPE_B && pic_type < 2 {
                        pic_type = 2;
                    }
                    if slice.sh_slice_type == VVC_SLICE_TYPE_P && pic_type < 1 {
                        pic_type = 1;
                    }
                    if !first_slice {
                        first_slice = true;
                        if slice.sh_picture_header_in_slice_header_flag != 0 {
                            ph = Some(slice.sh_picture_header);
                        } else if ph.is_none() {
                            break;
                        }
                    }
                }
            }

            let Some(ph) = ph else {
                // "no available picture header"
                return Err(AVERROR_INVALIDDATA);
            };

            let aud = H266Aud {
                layer_id,
                temporal_id_plus1: (temporal_id + 1) as u8,
                aud_irap_or_gdr_flag: ph.ph_gdr_or_irap_pic_flag,
                aud_pic_type: pic_type,
            };

            let data = write_aud(&aud)?;
            units.insert(
                0,
                H266Unit {
                    type_: VVC_AUD_NUT,
                    layer_id: aud.layer_id,
                    temporal_id_plus1: aud.temporal_id_plus1,
                    data,
                    ph: None,
                    slice: None,
                },
            );
        }

        Ok(())
    }
}

impl BitstreamFilter for H266MetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_VVC {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        // Fresh CBS contexts (ff_cbs_init in C).
        self.cbs = H266Cbs::default();
        // AVBSFContext.par_out starts as a copy of par_in.
        self.extradata_out = par.extradata.clone();

        if !par.extradata.is_empty() {
            let mut units = self.cbs.read_fragment(&par.extradata, true)?;
            self.update_fragment(&mut units, false)?;
            self.extradata_out = self.cbs.write_fragment(&units);
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data.
        if let Some(side_data) = crate::get_side_data(&pkt, crate::AV_PKT_DATA_NEW_EXTRADATA) {
            let side_data = side_data.to_vec();
            let mut units = self.cbs.read_fragment(&side_data, true)?;
            self.update_fragment(&mut units, false)?;
            let rewritten = self.cbs.write_fragment(&units);
            pkt.side_data
                .push((crate::AV_PKT_DATA_NEW_EXTRADATA, rewritten));
        }

        let mut units = self.cbs.read_fragment(pkt.data(), false)?;
        if units.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.update_fragment(&mut units, true)?;
        let out = self.cbs.write_fragment(&units);
        Ok(Some(crate::packet_with_data(&pkt, out)))
    }

    fn name(&self) -> &'static str {
        "vvc_metadata"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC};

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = H266MetadataBsf::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
        assert_eq!(bsf.init(&par), Err(averror(22)));
    }

    #[test]
    fn empty_packet_is_rejected() {
        let mut bsf = H266MetadataBsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC))
            .unwrap();
        assert_eq!(
            bsf.filter(&AVPacket::new(&[])).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn aud_remove_without_aud_is_a_no_op() {
        // A filler-data NAL (type 25): raw-carried, never an AUD.
        let mut bsf = H266MetadataBsf::new().aud(bsf_element::REMOVE);
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC))
            .unwrap();
        let input = [0, 0, 0, 1, 0x00, 0xC9, 0x80];
        let out = bsf.filter(&AVPacket::new(&input)).unwrap().unwrap();
        assert_eq!(out.data(), input.as_slice());
    }

    #[test]
    fn aud_insert_without_picture_header_errors() {
        // A slice with sh_picture_header_in_slice_header_flag = 0 and no PH
        // in the context: the C code logs "no available picture header".
        let mut bsf = H266MetadataBsf::new().aud(bsf_element::INSERT);
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC))
            .unwrap();
        let input = [0, 0, 0, 1, 0x00, 0x0A, 0x00, 0x80];
        assert_eq!(
            bsf.filter(&AVPacket::new(&input)).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }
}
