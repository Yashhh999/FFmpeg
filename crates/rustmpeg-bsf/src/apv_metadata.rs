//! `apv_metadata` bitstream filter (`libavcodec/bsf/apv_metadata.c`,
//! release/9.1).
//!
//! A `CBSBSFType` over the APV Coded Bitstream layer: every packet is read
//! into a fragment, the frame headers (and optionally the filler) are
//! rewritten, and the fragment is serialised again.
//!
//! Options (same defaults/ranges as the C `AVOption` table):
//! * `color_primaries`, `transfer_characteristics`, `matrix_coefficients`
//!   (default -1, range -1..255): when any of them is >= 0 the frame header's
//!   `color_description_present_flag` is set and the given values replace the
//!   stream ones;
//! * `full_range_flag` (default -1, range -1..1);
//! * `delete_filler` (default 0, range 0..1): removes filler PBUs, the filler
//!   at the end of frame / AU information / metadata PBUs, the dummy bytes
//!   trailing tile data and the filler metadata payloads (a metadata PBU that
//!   only contained filler payloads is dropped entirely).
//!
//! The `par_out.extradata` produced by `init` is exposed through
//! [`ApvMetadataBsf::extradata_out`] (the shared trait has no `par_out`).
//!
//! Documented limits: exactly like the C generic CBS filter, extradata is
//! ignored by the APV splitter (an empty fragment is written back, i.e. the
//! 4-byte `aPv1` signature when the input had extradata), and unit data bit
//! padding is not propagated past the assembled packet.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::apv_cbs::{
    APV_METADATA_FILLER, APV_PBU_ACCESS_UNIT_INFORMATION, APV_PBU_ALPHA_FRAME, APV_PBU_DEPTH_FRAME,
    APV_PBU_FILLER, APV_PBU_METADATA, APV_PBU_NON_PRIMARY_FRAME, APV_PBU_PREVIEW_FRAME,
    APV_PBU_PRIMARY_FRAME, ApvCbsContext, ApvUnit, ApvUnitContent, assemble_fragment, read_unit,
    split_fragment, write_unit,
};
use crate::{AV_PKT_DATA_NEW_EXTRADATA, get_side_data, packet_with_data};

/// The `apv_metadata` bitstream filter.
#[derive(Clone, Debug)]
pub struct ApvMetadataBsf {
    /// `color_primaries` option (-1 = keep).
    pub color_primaries: i32,
    /// `transfer_characteristics` option (-1 = keep).
    pub transfer_characteristics: i32,
    /// `matrix_coefficients` option (-1 = keep).
    pub matrix_coefficients: i32,
    /// `full_range_flag` option (-1 = keep).
    pub full_range_flag: i32,
    /// `delete_filler` option.
    pub delete_filler: i32,

    ctx: ApvCbsContext,
    extradata_out: Vec<u8>,
}

impl Default for ApvMetadataBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl ApvMetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            color_primaries: -1,
            transfer_characteristics: -1,
            matrix_coefficients: -1,
            full_range_flag: -1,
            delete_filler: 0,
            ctx: ApvCbsContext::default(),
            extradata_out: Vec::new(),
        }
    }

    /// `color_primaries` option (range -1..255).
    #[must_use]
    pub fn color_primaries(mut self, v: i32) -> Self {
        self.color_primaries = v;
        self
    }

    /// `transfer_characteristics` option (range -1..255).
    #[must_use]
    pub fn transfer_characteristics(mut self, v: i32) -> Self {
        self.transfer_characteristics = v;
        self
    }

    /// `matrix_coefficients` option (range -1..255).
    #[must_use]
    pub fn matrix_coefficients(mut self, v: i32) -> Self {
        self.matrix_coefficients = v;
        self
    }

    /// `full_range_flag` option (range -1..1).
    #[must_use]
    pub fn full_range_flag(mut self, v: i32) -> Self {
        self.full_range_flag = v;
        self
    }

    /// `delete_filler` option (0 or 1).
    #[must_use]
    pub fn delete_filler(mut self, v: i32) -> Self {
        self.delete_filler = v;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `apv_metadata_update_frame_header`.
    fn update_frame_header(&self, hdr: &mut crate::apv_cbs::ApvFrameHeader) {
        if self.color_primaries >= 0
            || self.transfer_characteristics >= 0
            || self.matrix_coefficients >= 0
            || self.full_range_flag >= 0
        {
            hdr.color_description_present_flag = 1;

            if self.color_primaries >= 0 {
                hdr.color_primaries = self.color_primaries as u8;
            }
            if self.transfer_characteristics >= 0 {
                hdr.transfer_characteristics = self.transfer_characteristics as u8;
            }
            if self.matrix_coefficients >= 0 {
                hdr.matrix_coefficients = self.matrix_coefficients as u8;
            }
            if self.full_range_flag >= 0 {
                hdr.full_range_flag = self.full_range_flag as u8;
            }
        }
    }

    /// `apv_metadata_update_fragment`.
    fn update_fragment(&mut self, frag: &mut Vec<ApvUnit>) {
        for unit in frag.iter_mut() {
            if unit.type_ == APV_PBU_PRIMARY_FRAME {
                if let ApvUnitContent::Frame(frame) = &mut unit.content {
                    self.update_frame_header(&mut frame.frame_header);
                }
            }
        }

        if self.delete_filler != 0 {
            let mut i = frag.len() as i64 - 1;
            while i >= 0 {
                let idx = i as usize;
                let mut delete = false;
                match frag[idx].type_ {
                    APV_PBU_FILLER => delete = true,
                    t if t == APV_PBU_PRIMARY_FRAME
                        || t == APV_PBU_NON_PRIMARY_FRAME
                        || t == APV_PBU_PREVIEW_FRAME
                        || t == APV_PBU_DEPTH_FRAME
                        || t == APV_PBU_ALPHA_FRAME =>
                    {
                        if let ApvUnitContent::Frame(frame) = &mut frag[idx].content {
                            frame.filler.filler_size = 0;
                            for t in 0..self.ctx.num_tiles as usize {
                                frame.tile[t].tile_dummy_byte.clear();
                            }
                        }
                    }
                    APV_PBU_ACCESS_UNIT_INFORMATION => {
                        if let ApvUnitContent::AuInfo(info) = &mut frag[idx].content {
                            info.filler.filler_size = 0;
                        }
                    }
                    APV_PBU_METADATA => {
                        if let ApvUnitContent::Metadata(md) = &mut frag[idx].content {
                            let mut k = 0usize;
                            md.filler.filler_size = 0;
                            for j in 0..md.metadata_count as usize {
                                if md.payloads[j].payload_type == APV_METADATA_FILLER {
                                    // Drop this payload.
                                } else {
                                    if k < j {
                                        md.payloads[k] = md.payloads[j].clone();
                                    }
                                    k += 1;
                                }
                            }
                            if k == 0 {
                                // A metadata PBU must contain at least one
                                // payload.
                                delete = true;
                            } else {
                                md.metadata_count = k as u32;
                            }
                        }
                    }
                    _ => {}
                }
                if delete {
                    frag.remove(idx);
                }
                i -= 1;
            }
        }
    }

    /// `ff_cbs_read_packet` / `ff_cbs_read_extradata` + unit parsing.
    fn read_fragment(&mut self, data: &[u8], header: bool) -> Result<Vec<ApvUnit>, i32> {
        let pbus = split_fragment(data, header)?;
        let mut units = Vec::with_capacity(pbus.len());
        for (type_, pbu_data) in pbus {
            let content = read_unit(&mut self.ctx, type_, &pbu_data)?;
            units.push(ApvUnit {
                type_,
                data: pbu_data,
                content,
            });
        }
        Ok(units)
    }

    /// `ff_cbs_write_fragment_data` for APV.
    fn write_fragment(&mut self, frag: &mut [ApvUnit]) -> Result<Vec<u8>, i32> {
        for unit in frag.iter_mut() {
            unit.data = write_unit(&mut self.ctx, unit)?;
        }
        Ok(assemble_fragment(frag))
    }
}

impl BitstreamFilter for ApvMetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !par.extradata.is_empty() {
            let mut frag = self.read_fragment(&par.extradata, true)?;
            self.update_fragment(&mut frag);
            self.extradata_out = self.write_fragment(&mut frag)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data
        if let Some(sd) = get_side_data(&pkt, AV_PKT_DATA_NEW_EXTRADATA) {
            let sd = sd.to_vec();
            let mut frag = self.read_fragment(&sd, true)?;
            self.update_fragment(&mut frag);
            let out = self.write_fragment(&mut frag)?;
            match pkt
                .side_data
                .iter_mut()
                .find(|(t, _)| *t == AV_PKT_DATA_NEW_EXTRADATA)
            {
                Some((_, d)) => *d = out,
                None => pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, out)),
            }
        }

        let mut frag = self.read_fragment(pkt.data(), false)?;
        if frag.is_empty() {
            // "No PBU found in packet."
            return Err(AVERROR_INVALIDDATA);
        }

        self.update_fragment(&mut frag);

        let out = self.write_fragment(&mut frag)?;
        Ok(Some(packet_with_data(&pkt, out)))
    }

    fn name(&self) -> &'static str {
        "apv_metadata"
    }
}
