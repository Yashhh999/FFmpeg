//! `av1_metadata` bitstream filter
//! (`libavcodec/bsf/av1_metadata.c`, release/9.1).
//!
//! Edits AV1 metadata through the Coded Bitstream layer:
//!
//! * `td` - insert or remove Temporal Delimiter OBUs (`pass`/`insert`/
//!   `remove`); insertion only happens for real packets, never for extradata;
//! * `color_primaries`, `transfer_characteristics`, `matrix_coefficients` -
//!   set the sequence-header colour description (and force
//!   `color_description_present_flag`);
//! * `color_range` - set `color_range` (skipped with a warning for BT.709
//!   sRGB RGB streams, whose range is implied);
//! * `chroma_sample_position` - set the chroma sample position (only for
//!   4:2:0 streams);
//! * `tick_rate` / `num_ticks_per_picture` - set the timing info
//!   (`av_reduce`d, `time_scale = num`, `num_units_in_display_tick = den`);
//! * `delete_padding` - delete all Padding OBUs.
//!
//! The C generic CBS filter reads each unit, updates it and writes every
//! unit back.  This port reads units with the local `cbs_av1` read side,
//! re-encodes the sequence header through the literal syntax-template writer
//! and carries every other OBU through raw: the CBS round trip is the
//! identity for valid streams (verified against the oracle with a no-op
//! run).  OBU headers are re-emitted with a size field, exactly like C.
//!
//! `par_out.extradata` (the C generic init re-encodes the input extradata) is
//! exposed through [`Av1MetadataBsf::extradata_out`]; `AV_PKT_DATA_NEW_EXTRADATA`
//! side data is updated the same way and appended to the packet, like C.
//!
//! Options are builder methods with upstream defaults and ranges.

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::av1_cbs::{
    split_fragment, write_obu_header, write_sequence_header, write_trailing_bits, write_unit,
    Av1Cbs, Av1Unit, ObuHeader, SequenceHeader, AV1_OBU_PADDING, AV1_OBU_SEQUENCE_HEADER,
    AV1_OBU_TEMPORAL_DELIMITER,
};

/// `BSF_ELEMENT_*` (`libavcodec/cbs_bsf.h`).
pub mod bsf_element {
    pub const PASS: i32 = 0;
    pub const INSERT: i32 = 1;
    pub const REMOVE: i32 = 2;
    pub const EXTRACT: i32 = 3;
}

/// The `av1_metadata` bitstream filter.
pub struct Av1MetadataBsf {
    td: i32,
    color_primaries: i32,
    transfer_characteristics: i32,
    matrix_coefficients: i32,
    color_range: i32,
    chroma_sample_position: i32,
    tick_rate: AVRational,
    num_ticks_per_picture: i32,
    delete_padding: bool,
    cbs: Av1Cbs,
    extradata_out: Vec<u8>,
}

impl Default for Av1MetadataBsf {
    fn default() -> Self {
        Self {
            td: bsf_element::PASS,
            color_primaries: -1,
            transfer_characteristics: -1,
            matrix_coefficients: -1,
            color_range: -1,
            chroma_sample_position: -1,
            tick_rate: AVRational::new(0, 1),
            num_ticks_per_picture: -1,
            delete_padding: false,
            cbs: Av1Cbs::default(),
            extradata_out: Vec::new(),
        }
    }
}

/// One fragment unit plus an optional re-encoded payload.
struct MetaUnit {
    unit: Av1Unit,
    new_payload: Option<Vec<u8>>,
}

impl Av1MetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `td` option: `pass` (default), `insert` or `remove`.
    #[must_use]
    pub fn td(mut self, td: i32) -> Self {
        self.td = td;
        self
    }

    /// `color_primaries` option (default -1 = keep, range -1..255).
    #[must_use]
    pub fn color_primaries(mut self, v: i32) -> Self {
        self.color_primaries = v;
        self
    }

    /// `transfer_characteristics` option (default -1, range -1..255).
    #[must_use]
    pub fn transfer_characteristics(mut self, v: i32) -> Self {
        self.transfer_characteristics = v;
        self
    }

    /// `matrix_coefficients` option (default -1, range -1..255).
    #[must_use]
    pub fn matrix_coefficients(mut self, v: i32) -> Self {
        self.matrix_coefficients = v;
        self
    }

    /// `color_range` option (default -1, range -1..1; `tv` = 0, `pc` = 1).
    #[must_use]
    pub fn color_range(mut self, v: i32) -> Self {
        self.color_range = v;
        self
    }

    /// `chroma_sample_position` option (default -1, range -1..3).
    #[must_use]
    pub fn chroma_sample_position(mut self, v: i32) -> Self {
        self.chroma_sample_position = v;
        self
    }

    /// `tick_rate` option (default 0/1).
    #[must_use]
    pub fn tick_rate(mut self, v: AVRational) -> Self {
        self.tick_rate = v;
        self
    }

    /// `num_ticks_per_picture` option (default -1).
    #[must_use]
    pub fn num_ticks_per_picture(mut self, v: i32) -> Self {
        self.num_ticks_per_picture = v;
        self
    }

    /// `delete_padding` option (default false).
    #[must_use]
    pub fn delete_padding(mut self, v: bool) -> Self {
        self.delete_padding = v;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `av1_metadata_update_sequence_header`.
    fn update_sequence_header(&self, seq: &mut SequenceHeader) {
        let clc = &mut seq.color_config;

        if self.color_primaries >= 0
            || self.transfer_characteristics >= 0
            || self.matrix_coefficients >= 0
        {
            clc.color_description_present_flag = 1;
            if self.color_primaries >= 0 {
                clc.color_primaries = self.color_primaries as u8;
            }
            if self.transfer_characteristics >= 0 {
                clc.transfer_characteristics = self.transfer_characteristics as u8;
            }
            if self.matrix_coefficients >= 0 {
                clc.matrix_coefficients = self.matrix_coefficients as u8;
            }
        }

        if self.color_range >= 0 {
            if clc.color_primaries == 1
                && clc.transfer_characteristics == 13
                && clc.matrix_coefficients == 0
            {
                // "color_range cannot be set on RGB streams encoded in
                // BT.709 sRGB."
            } else {
                clc.color_range = self.color_range as u8;
            }
        }

        if self.chroma_sample_position >= 0 {
            if clc.mono_chrome != 0 || clc.subsampling_x == 0 || clc.subsampling_y == 0 {
                // "chroma_sample_position can only be set for 4:2:0
                // streams."
            } else {
                clc.chroma_sample_position = self.chroma_sample_position as u8;
            }
        }

        if self.tick_rate.num != 0 && self.tick_rate.den != 0 {
            let (num, den, _) = rustmpeg_util::rational::av_reduce(
                i64::from(self.tick_rate.num),
                i64::from(self.tick_rate.den),
                i64::from(u32::MAX),
            );
            seq.timing_info.time_scale = num as u32;
            seq.timing_info.num_units_in_display_tick = den as u32;
            seq.timing_info_present_flag = 1;

            if self.num_ticks_per_picture > 0 {
                seq.timing_info.equal_picture_interval = 1;
                seq.timing_info.num_ticks_per_picture_minus_1 =
                    self.num_ticks_per_picture as u32 - 1;
            }
        }
    }

    /// `av1_metadata_update_fragment`: `pkt_present` is false for extradata.
    fn update_fragment(&mut self, pkt_present: bool, units: &mut Vec<MetaUnit>) -> Result<(), i32> {
        for unit in units.iter_mut() {
            if unit.unit.type_ == AV1_OBU_SEQUENCE_HEADER {
                let mut gb = GetBitContext::init_get_bits(unit.unit.payload());
                self.cbs.read_sequence_header(&mut gb)?;
                let mut seq = self.cbs.seq.clone();
                self.update_sequence_header(&mut seq);

                // cbs_av1_write_sequence_header_obu + trailing bits.
                let mut pb = PutBitContext::new();
                write_sequence_header(&mut pb, &seq)?;
                let end = pb.put_bits_count();
                if end % 8 != 0 {
                    write_trailing_bits(&mut pb, 8 - end % 8)?;
                }
                pb.flush_put_bits();
                unit.new_payload = Some(pb.output().to_vec());
            }
        }

        // If a Temporal Delimiter is present, it must be the first OBU.
        if !units.is_empty() && units[0].unit.type_ == AV1_OBU_TEMPORAL_DELIMITER {
            if self.td == bsf_element::REMOVE {
                units.remove(0);
            }
        } else if pkt_present && self.td == bsf_element::INSERT {
            let mut pb = PutBitContext::new();
            write_obu_header(
                &mut pb,
                &ObuHeader {
                    obu_type: AV1_OBU_TEMPORAL_DELIMITER,
                    ..ObuHeader::default()
                },
            )?;
            pb.flush_put_bits();
            let header = pb.output().to_vec();
            units.insert(
                0,
                MetaUnit {
                    unit: Av1Unit {
                        type_: AV1_OBU_TEMPORAL_DELIMITER,
                        header: ObuHeader {
                            obu_type: AV1_OBU_TEMPORAL_DELIMITER,
                            ..ObuHeader::default()
                        },
                        raw: header,
                        payload_start: 0,
                        payload_size: 0,
                    },
                    new_payload: Some(Vec::new()),
                },
            );
        }

        if self.delete_padding {
            let mut i = units.len() as i64 - 1;
            while i >= 0 {
                if units[i as usize].unit.type_ == AV1_OBU_PADDING {
                    units.remove(i as usize);
                }
                i -= 1;
            }
        }

        Ok(())
    }

    /// Read a fragment (all units parsed by the local CBS read side).
    fn read_fragment(&mut self, data: &[u8], header: bool) -> Result<Vec<MetaUnit>, i32> {
        let units = split_fragment(data, header)?;
        for unit in &units {
            self.cbs.read_unit(unit)?;
        }
        Ok(units
            .into_iter()
            .map(|unit| MetaUnit {
                unit,
                new_payload: None,
            })
            .collect())
    }

    /// Write a fragment back (OBU header with size field + payload).
    fn write_fragment(&self, units: &[MetaUnit]) -> Result<Vec<u8>, i32> {
        let mut out = Vec::new();
        for unit in units {
            match &unit.new_payload {
                Some(payload) => out.extend_from_slice(&write_unit(&unit.unit, Some(payload))?),
                None => out.extend_from_slice(&write_unit(&unit.unit, None)?),
            }
        }
        Ok(out)
    }
}

impl BitstreamFilter for Av1MetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_AV1 {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        self.extradata_out.clear();
        if !par.extradata.is_empty() {
            let mut units = self.read_fragment(&par.extradata, true)?;
            self.update_fragment(false, &mut units)?;
            self.extradata_out = self.write_fragment(&units)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut out = packet.clone();

        // cbs_bsf_update_side_data: update AV_PKT_DATA_NEW_EXTRADATA first.
        if let Some(sd) = crate::get_side_data(packet, crate::AV_PKT_DATA_NEW_EXTRADATA) {
            let sd = sd.to_vec();
            let mut units = self.read_fragment(&sd, true)?;
            self.update_fragment(false, &mut units)?;
            let new_sd = self.write_fragment(&units)?;
            // av_packet_new_side_data appends a new entry.
            out.side_data
                .push((crate::AV_PKT_DATA_NEW_EXTRADATA, new_sd));
        }

        let mut units = self.read_fragment(packet.data(), false)?;
        if units.is_empty() {
            // "No OBU found in packet."
            return Err(AVERROR_INVALIDDATA);
        }
        self.update_fragment(true, &mut units)?;
        let data = self.write_fragment(&units)?;
        Ok(Some(crate::packet_with_data(&out, data)))
    }

    fn name(&self) -> &'static str {
        "av1_metadata"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;

    fn par(extradata: &[u8]) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_AV1);
        p.extradata = extradata.to_vec();
        p
    }

    #[test]
    fn empty_packet_is_rejected() {
        let mut bsf = Av1MetadataBsf::new();
        bsf.init(&par(&[])).unwrap();
        let err = bsf.filter(&AVPacket::new(&[])).unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }

    #[test]
    fn sequence_header_roundtrip() {
        // A minimal AV1 sequence header OBU (10 payload bytes).
        let extradata = [
            0x0Au8, 0x0A, 0x00, 0x00, 0x00, 0x02, 0xAF, 0xF7, 0x9B, 0x5F, 0x20, 0x08,
        ];
        let mut bsf = Av1MetadataBsf::new();
        bsf.init(&par(&extradata)).unwrap();
        // No options: the re-encoded extradata is byte-identical.
        assert_eq!(bsf.extradata_out(), extradata.as_slice());
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = Av1MetadataBsf::new();
        let p = AVCodecParameters::new(0, AV_CODEC_ID_H264);
        assert_eq!(bsf.init(&p), Err(rustmpeg_util::error::averror(22)));
    }
}
