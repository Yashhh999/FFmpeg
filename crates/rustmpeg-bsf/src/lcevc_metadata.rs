//! `lcevc_metadata` bitstream filter
//! (`libavcodec/bsf/lcevc_metadata.c`, release/9.1).
//!
//! Edits LCEVC metadata through the Coded Bitstream layer:
//!
//! * VUI options (`overscan_appropriate_flag`, `video_format`,
//!   `video_full_range_flag`, `colour_primaries`, `transfer_characteristics`,
//!   `matrix_coefficients`, `chroma_sample_loc_type`): a new
//!   `ADDITIONAL_INFO` Process Block of type VUI is inserted right after the
//!   first `GLOBAL_CONFIG` block of the access unit;
//! * `delete_filler`: removes every `FILLER` Process Block from IDR and
//!   non-IDR NAL units.
//!
//! The LVCC configuration record is parsed in `init`; the rewritten fragment
//! becomes `par_out.extradata` (Annex B), exposed through
//! [`LcevcMetadataBsf::extradata_out`].  `NEW_EXTRADATA` packet side data is
//! rewritten and appended as a new side data entry, like
//! `cbs_bsf_update_side_data`.
//!
//! Documented limits (see [`crate::lcevc_cbs`]): Process Block payloads are
//! carried as raw bits and replayed verbatim.  The C code fully parses each
//! payload and rejects invalid ones; this port accepts any payload bytes.
//! Non-canonical payload encodings that C would normalise are replayed as-is.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LCEVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::AV_PKT_DATA_NEW_EXTRADATA;
use crate::h264_cbs::CbsWriter;
use crate::lcevc_cbs::{
    LCEVC_IDR_NUT, LCEVC_NON_IDR_NUT, LcevcUnit, assemble_fragment, lcevc_packet_split, read_nal,
    split_lvcc_extradata, write_nal,
};

/// `LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG`.
const LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG: u32 = 1;
/// `LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO`.
const LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO: u32 = 5;
/// `LCEVC_PAYLOAD_TYPE_FILLER`.
const LCEVC_PAYLOAD_TYPE_FILLER: u32 = 6;
/// `LCEVC_ADDITIONAL_INFO_TYPE_VUI`.
const LCEVC_ADDITIONAL_INFO_TYPE_VUI: u8 = 1;

/// The `lcevc_metadata` bitstream filter.
#[derive(Debug, Clone)]
pub struct LcevcMetadataBsf {
    overscan_appropriate_flag: i32,
    video_format: i32,
    video_full_range_flag: i32,
    colour_primaries: i32,
    transfer_characteristics: i32,
    matrix_coefficients: i32,
    chroma_sample_loc_type: i32,
    delete_filler: i32,

    // CodedBitstreamH2645Context state (persists across fragments).
    mp4: bool,
    nal_length_size: usize,

    extradata_out: Vec<u8>,
}

impl Default for LcevcMetadataBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl LcevcMetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            overscan_appropriate_flag: -1,
            video_format: -1,
            video_full_range_flag: -1,
            colour_primaries: -1,
            transfer_characteristics: -1,
            matrix_coefficients: -1,
            chroma_sample_loc_type: -1,
            delete_filler: 0,
            mp4: false,
            nal_length_size: 0,
            extradata_out: Vec::new(),
        }
    }

    /// `overscan_appropriate_flag` option (`-1..1`, default -1).
    #[must_use]
    pub fn overscan_appropriate_flag(mut self, value: i32) -> Self {
        self.overscan_appropriate_flag = value;
        self
    }

    /// `video_format` option (`-1..5`, default -1).
    #[must_use]
    pub fn video_format(mut self, value: i32) -> Self {
        self.video_format = value;
        self
    }

    /// `video_full_range_flag` option (`-1..1`, default -1).
    #[must_use]
    pub fn video_full_range_flag(mut self, value: i32) -> Self {
        self.video_full_range_flag = value;
        self
    }

    /// `colour_primaries` option (`-1..255`, default -1).
    #[must_use]
    pub fn colour_primaries(mut self, value: i32) -> Self {
        self.colour_primaries = value;
        self
    }

    /// `transfer_characteristics` option (`-1..255`, default -1).
    #[must_use]
    pub fn transfer_characteristics(mut self, value: i32) -> Self {
        self.transfer_characteristics = value;
        self
    }

    /// `matrix_coefficients` option (`-1..255`, default -1).
    #[must_use]
    pub fn matrix_coefficients(mut self, value: i32) -> Self {
        self.matrix_coefficients = value;
        self
    }

    /// `chroma_sample_loc_type` option (`-1..5`, default -1).
    #[must_use]
    pub fn chroma_sample_loc_type(mut self, value: i32) -> Self {
        self.chroma_sample_loc_type = value;
        self
    }

    /// `delete_filler` option (0/1, default 0).
    #[must_use]
    pub fn delete_filler(mut self, value: i32) -> Self {
        self.delete_filler = value;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `cbs_lcevc_split_fragment`.
    fn split_fragment(&mut self, data: &[u8], header: bool) -> Result<Vec<LcevcUnit>, i32> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        if header && data[0] != 0 {
            // LVCC header.
            self.mp4 = true;
            let mut nal_length_size = self.nal_length_size;
            let units = split_lvcc_extradata(data, &mut nal_length_size)?;
            self.nal_length_size = nal_length_size;
            Ok(units)
        } else {
            // Annex B, or later MP4 with already-known parameters.
            lcevc_packet_split(data, self.nal_length_size, self.mp4)
        }
    }

    /// `ff_cbs_read_packet` / `ff_cbs_read_extradata`: split and parse units.
    fn read_fragment(&mut self, data: &[u8], header: bool) -> Result<Vec<LcevcUnit>, i32> {
        let mut units = self.split_fragment(data, header)?;
        for unit in &mut units {
            if unit.type_ == LCEVC_NON_IDR_NUT || unit.type_ == LCEVC_IDR_NUT {
                unit.content = Some(read_nal(&unit.data)?);
            }
        }
        Ok(units)
    }

    /// `ff_cbs_write_fragment_data`: re-serialise parsed units, then assemble.
    fn write_fragment(&self, units: &[LcevcUnit]) -> Result<Vec<u8>, i32> {
        let mut written = Vec::with_capacity(units.len());
        for unit in units {
            let data = match &unit.content {
                Some(nal) => write_nal(nal)?,
                None => unit.data.clone(),
            };
            written.push(LcevcUnit {
                type_: unit.type_,
                data,
                content: None,
            });
        }
        Ok(assemble_fragment(&written))
    }

    /// `lcevc_metadata_handle_vui`.
    fn handle_vui(&self, au: &mut [LcevcUnit]) -> Result<(), i32> {
        let Some((unit_idx, position)) =
            find_process_block(au, LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG)
        else {
            return Ok(());
        };

        let block = build_vui_block(self)?;
        let blocks = &mut au[unit_idx].content.as_mut().unwrap().blocks;
        blocks.insert(position + 1, block);
        Ok(())
    }

    /// `lcevc_metadata_update_fragment`.
    fn update_fragment(&self, au: &mut [LcevcUnit]) -> Result<(), i32> {
        if self.overscan_appropriate_flag >= 0
            || self.video_format >= 0
            || self.video_full_range_flag >= 0
            || self.colour_primaries >= 0
            || self.transfer_characteristics >= 0
            || self.matrix_coefficients >= 0
            || self.chroma_sample_loc_type >= 0
        {
            self.handle_vui(au)?;
        }

        if self.delete_filler != 0 {
            for unit in au.iter_mut() {
                if unit.type_ != LCEVC_NON_IDR_NUT && unit.type_ != LCEVC_IDR_NUT {
                    continue;
                }
                let Some(content) = unit.content.as_mut() else {
                    continue;
                };
                let mut j = content.blocks.len() as i64 - 1;
                while j >= 0 {
                    if content.blocks[j as usize].payload_type == LCEVC_PAYLOAD_TYPE_FILLER {
                        content.blocks.remove(j as usize);
                    }
                    j -= 1;
                }
            }
        }

        Ok(())
    }
}

/// `ff_cbs_lcevc_find_process_block` for the first matching block: returns
/// `(unit index, block position)`.
fn find_process_block(au: &[LcevcUnit], payload_type: u32) -> Option<(usize, usize)> {
    for (i, unit) in au.iter().enumerate() {
        let Some(content) = unit.content.as_ref() else {
            continue;
        };
        for (j, block) in content.blocks.iter().enumerate() {
            if block.payload_type == payload_type {
                return Some((i, j));
            }
        }
    }
    None
}

/// The VUI fields written by `lcevc_metadata_handle_vui` / `vui_parameters`.
#[derive(Debug, Clone, Copy)]
struct VuiFields {
    aspect_ratio_info_present_flag: u8,
    aspect_ratio_idc: u8,
    overscan_info_present_flag: u8,
    overscan_appropriate_flag: u8,
    video_signal_type_present_flag: u8,
    video_format: u8,
    video_full_range_flag: u8,
    colour_description_present_flag: u8,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    chroma_loc_info_present_flag: u8,
    chroma_sample_loc_type_top_field: u32,
    chroma_sample_loc_type_bottom_field: u32,
}

/// vui_parameters() write side (the `infer()` checks are satisfied by
/// construction: the fields are set exactly like the C struct after the
/// `memset` + option overrides).
fn write_vui(w: &mut CbsWriter, vui: &VuiFields) -> Result<(), i32> {
    w.flag(vui.aspect_ratio_info_present_flag)?;
    if vui.aspect_ratio_info_present_flag != 0 {
        w.ub(8, u32::from(vui.aspect_ratio_idc))?;
        // aspect_ratio_idc == 255 would write sar_width/sar_height; the
        // filter never sets them.
        if vui.aspect_ratio_idc == 255 {
            w.ub(16, 0)?;
            w.ub(16, 0)?;
        }
    }

    w.flag(vui.overscan_info_present_flag)?;
    if vui.overscan_info_present_flag != 0 {
        w.flag(vui.overscan_appropriate_flag)?;
    }

    w.flag(vui.video_signal_type_present_flag)?;
    if vui.video_signal_type_present_flag != 0 {
        w.u(3, u32::from(vui.video_format), 0, 5)?;
        w.flag(vui.video_full_range_flag)?;
        w.flag(vui.colour_description_present_flag)?;
        if vui.colour_description_present_flag != 0 {
            w.ub(8, u32::from(vui.colour_primaries))?;
            w.ub(8, u32::from(vui.transfer_characteristics))?;
            w.ub(8, u32::from(vui.matrix_coefficients))?;
        }
    }

    w.flag(vui.chroma_loc_info_present_flag)?;
    if vui.chroma_loc_info_present_flag != 0 {
        w.ue(vui.chroma_sample_loc_type_top_field, 0, 5)?;
        w.ue(vui.chroma_sample_loc_type_bottom_field, 0, 5)?;
    }

    Ok(())
}

/// Builds the `ADDITIONAL_INFO` VUI Process Block exactly like
/// `lcevc_metadata_handle_vui` + `cbs_lcevc_write_process_block`.
fn build_vui_block(bsf: &LcevcMetadataBsf) -> Result<crate::lcevc_cbs::LcevcProcessBlock, i32> {
    let mut vui = VuiFields {
        aspect_ratio_info_present_flag: 0,
        aspect_ratio_idc: 0,
        overscan_info_present_flag: u8::from(bsf.overscan_appropriate_flag >= 0),
        overscan_appropriate_flag: 0,
        video_signal_type_present_flag: u8::from(
            bsf.video_format >= 0
                || bsf.video_full_range_flag >= 0
                || bsf.colour_primaries >= 0
                || bsf.transfer_characteristics >= 0
                || bsf.matrix_coefficients >= 0,
        ),
        video_format: 5,
        video_full_range_flag: 0,
        colour_description_present_flag: u8::from(
            bsf.colour_primaries >= 0
                || bsf.transfer_characteristics >= 0
                || bsf.matrix_coefficients >= 0,
        ),
        colour_primaries: 2,
        transfer_characteristics: 2,
        matrix_coefficients: 2,
        chroma_loc_info_present_flag: u8::from(bsf.chroma_sample_loc_type >= 0),
        chroma_sample_loc_type_top_field: 0,
        chroma_sample_loc_type_bottom_field: 0,
    };

    if bsf.overscan_appropriate_flag >= 0 {
        vui.overscan_appropriate_flag = bsf.overscan_appropriate_flag as u8;
    }
    if bsf.video_format >= 0 {
        vui.video_format = bsf.video_format as u8;
    }
    if bsf.video_full_range_flag >= 0 {
        vui.video_full_range_flag = bsf.video_full_range_flag as u8;
    }
    if bsf.colour_primaries >= 0 {
        vui.colour_primaries = bsf.colour_primaries as u8;
    }
    if bsf.transfer_characteristics >= 0 {
        vui.transfer_characteristics = bsf.transfer_characteristics as u8;
    }
    if bsf.matrix_coefficients >= 0 {
        vui.matrix_coefficients = bsf.matrix_coefficients as u8;
    }
    if bsf.chroma_sample_loc_type >= 0 {
        vui.chroma_sample_loc_type_top_field = bsf.chroma_sample_loc_type as u32;
        vui.chroma_sample_loc_type_bottom_field = bsf.chroma_sample_loc_type as u32;
    }

    let mut w = CbsWriter::new();
    w.ub(8, u32::from(LCEVC_ADDITIONAL_INFO_TYPE_VUI))?;
    write_vui(&mut w, &vui)?;

    let bits = w.put_bits_count();
    if bits % 8 != 0 {
        // payload_bit_equal_to_one + payload_bit_equal_to_zero padding
        w.put_bits(1, 1);
        while w.put_bits_count() % 8 != 0 {
            w.put_bits(1, 0);
        }
    }
    let payload = w.into_bytes();

    Ok(crate::lcevc_cbs::LcevcProcessBlock {
        payload_type: LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO,
        payload_size: payload.len() as u32,
        payload,
    })
}

impl BitstreamFilter for LcevcMetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_LCEVC {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        // Fresh CBS contexts.
        self.mp4 = false;
        self.nal_length_size = 0;
        // AVBSFContext.par_out starts as a copy of par_in.
        self.extradata_out = par.extradata.clone();

        if !par.extradata.is_empty() {
            let mut units = self.read_fragment(&par.extradata, true)?;
            self.update_fragment(&mut units)?;
            self.extradata_out = self.write_fragment(&units)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data: the rewritten extradata is appended as a
        // new side data entry (av_packet_new_side_data).
        if let Some(side_data) = crate::get_side_data(&pkt, AV_PKT_DATA_NEW_EXTRADATA) {
            let side_data = side_data.to_vec();
            let mut units = self.read_fragment(&side_data, true)?;
            self.update_fragment(&mut units)?;
            let rewritten = self.write_fragment(&units)?;
            pkt.side_data
                .push((AV_PKT_DATA_NEW_EXTRADATA, rewritten));
        }

        let mut units = self.read_fragment(pkt.data(), false)?;
        if units.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.update_fragment(&mut units)?;
        let out = self.write_fragment(&units)?;
        Ok(Some(crate::packet_with_data(&pkt, out)))
    }

    fn name(&self) -> &'static str {
        "lcevc_metadata"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC};

    /// Builds an LCEVC NAL (RBSP): header, process blocks, rbsp trailing bits.
    fn build_nal(type_: u8, blocks: &[(u32, &[u8])]) -> Vec<u8> {
        let mut w = CbsWriter::new();
        w.put_bits(1, 0);
        w.put_bits(1, 1);
        w.put_bits(5, u32::from(type_));
        w.put_bits(9, 0);
        for (payload_type, payload) in blocks {
            let size = payload.len() as u32;
            let tmp = if size.min(7) == 6 { 7 } else { size.min(7) };
            w.put_bits(3, tmp);
            w.put_bits(5, *payload_type);
            assert!(tmp != 7, "test helper only supports short blocks");
            for &b in *payload {
                w.put_bits(8, u32::from(b));
            }
        }
        w.put_bits(1, 1);
        while w.put_bits_count() % 8 != 0 {
            w.put_bits(1, 0);
        }
        w.into_bytes()
    }

    /// Emulation prevention + 4-byte start code (matches the C assembly for
    /// a single first NAL unit).
    fn annexb(nal: &[u8]) -> Vec<u8> {
        let mut v = vec![0, 0, 0, 1];
        let mut zero_run = 0;
        for &b in nal {
            if zero_run >= 2 && (b & !3) == 0 {
                v.push(3);
                zero_run = usize::from(b == 0);
            } else if zero_run < 2 {
                if b == 0 {
                    zero_run += 1;
                } else {
                    zero_run = 0;
                }
            } else {
                zero_run = usize::from(b == 0);
            }
            v.push(b);
        }
        v
    }

    fn init(bsf: &mut LcevcMetadataBsf) {
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_LCEVC))
            .unwrap();
    }

    fn run(bsf: &mut LcevcMetadataBsf, input: &[u8]) -> Vec<u8> {
        bsf.filter(&AVPacket::new(input))
            .unwrap()
            .unwrap()
            .data()
            .to_vec()
    }

    fn parse_one(annexb_data: &[u8]) -> crate::lcevc_cbs::LcevcNal {
        let units = lcevc_packet_split(annexb_data, 0, false).unwrap();
        assert_eq!(units.len(), 1);
        read_nal(&units[0].data).unwrap()
    }

    fn base_blocks() -> Vec<(u32, Vec<u8>)> {
        vec![
            (0, vec![0x11, 0x00]),             // sequence config
            (1, vec![0x00, 0x00, 0x00, 0x00]), // global config
            (2, vec![0x80]),                  // picture config
            (3, vec![0x80, 0xAB, 0xCD]),       // encoded data
            (5, vec![0x02, 0x55]),             // additional info (raw)
            (6, vec![0xAA, 0xAA]),             // filler
        ]
    }

    fn base_nal() -> Vec<u8> {
        let owned = base_blocks();
        let blocks: Vec<(u32, &[u8])> = owned
            .iter()
            .map(|(t, p)| (*t, p.as_slice()))
            .collect();
        build_nal(28, &blocks)
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = LcevcMetadataBsf::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
        assert_eq!(bsf.init(&par), Err(averror(22)));
    }

    #[test]
    fn default_options_round_trip_byte_identically() {
        let mut bsf = LcevcMetadataBsf::new();
        init(&mut bsf);
        let input = annexb(&base_nal());
        assert_eq!(run(&mut bsf, &input), input);
    }

    #[test]
    fn delete_filler_removes_only_filler_blocks() {
        let mut bsf = LcevcMetadataBsf::new().delete_filler(1);
        init(&mut bsf);
        let out = run(&mut bsf, &annexb(&base_nal()));
        let nal = parse_one(&out);
        let types: Vec<u32> = nal.blocks.iter().map(|b| b.payload_type).collect();
        assert_eq!(types, vec![0, 1, 2, 3, 5]);
    }

    #[test]
    fn vui_block_is_inserted_after_first_global_config() {
        let mut bsf = LcevcMetadataBsf::new().video_format(1);
        init(&mut bsf);
        let out = run(&mut bsf, &annexb(&base_nal()));
        let nal = parse_one(&out);
        let types: Vec<u32> = nal.blocks.iter().map(|b| b.payload_type).collect();
        assert_eq!(types, vec![0, 1, 5, 2, 3, 5, 6]);
        // additional_info_type = 1 (VUI), then
        // aspect=0 overscan=0 vst=1 vf=001 full_range=0 colour_desc=0
        // chroma_loc=0 -> 17 bits, padded with payload_bit_equal_to_one.
        assert_eq!(nal.blocks[2].payload, vec![0x01, 0x24, 0x40]);
        assert_eq!(nal.blocks[2].payload_size, 3);
        // The original blocks are unchanged.
        for (i, (t, p)) in base_blocks().iter().enumerate() {
            let j = if i < 2 { i } else { i + 1 };
            assert_eq!(nal.blocks[j].payload_type, *t);
            assert_eq!(nal.blocks[j].payload, *p);
        }
    }

    #[test]
    fn vui_options_set_present_flags_and_defaults() {
        let mut bsf = LcevcMetadataBsf::new()
            .colour_primaries(9)
            .chroma_sample_loc_type(2);
        init(&mut bsf);
        let out = run(&mut bsf, &annexb(&base_nal()));
        let nal = parse_one(&out);
        // aspect=0 overscan=0 vst=1 vf=101 full_range=0 colour_desc=1
        // primaries=9 tc=2 mc=2 chroma_loc=1, ue(2), ue(2)
        let p = &nal.blocks[2].payload;
        assert_eq!(p[0], 1);
        // reassemble the bit string for a readable check
        let mut bits = Vec::new();
        for &b in p {
            for k in (0..8).rev() {
                bits.push((b >> k) & 1);
            }
        }
        let mut pos = 8;
        let take = |n: usize, pos: &mut usize| -> u32 {
            let mut v = 0;
            for _ in 0..n {
                v = (v << 1) | u32::from(bits[*pos]);
                *pos += 1;
            }
            v
        };
        assert_eq!(take(1, &mut pos), 0); // aspect_ratio_info_present_flag
        assert_eq!(take(1, &mut pos), 0); // overscan_info_present_flag
        assert_eq!(take(1, &mut pos), 1); // video_signal_type_present_flag
        assert_eq!(take(3, &mut pos), 5); // video_format (inferred default)
        assert_eq!(take(1, &mut pos), 0); // video_full_range_flag
        assert_eq!(take(1, &mut pos), 1); // colour_description_present_flag
        assert_eq!(take(8, &mut pos), 9); // colour_primaries
        assert_eq!(take(8, &mut pos), 2); // transfer_characteristics
        assert_eq!(take(8, &mut pos), 2); // matrix_coefficients
        assert_eq!(take(1, &mut pos), 1); // chroma_loc_info_present_flag
        assert_eq!(take(1, &mut pos), 0); // ue(2): leading 0
        assert_eq!(take(2, &mut pos), 3); // ue(2): 11
        assert_eq!(take(1, &mut pos), 0); // ue(2): leading 0
        assert_eq!(take(2, &mut pos), 3); // ue(2): 11
    }

    #[test]
    fn filler_is_deleted_from_every_nal_in_the_packet() {
        let mut bsf = LcevcMetadataBsf::new().delete_filler(1);
        init(&mut bsf);
        let n1 = build_nal(29, &[(6, &[0xAA]), (2, &[0x80])]);
        let n2 = build_nal(28, &[(1, &[0, 0, 0, 0]), (6, &[0xAA, 0xAA])]);
        let mut input = Vec::new();
        input.extend_from_slice(&[0, 0, 0, 1]);
        input.extend_from_slice(&n1);
        input.extend_from_slice(&[0, 0, 0, 1]);
        input.extend_from_slice(&n2);
        let out = run(&mut bsf, &input);
        let units = lcevc_packet_split(&out, 0, false).unwrap();
        assert_eq!(units.len(), 2);
        for unit in &units {
            let nal = read_nal(&unit.data).unwrap();
            assert!(nal.blocks.iter().all(|b| b.payload_type != 6));
        }
    }
}
