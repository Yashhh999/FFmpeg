//! `vvc_mp4toannexb` bitstream filter
//! (`libavcodec/bsf/vvc_mp4toannexb.c`, release/9.1).
//!
//! Converts length-prefixed H.266/VVC samples with a `vvcC` (VVCC)
//! configuration record to Annex B.  `vvc_extradata_to_annexb` walks the VVCC
//! arrays and rebuilds the extradata with 4-byte start codes; the packet
//! filter then rewrites every length-prefixed NAL unit with a 4-byte start
//! code, prepending the Annex B extradata to the first non-AUD NAL unit of a
//! packet containing an IRAP.
//!
//! Traps preserved from C:
//! * the IRAP scan only decides *whether* an IRAP is present; the extradata
//!   is inserted before the first non-AUD NAL unit of the packet, which may
//!   precede the IRAP (e.g. a prefix SEI ahead of the IDR slice);
//! * `ptl_present` records are skipped field by field even though only the
//!   length size is used;
//! * a NAL unit size of 0 or one larger than the bytes left is
//!   `AVERROR_INVALIDDATA`.
//!
//! `AVBSFContext.par_out.extradata` (the Annex B rewrite of the VVCC data,
//! or the input extradata when the input already looks like Annex B) is
//! exposed through [`VvcMp4ToAnnexBBsf::extradata_out`].

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::{ByteReader, rb24, rb32};

/// `MIN_VVCC_LENGTH`.
const MIN_VVCC_LENGTH: usize = 23;

// NAL unit types (`libavcodec/vvc.h`).
const VVC_IDR_W_RADL: i32 = 7;
const VVC_RSV_IRAP_11: i32 = 11;
const VVC_OPI_NUT: i32 = 12;
const VVC_DCI_NUT: i32 = 13;
const VVC_VPS_NUT: i32 = 14;
const VVC_SPS_NUT: i32 = 15;
const VVC_PPS_NUT: i32 = 16;
const VVC_PREFIX_SEI_NUT: i32 = 23;
const VVC_SUFFIX_SEI_NUT: i32 = 24;
const VVC_AUD_NUT: i32 = 20;

/// The `vvc_mp4toannexb` bitstream filter.
#[derive(Debug, Clone, Default)]
pub struct VvcMp4ToAnnexBBsf {
    length_size: u8,
    extradata_parsed: bool,
    extradata_out: Vec<u8>,
}

impl VvcMp4ToAnnexBBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `vvc_extradata_to_annexb`: returns the NAL length size.
    fn extradata_to_annexb(&mut self, extradata: &[u8]) -> Result<u8, i32> {
        let mut gb = ByteReader::new(extradata);

        let temp = gb.get_byte();
        let length_size = ((temp & 6) >> 1) + 1;
        let ptl_present = temp & 1;

        if ptl_present != 0 {
            let num_bytes_constraint_info;
            let num_sublayers;
            let _temp2 = gb.get_be16();
            let _ols_idx = (_temp2 >> 7) & 0x1ff;
            num_sublayers = (_temp2 >> 4) & 0x7;
            let _constant_frame_rate = (_temp2 >> 2) & 0x3;
            let _chroma_format_idc = _temp2 & 0x3;
            let _bit_depth_minus8 = (gb.get_byte() >> 5) & 0x7;

            // VvcPTLRecord(num_sublayers) native_ptl
            let temp3 = gb.get_byte();
            num_bytes_constraint_info = temp3 & 0x3f;
            let temp4 = gb.get_byte();
            let _general_profile_idc = (temp4 >> 1) & 0x7f;
            let _general_tier_flag = temp4 & 1;
            let _general_level_idc = gb.get_byte();

            let temp5 = gb.get_byte();
            let _ptl_frame_only_constraint_flag = (temp5 >> 7) & 1;
            let _ptl_multi_layer_enabled_flag = (temp5 >> 6) & 1;
            for _ in 0..num_bytes_constraint_info.saturating_sub(1) {
                gb.get_byte();
            }

            if num_sublayers > 1 {
                let temp6 = gb.get_byte();
                let mut ptl_sublayer_level_present_flag = [0u8; 8];
                // for (i = num_sublayers - 2; i >= 0; i--)
                let mut i = num_sublayers as i32 - 2;
                while i >= 0 {
                    ptl_sublayer_level_present_flag[i as usize] =
                        (temp6 >> (7 - (num_sublayers as i32 - 2 - i))) & 1;
                    i -= 1;
                }
                // The C loop that would read sublayer_level_idc is empty.
            }

            let ptl_num_sub_profiles = gb.get_byte();
            for _ in 0..ptl_num_sub_profiles {
                gb.get_be16();
                gb.get_be16();
            }

            let _max_picture_width = gb.get_be16();
            let _max_picture_height = gb.get_be16();
            let _avg_frame_rate = gb.get_be16();
        }

        let num_arrays = gb.get_byte();

        let mut new_extradata: Vec<u8> = Vec::new();
        for _ in 0..num_arrays {
            let type_ = i32::from(gb.get_byte() & 0x1f);
            let cnt = if type_ == VVC_OPI_NUT || type_ == VVC_DCI_NUT {
                1
            } else {
                i32::from(gb.get_be16())
            };

            if !(type_ == VVC_OPI_NUT
                || type_ == VVC_DCI_NUT
                || type_ == VVC_VPS_NUT
                || type_ == VVC_SPS_NUT
                || type_ == VVC_PPS_NUT
                || type_ == VVC_PREFIX_SEI_NUT
                || type_ == VVC_SUFFIX_SEI_NUT)
            {
                return Err(AVERROR_INVALIDDATA);
            }

            for _ in 0..cnt {
                let nalu_len = usize::from(gb.get_be16());

                if nalu_len == 0
                    || nalu_len as i64 > gb.bytes_left()
                    || 4 + crate::AV_INPUT_BUFFER_PADDING_SIZE + nalu_len
                        > usize::MAX - new_extradata.len()
                {
                    return Err(AVERROR_INVALIDDATA);
                }

                new_extradata.extend_from_slice(&[0, 0, 0, 1]);
                let mut buf = vec![0u8; nalu_len];
                gb.get_buffer(&mut buf);
                new_extradata.extend_from_slice(&buf);
            }
        }

        self.extradata_out = new_extradata;
        Ok(length_size)
    }

    /// `nalu_type` from the first two bytes of a NAL unit.
    fn nalu_type(data: &[u8]) -> i32 {
        (i32::from(crate::rb16(data)) >> 3) & 0x1f
    }
}

impl BitstreamFilter for VvcMp4ToAnnexBBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_VVC {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        self.length_size = 0;
        self.extradata_parsed = false;
        // AVBSFContext.par_out is a copy of par_in.
        self.extradata_out = par.extradata.clone();

        let extra = &par.extradata;
        if extra.len() < MIN_VVCC_LENGTH || rb24(extra) == 1 || rb32(extra) == 1 {
            // The input looks like it is Annex B already.
        } else {
            let length_size = self.extradata_to_annexb(&par.extradata.clone())?;
            self.length_size = length_size;
            self.extradata_parsed = true;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if !self.extradata_parsed {
            return Ok(Some(packet.clone()));
        }

        let data = packet.data();
        let mut gb = ByteReader::new(data);

        // Check whether this packet contains an IRAP.
        let mut is_irap = false;
        while gb.bytes_left() > 0 {
            let mut nalu_size: u32 = 0;
            if gb.bytes_left() < i64::from(self.length_size) {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..self.length_size {
                nalu_size = (nalu_size << 8) | u32::from(gb.get_byte());
            }
            if nalu_size < 2 || i64::from(nalu_size) > gb.bytes_left() {
                return Err(AVERROR_INVALIDDATA);
            }
            let nalu_type = Self::nalu_type(&data[gb.tell()..]);
            is_irap = (VVC_IDR_W_RADL..=VVC_RSV_IRAP_11).contains(&nalu_type);
            if is_irap {
                break;
            }
            // bytestream2_seek(&gb, nalu_size, SEEK_CUR) (clamped at the end)
            let target = gb.tell() + nalu_size as usize;
            gb.seek(target);
        }

        gb.seek(0);
        let mut out: Vec<u8> = Vec::new();
        let mut added_extra = false;

        while gb.bytes_left() > 0 {
            let mut nalu_size: u32 = 0;
            if gb.bytes_left() < i64::from(self.length_size) {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..self.length_size {
                nalu_size = (nalu_size << 8) | u32::from(gb.get_byte());
            }
            if nalu_size < 2 || i64::from(nalu_size) > gb.bytes_left() {
                return Err(AVERROR_INVALIDDATA);
            }

            let nalu_type = Self::nalu_type(&data[gb.tell()..]);
            let add_extradata = is_irap && nalu_type != VVC_AUD_NUT && !added_extra;
            let extra_size = if add_extradata {
                self.extradata_out.len()
            } else {
                0
            };
            added_extra |= add_extradata;

            // C: if (FFMIN(INT_MAX, SIZE_MAX) < 4ULL + nalu_size + extra_size)
            if (i32::MAX as u64) < 4u64 + u64::from(nalu_size) + extra_size as u64 {
                return Err(AVERROR_INVALIDDATA);
            }

            if extra_size != 0 {
                out.extend_from_slice(&self.extradata_out);
            }
            out.extend_from_slice(&[0, 0, 0, 1]);
            let mut buf = vec![0u8; nalu_size as usize];
            gb.get_buffer(&mut buf);
            out.extend_from_slice(&buf);
        }

        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "vvc_mp4toannexb"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC};

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = VvcMp4ToAnnexBBsf::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
        assert_eq!(bsf.init(&par), Err(averror(22)));
    }

    #[test]
    fn annexb_extradata_passes_packets_through() {
        let mut bsf = VvcMp4ToAnnexBBsf::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC);
        par.extradata = vec![0, 0, 0, 1, 0x00, 0x01];
        bsf.init(&par).unwrap();
        assert_eq!(bsf.extradata_out(), &[0, 0, 0, 1, 0x00, 0x01]);

        let mut pkt = AVPacket::new(&[0, 0, 0, 1, 0x42]);
        pkt.pts = 3;
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), &[0, 0, 0, 1, 0x42]);
        assert_eq!(out.pts, 3);
    }
}
