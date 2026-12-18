//! `dovi_split` bitstream filter (`libavcodec/bsf/dovi_split.c`,
//! release/9.1).
//!
//! Splits a Dolby Vision HEVC stream into its base layer / enhancement layer
//! and optionally keeps the RPU NAL units.  The packet payload is re-split
//! with `ff_h2645_packet_split` (`H2645_FLAG_SMALL_PADDING`, plus
//! `H2645_FLAG_IS_NALFF` when the input extradata is an `hvcC`), each kept NAL
//! is re-emitted with a 4-byte start code (or a `out_nal_length_size`-byte
//! length prefix when the output extradata is `hvcC`), and packet properties
//! are copied.
//!
//! Modes (`mode` option): `bl` = base layer (0, default), `bl_rpu` = base
//! layer + RPU (1), `el` = enhancement layer (2), `el_rpu` = EL + RPU (3).
//! EL NAL units are `HEVC_NAL_UNSPEC63` and are emitted without their 2-byte
//! outer NAL header; RPU NAL units are `HEVC_NAL_UNSPEC62` and are emitted
//! verbatim.
//!
//! `init` also rewrites `par_out`: it masks the `AVDOVIDecoderConfigurationRecord`
//! presence flags, moves the `hvcC` extradata into `par_out.extradata` (for
//! the EL modes), divides `par_out.width`/`height` for the DV profile EL
//! ratio and drops the `HEVC_CONF` coded side data.
//!
//! Interface note: [`rustmpeg_codec_core::codec_par::AVCodecParameters`] has
//! no `coded_side_data` field, so the `par_in` coded side data (DOVI_CONF /
//! HEVC_CONF, as demuxed from an MP4 `dvcC`/`hvcC` box) is supplied through
//! [`DoviSplitBsf::coded_side_data`] before `init`.  The resulting `par_out`
//! state is readable through [`DoviSplitBsf::extradata_out`],
//! [`DoviSplitBsf::width_out`], [`DoviSplitBsf::height_out`] and
//! [`DoviSplitBsf::coded_side_data_out`].

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HEVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::filter_units::{find_next_start_code, get_bit_length, h2645_extract_rbsp};
use crate::{rb24, rb32};

// NAL unit types (`libavcodec/hevc/hevc.h`).
const HEVC_NAL_UNSPEC62: u32 = 62;
const HEVC_NAL_UNSPEC63: u32 = 63;

// Packet side data types (`libavcodec/packet.h`).
const AV_PKT_DATA_DOVI_CONF: i32 = 29;
const AV_PKT_DATA_HEVC_CONF: i32 = 42;

/// `DOVI_SPLIT_*` mode values.
pub mod mode {
    pub const BL: i32 = 0;
    pub const BL_RPU: i32 = 1;
    pub const EL: i32 = 2;
    pub const EL_RPU: i32 = 3;
}

/// Size of `AVDOVIDecoderConfigurationRecord` (nine `uint8_t` fields).
pub const DOVI_CONF_SIZE: usize = 9;

/// Field accessors of the packed `AVDOVIDecoderConfigurationRecord`
/// (`libavutil/dovi_meta.h`), which is a plain struct of nine bytes.
pub mod dovi_conf {
    pub const DV_VERSION_MAJOR: usize = 0;
    pub const DV_VERSION_MINOR: usize = 1;
    pub const DV_PROFILE: usize = 2;
    pub const DV_LEVEL: usize = 3;
    pub const RPU_PRESENT_FLAG: usize = 4;
    pub const EL_PRESENT_FLAG: usize = 5;
    pub const BL_PRESENT_FLAG: usize = 6;
    pub const DV_BL_SIGNAL_COMPATIBILITY_ID: usize = 7;
    pub const DV_MD_COMPRESSION: usize = 8;
}

/// DV profile to EL size ratio (`el_div` in the C init).
const EL_DIV: [u8; 8] = [0, 0, 2, 1, 2, 0, 2, 2];

/// `hvcc_nal_length_size`.
fn hvcc_nal_length_size(data: &[u8]) -> usize {
    if data.len() >= 23 && data[0] == 1 && rb24(data) != 1 && rb32(data) != 1 {
        (usize::from(data[21]) & 3) + 1
    } else {
        0
    }
}

/// One NAL unit as produced by `ff_h2645_packet_split` (the fields
/// `dovi_split` uses).
#[derive(Clone, Debug, Default)]
struct DoviNal {
    /// `H2645NAL.raw_data` offset in the packet.
    raw_start: usize,
    /// `H2645NAL.raw_size`.
    raw_size: usize,
    /// `H2645NAL.type`.
    type_: u32,
}

/// `ff_h2645_packet_split` for HEVC (Annex B or NALFF), keeping raw offsets.
fn h2645_packet_split_hevc(
    data: &[u8],
    nal_length_size: usize,
) -> Result<Vec<DoviNal>, i32> {
    let length = data.len();
    let mp4 = nal_length_size != 0;
    let mut next_avc = if mp4 { 0usize } else { length };
    let mut pos = 0usize;
    let mut nals: Vec<DoviNal> = Vec::new();

    while length - pos >= 4 {
        let mut skip_trailing_zeros = true;
        let extract_length;

        if pos == next_avc {
            // get_nalsize
            if pos + nal_length_size >= length {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut n = 0u32;
            for k in 0..nal_length_size {
                n = (n << 8) | u32::from(data[pos + k]);
            }
            pos += nal_length_size;
            if n == 0 || n as usize > length - pos {
                return Err(AVERROR_INVALIDDATA);
            }
            next_avc = pos + n as usize;
            extract_length = n as usize;
        } else {
            // search start code
            let buf_index = find_next_start_code(data, pos, next_avc);
            pos = if buf_index < 0 {
                length
            } else {
                pos + buf_index as usize
            };
            if pos >= length {
                if !nals.is_empty() {
                    return Ok(nals);
                }
                return Err(AVERROR_INVALIDDATA);
            }
            if pos >= next_avc {
                // skip to the start of the next NAL
                if pos > next_avc {
                    pos = length;
                }
                continue;
            }
            extract_length = (length - pos).min(next_avc - pos);
        }

        let src = &data[pos..pos + extract_length];
        let (nal_data, consumed) = h2645_extract_rbsp(src, extract_length, true);
        let raw_start = pos;
        pos += consumed;

        // see commit 3566042a0
        if length - pos >= 4 && rb32(&data[pos..]) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        let size_bits = get_bit_length(&nal_data, 2, skip_trailing_zeros);
        if nal_data.is_empty() || size_bits <= 0 {
            continue;
        }

        // hevc_parse_nal_header (checked reader over size_bits).
        let b0 = nal_data[0];
        let b1 = nal_data.get(1).copied().unwrap_or(0);
        if b0 >> 7 != 0 {
            continue;
        }
        let type_ = u32::from((b0 >> 1) & 0x3f);
        let layer_id = u32::from(b0 & 1) << 5 | u32::from(b1 >> 3);
        let temporal_id = i32::from(b1 & 7) - 1;
        if temporal_id < 0 {
            continue;
        }
        if layer_id == 63 {
            continue;
        }

        nals.push(DoviNal {
            raw_start,
            raw_size: consumed,
            type_,
        });
    }

    Ok(nals)
}

/// The `dovi_split` bitstream filter.
#[derive(Debug, Clone)]
pub struct DoviSplitBsf {
    mode: i32,
    par_in_coded_side_data: Vec<(i32, Vec<u8>)>,
    par_out_coded_side_data: Vec<(i32, Vec<u8>)>,
    extradata_out: Vec<u8>,
    width_out: i32,
    height_out: i32,
    nal_length_size: usize,
    out_nal_length_size: usize,
}

impl Default for DoviSplitBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl DoviSplitBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            mode: mode::BL,
            par_in_coded_side_data: Vec::new(),
            par_out_coded_side_data: Vec::new(),
            extradata_out: Vec::new(),
            width_out: 0,
            height_out: 0,
            nal_length_size: 0,
            out_nal_length_size: 0,
        }
    }

    /// `mode` option (`mode::*`, default `bl`).
    #[must_use]
    pub fn mode(mut self, value: i32) -> Self {
        self.mode = value;
        self
    }

    /// `par_in.coded_side_data` (AVCodecParameters has no such field), as
    /// `(AVPacketSideDataType, bytes)` pairs.
    #[must_use]
    pub fn coded_side_data(mut self, value: Vec<(i32, Vec<u8>)>) -> Self {
        self.par_in_coded_side_data = value;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `AVBSFContext.par_out.width` after `init`.
    #[must_use]
    pub fn width_out(&self) -> i32 {
        self.width_out
    }

    /// `AVBSFContext.par_out.height` after `init`.
    #[must_use]
    pub fn height_out(&self) -> i32 {
        self.height_out
    }

    /// `AVBSFContext.par_out.coded_side_data` after `init`.
    #[must_use]
    pub fn coded_side_data_out(&self) -> &[(i32, Vec<u8>)] {
        &self.par_out_coded_side_data
    }

    /// `nal_is_kept`: returns `(payload offset, payload size)` when kept.
    fn nal_is_kept(&self, nal: &DoviNal) -> Option<(usize, usize)> {
        let keep_el = self.mode == mode::EL || self.mode == mode::EL_RPU;
        let keep_bl = self.mode == mode::BL || self.mode == mode::BL_RPU;
        let keep_rpu = self.mode == mode::BL_RPU || self.mode == mode::EL_RPU;

        match nal.type_ {
            HEVC_NAL_UNSPEC63 => {
                // EL: keep only when extracting EL, strip the two-byte outer
                // NAL header.
                if !keep_el || nal.raw_size <= 2 {
                    return None;
                }
                Some((nal.raw_start + 2, nal.raw_size - 2))
            }
            HEVC_NAL_UNSPEC62 => {
                // RPU: kept verbatim only when the mode opted in.
                if !keep_rpu {
                    return None;
                }
                Some((nal.raw_start, nal.raw_size))
            }
            _ => {
                // Anything else is a base-layer NAL.
                if !keep_bl {
                    return None;
                }
                Some((nal.raw_start, nal.raw_size))
            }
        }
    }
}

impl BitstreamFilter for DoviSplitBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_HEVC {
            return Err(averror(22)); // AVERROR(EINVAL)
        }

        let keep_bl = self.mode == mode::BL || self.mode == mode::BL_RPU;
        let keep_el = self.mode == mode::EL || self.mode == mode::EL_RPU;
        let keep_rpu = self.mode == mode::BL_RPU || self.mode == mode::EL_RPU;

        // The bsf framework copies par_in into par_out.
        self.par_out_coded_side_data = self.par_in_coded_side_data.clone();
        self.extradata_out.clone_from(&par.extradata);
        self.width_out = par.width;
        self.height_out = par.height;

        // Profile 7 is currently the only supported variant with EL; default
        // to it in case there is no DOVI config.
        let mut dv_profile: u8 = 7;

        for (ty, data) in &mut self.par_out_coded_side_data {
            if *ty != AV_PKT_DATA_DOVI_CONF {
                continue;
            }
            if data.len() < DOVI_CONF_SIZE {
                // C reads a full record from the side data; the demuxer
                // always provides DOVI_CONF_SIZE bytes.  Zero-fill a short
                // record instead of reading out of bounds.
                data.resize(DOVI_CONF_SIZE, 0);
            }
            data[dovi_conf::BL_PRESENT_FLAG] &= u8::from(keep_bl);
            data[dovi_conf::EL_PRESENT_FLAG] &= u8::from(keep_el);
            data[dovi_conf::RPU_PRESENT_FLAG] &= u8::from(keep_rpu);
            dv_profile = data[dovi_conf::DV_PROFILE];
            break;
        }

        if keep_el {
            let hevc_conf = self
                .par_out_coded_side_data
                .iter()
                .find(|(t, _)| *t == AV_PKT_DATA_HEVC_CONF)
                .map(|(_, d)| d.clone());
            if let Some(sd) = hevc_conf {
                if sd.len() >= 23 {
                    // par_out.extradata = HEVC_CONF (av_mallocz'ed copy)
                    self.extradata_out = sd;
                }
            }

            // DV profile to EL size ratio.
            let mut div = if usize::from(dv_profile) < EL_DIV.len() {
                EL_DIV[usize::from(dv_profile)]
            } else {
                0
            };

            // P7: EL is 1:1 for FHD BL.
            if dv_profile == 7 && par.width <= 1920 {
                div = 1;
            }
            if div > 1 {
                self.width_out = par.width / i32::from(div);
                self.height_out = par.height / i32::from(div);
            }
        }

        // Drop AV_PKT_DATA_HEVC_CONF: it is no longer valid on output (it is
        // set as extradata for EL).
        crate::remove_side_data_typed(&mut self.par_out_coded_side_data, AV_PKT_DATA_HEVC_CONF);

        self.nal_length_size = hvcc_nal_length_size(&par.extradata);
        self.out_nal_length_size = hvcc_nal_length_size(&self.extradata_out);

        Ok(())
    }

    #[allow(clippy::cast_possible_truncation)]
    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        let nals = h2645_packet_split_hevc(data, self.nal_length_size)?;

        let prefix_size = if self.out_nal_length_size != 0 {
            self.out_nal_length_size
        } else {
            4
        };

        let mut out_size = 0usize;
        let mut kept_count = 0usize;
        let mut kept: Vec<(usize, usize)> = Vec::new();
        for nal in &nals {
            let Some((off, size)) = self.nal_is_kept(nal) else {
                continue;
            };
            if self.out_nal_length_size != 0
                && self.out_nal_length_size < 4
                && size >= 1usize << (8 * self.out_nal_length_size)
            {
                // "NAL unit size %d does not fit in %d bytes"
                return Err(AVERROR_INVALIDDATA);
            }
            out_size += prefix_size + size;
            kept_count += 1;
            kept.push((off, size));
        }

        if kept_count == 0 {
            return Err(-11); // AVERROR(EAGAIN)
        }

        let mut out = Vec::with_capacity(out_size);
        for (off, size) in kept {
            match self.out_nal_length_size {
                0 => out.extend_from_slice(&[0, 0, 0, 1]), // AV_WB32(dst, 1)
                1 => out.push(size as u8),
                2 => out.extend_from_slice(&(size as u16).to_be_bytes()),
                3 => out.extend_from_slice(&(size as u32).to_be_bytes()[1..]),
                _ => out.extend_from_slice(&(size as u32).to_be_bytes()),
            }
            out.extend_from_slice(&data[off..off + size]);
        }

        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "dovi_split"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264};

    fn init_hevc(bsf: &mut DoviSplitBsf) {
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC))
            .unwrap();
    }

    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        let mut v = Vec::new();
        for n in nals {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.extend_from_slice(n);
        }
        v
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = DoviSplitBsf::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        assert_eq!(bsf.init(&par), Err(averror(22)));
    }

    #[test]
    fn mode_bl_keeps_base_layer_only() {
        let bl = [0x02u8, 0x01, 0xAA]; // HEVC NAL type 1
        let rpu = [0x7Cu8, 0x01, 0xBB]; // type 62
        let el = [0x7Eu8, 0x01, 0xCC]; // type 63
        let input = annexb(&[&bl, &rpu, &el]);
        let mut bsf = DoviSplitBsf::new();
        init_hevc(&mut bsf);
        let out = bsf.filter(&AVPacket::new(&input)).unwrap().unwrap();
        // The raw NAL keeps one trailing zero byte of the following start
        // code (ff_h2645_extract_rbsp), exactly like C.
        let mut expected = vec![0, 0, 0, 1];
        expected.extend_from_slice(&[0x02, 0x01, 0xAA, 0x00]);
        assert_eq!(out.data(), expected.as_slice());
    }

    #[test]
    fn mode_el_rpu_strips_el_header_and_keeps_rpu() {
        let rpu = [0x7Cu8, 0x01, 0xBB];
        let el = [0x7Eu8, 0x01, 0xCC, 0xDD];
        let input = annexb(&[&[0x02u8, 0x01, 0xAA], &rpu, &el]);
        let mut bsf = DoviSplitBsf::new().mode(mode::EL_RPU);
        init_hevc(&mut bsf);
        let out = bsf.filter(&AVPacket::new(&input)).unwrap().unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(&[0x7C, 0x01, 0xBB, 0x00]); // trailing zero kept
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(&[0xCC, 0xDD]);
        assert_eq!(out.data(), expected.as_slice());
    }

    #[test]
    fn no_kept_nal_returns_eagain() {
        let input = annexb(&[&[0x02u8, 0x01, 0xAA]]);
        let mut bsf = DoviSplitBsf::new().mode(mode::EL);
        init_hevc(&mut bsf);
        assert_eq!(bsf.filter(&AVPacket::new(&input)).err(), Some(-11));
    }

    #[test]
    fn el_mode_halves_par_out_dimensions() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
        par.width = 3840;
        par.height = 2160;
        let mut bsf = DoviSplitBsf::new().mode(mode::EL);
        bsf.init(&par).unwrap();
        assert_eq!(bsf.width_out(), 1920);
        assert_eq!(bsf.height_out(), 1080);
    }

    #[test]
    fn dovi_conf_flags_are_masked() {
        let mut conf = [0u8; DOVI_CONF_SIZE];
        conf[dovi_conf::DV_PROFILE] = 7;
        conf[dovi_conf::BL_PRESENT_FLAG] = 1;
        conf[dovi_conf::EL_PRESENT_FLAG] = 1;
        conf[dovi_conf::RPU_PRESENT_FLAG] = 1;
        let mut bsf = DoviSplitBsf::new()
            .mode(mode::EL)
            .coded_side_data(vec![(AV_PKT_DATA_DOVI_CONF, conf.to_vec())]);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC);
        par.width = 1920;
        par.height = 1080;
        bsf.init(&par).unwrap();
        let out = &bsf.coded_side_data_out()[0].1;
        assert_eq!(out[dovi_conf::BL_PRESENT_FLAG], 0);
        assert_eq!(out[dovi_conf::EL_PRESENT_FLAG], 1);
        assert_eq!(out[dovi_conf::RPU_PRESENT_FLAG], 0);
    }
}
