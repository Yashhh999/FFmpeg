//! `h264_redundant_pps` bitstream filter
//! (`libavcodec/bsf/h264_redundant_pps.c`, release/9.1).
//!
//! The C filter is a thin `CBSBSFType` on top of the generic CBS bitstream
//! filter pipeline (`cbs_bsf.c`): every access unit is read into a
//! `CodedBitstreamFragment`, `h264_redundant_pps_update_fragment` rewrites the
//! PPS units and, when needed, the slice headers, and the fragment is written
//! back out.
//!
//! * Every PPS is normalised: `pic_init_qp_minus26` becomes
//!   `NEW_GLOBAL_PIC_INIT_QP - 26` (= 0) and `weighted_pred_flag` is set to 1.
//! * Every slice header is adjusted: `slice_qp_delta += pps.pic_init_qp_minus26`
//!   (the same offset in reverse, so the decoded QP is unchanged).
//!
//! Exactly like C, two separate CBS contexts are kept: the *input* context
//! (used while parsing, and by the slice fixup) still holds the PPS values as
//! they were read, while the *output* context (used while writing) holds the
//! modified PPS values after each PPS unit is serialised.  This difference is
//! observable: a P slice whose PPS had `weighted_pred_flag == 0` is parsed
//! without a `pred_weight_table()` but is written with one (all flags zero),
//! exactly as the C filter does.
//!
//! Ported from `cbs_h264.c` / `cbs_h264_syntax_template.c` /
//! `cbs_h2645.c` / `h2645_parse.c`: the H.264 unit types the C CBS handles
//! (SPS, PPS, slices, AUD, SEI, filler, SPS extension, end of sequence /
//! stream), the AVCC extradata path, `AV_PKT_DATA_NEW_EXTRADATA` side data
//! handling and the Annex B assembly.
//!
//! Documented limits: SEI messages are decomposed only for the types the
//! local H.264 CBS models (other payloads are carried verbatim and
//! re-serialised identically for valid input), and the `data_bit_padding`
//! bookkeeping of `ff_cbs_h2645_assemble_fragment` is not propagated to the
//! packet (the byte padding is part of the assembled NAL data, exactly like
//! C).

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::filter_units::{
    NalUnit, h2645_assemble_fragment, h2645_packet_split, split_avcc_extradata,
};
use crate::h264_cbs::{
    CbsReader, CbsWriter, H264_NAL_AUD, H264_NAL_AUXILIARY_SLICE, H264_NAL_FILLER_DATA,
    H264_NAL_IDR_SLICE, H264_NAL_PPS, H264_NAL_SEI, H264_NAL_SLICE, H264_NAL_SPS, H264RawAud,
    H264RawFiller, H264RawNalUnitHeader, H264RawPps, H264RawSei, H264RawSliceHeader, H264RawSps,
    read_aud, read_filler, read_nal_unit_header, read_pps, read_sei, read_slice_header, read_sps,
    write_aud, write_filler, write_nal_unit_header, write_pps, write_sei, write_slice_header,
    write_sps,
};
use crate::{AV_PKT_DATA_NEW_EXTRADATA, get_side_data, packet_with_data};

/// `H264_MAX_SPS_COUNT` (libavcodec/h264.h).
const H264_MAX_SPS_COUNT: usize = 32;
/// `H264_MAX_PPS_COUNT` (libavcodec/h264.h).
const H264_MAX_PPS_COUNT: usize = 256;
/// `H264_NAL_END_SEQUENCE` / `H264_NAL_END_STREAM` / `H264_NAL_SPS_EXT`.
const H264_NAL_END_SEQUENCE: u32 = 10;
const H264_NAL_END_STREAM: u32 = 11;
const H264_NAL_SPS_EXT: u32 = 13;

/// `NEW_GLOBAL_PIC_INIT_QP` (h264_redundant_pps.c).
const NEW_GLOBAL_PIC_INIT_QP: i32 = 26;

/// `AVERROR(ENOSYS)`.
fn enosys() -> i32 {
    averror(38)
}

// ---------------------------------------------------------------------------
// Fragment content model
// ---------------------------------------------------------------------------

/// `H264RawSPSExtension` (libavcodec/cbs_h264.h).
#[derive(Clone, Debug, Default)]
struct H264RawSpsExtension {
    nal_unit_header: H264RawNalUnitHeader,
    seq_parameter_set_id: u8,
    aux_format_idc: u8,
    bit_depth_aux_minus8: u8,
    alpha_incr_flag: u8,
    alpha_opaque_value: u32,
    alpha_transparent_value: u32,
    additional_extension_flag: u8,
}

/// `H264RawSlice`: parsed header plus the remaining slice data.
#[derive(Clone, Debug)]
struct H264RawSlice {
    header: H264RawSliceHeader,
    /// Bytes of the unit starting at `data_bit_start / 8`.
    data: Vec<u8>,
    data_bit_start: usize,
}

/// Parsed content of one NAL unit.
#[derive(Clone, Debug)]
enum UnitContent {
    Sps(Box<H264RawSps>),
    Pps(Box<H264RawPps>),
    Slice(Box<H264RawSlice>),
    Sei(Box<H264RawSei>),
    Aud(H264RawAud),
    Filler(H264RawFiller),
    SpsExt(Box<H264RawSpsExtension>),
    EndOfSequence(H264RawNalUnitHeader),
    EndOfStream(H264RawNalUnitHeader),
}

/// One `CodedBitstreamUnit`.
#[derive(Clone, Debug)]
struct CbsUnit {
    type_: u32,
    content: UnitContent,
}

/// One `CodedBitstreamFragment`.
#[derive(Clone, Debug, Default)]
struct Fragment {
    units: Vec<CbsUnit>,
}

// ---------------------------------------------------------------------------
// CBS context (one per direction, exactly like ctx->input / ctx->output)
// ---------------------------------------------------------------------------

/// `CodedBitstreamH264Context` (the subset used by this filter).
#[derive(Clone, Debug)]
struct H264CbsContext {
    sps: Vec<Option<H264RawSps>>,
    pps: Vec<Option<H264RawPps>>,
    last_slice_nal_unit_type: u32,
    mp4: bool,
    nal_length_size: usize,
}

impl H264CbsContext {
    fn new() -> Self {
        Self {
            sps: vec![None; H264_MAX_SPS_COUNT],
            pps: vec![None; H264_MAX_PPS_COUNT],
            last_slice_nal_unit_type: 0,
            mp4: false,
            nal_length_size: 0,
        }
    }

    /// `cbs_h264_flush`.
    fn flush(&mut self) {
        for s in &mut self.sps {
            *s = None;
        }
        for p in &mut self.pps {
            *p = None;
        }
        self.last_slice_nal_unit_type = 0;
    }

    fn sps_list(&self) -> &[Option<H264RawSps>] {
        &self.sps
    }
}

// ---------------------------------------------------------------------------
// Unit read / write
// ---------------------------------------------------------------------------

fn read_sps_extension(r: &mut CbsReader) -> Result<H264RawSpsExtension, i32> {
    let mut c = H264RawSpsExtension::default();
    read_nal_unit_header(r, &mut c.nal_unit_header, 1 << H264_NAL_SPS_EXT)?;
    c.seq_parameter_set_id = r.ue(0, 31)? as u8;
    c.aux_format_idc = r.ue(0, 3)? as u8;
    if c.aux_format_idc != 0 {
        c.bit_depth_aux_minus8 = r.ue(0, 4)? as u8;
        c.alpha_incr_flag = r.flag()?;
        let bits = i32::from(c.bit_depth_aux_minus8) + 9;
        c.alpha_opaque_value = r.ub(bits)?;
        c.alpha_transparent_value = r.ub(bits)?;
    }
    c.additional_extension_flag = r.flag()?;
    crate::h264_cbs::read_rbsp_trailing_bits(r)?;
    Ok(c)
}

fn write_sps_extension(w: &mut CbsWriter, c: &H264RawSpsExtension) -> Result<(), i32> {
    write_nal_unit_header(w, &c.nal_unit_header)?;
    w.ue(u32::from(c.seq_parameter_set_id), 0, 31)?;
    w.ue(u32::from(c.aux_format_idc), 0, 3)?;
    if c.aux_format_idc != 0 {
        w.ue(u32::from(c.bit_depth_aux_minus8), 0, 4)?;
        w.flag(c.alpha_incr_flag)?;
        let bits = i32::from(c.bit_depth_aux_minus8) + 9;
        w.ub(bits, c.alpha_opaque_value)?;
        w.ub(bits, c.alpha_transparent_value)?;
    }
    w.flag(c.additional_extension_flag)?;
    crate::h264_cbs::write_rbsp_trailing_bits(w)
}

/// `cbs_h264_read_nal_unit` (libavcodec/cbs_h264.c).
fn read_unit(
    ctx: &mut H264CbsContext,
    type_: u32,
    data: &[u8],
    sei_count: &mut u32,
) -> Result<UnitContent, i32> {
    let mut r = CbsReader::new(data);
    let content = match type_ {
        H264_NAL_SPS => {
            let sps = read_sps(&mut r)?;
            ctx.sps[sps.seq_parameter_set_id as usize] = Some(sps.clone());
            UnitContent::Sps(Box::new(sps))
        }
        H264_NAL_SPS_EXT => UnitContent::SpsExt(Box::new(read_sps_extension(&mut r)?)),
        H264_NAL_PPS => {
            let pps = read_pps(&mut r, ctx.sps_list())?;
            ctx.pps[pps.pic_parameter_set_id as usize] = Some(pps.clone());
            UnitContent::Pps(Box::new(pps))
        }
        H264_NAL_SLICE | H264_NAL_IDR_SLICE | H264_NAL_AUXILIARY_SLICE => {
            let H264CbsContext {
                sps,
                pps,
                last_slice_nal_unit_type,
                ..
            } = ctx;
            let header = read_slice_header(&mut r, sps, pps, last_slice_nal_unit_type)?;
            if !r.more_rbsp_data() {
                return Err(AVERROR_INVALIDDATA);
            }
            let pos = r.position() as usize;
            let data_size = data.len() - pos / 8;
            UnitContent::Slice(Box::new(H264RawSlice {
                header,
                data: data[pos / 8..pos / 8 + data_size].to_vec(),
                data_bit_start: pos % 8,
            }))
        }
        H264_NAL_AUD => UnitContent::Aud(read_aud(&mut r)?),
        H264_NAL_SEI => UnitContent::Sei(Box::new(read_sei(&mut r, sei_count)?)),
        H264_NAL_FILLER_DATA => UnitContent::Filler(read_filler(&mut r)?),
        H264_NAL_END_SEQUENCE => {
            let mut h = H264RawNalUnitHeader::default();
            read_nal_unit_header(&mut r, &mut h, 1 << H264_NAL_END_SEQUENCE)?;
            UnitContent::EndOfSequence(h)
        }
        H264_NAL_END_STREAM => {
            let mut h = H264RawNalUnitHeader::default();
            read_nal_unit_header(&mut r, &mut h, 1 << H264_NAL_END_STREAM)?;
            UnitContent::EndOfStream(h)
        }
        _ => return Err(enosys()),
    };
    Ok(content)
}

/// `ff_cbs_h2645_write_slice_data` (libavcodec/cbs_h2645.c).
fn write_slice_data(
    w: &mut CbsWriter,
    data: &[u8],
    data_size: usize,
    data_bit_start: usize,
) -> Result<(), i32> {
    // av_assert0(data_bit_start >= 0 && data_size > data_bit_start / 8);
    if data_size <= data_bit_start / 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let byte = |pos: usize| data.get(pos).copied().unwrap_or(0);
    let mut rest = data_size - (data_bit_start + 7) / 8;
    let mut pos = data_bit_start / 8;

    // put_bits_left(pbc) is unbounded for the growable Rust writer.
    let mut stop_one_bit = false;
    if rest == 0 {
        stop_one_bit = true;
    } else {
        if data_bit_start % 8 != 0 {
            let n = 8 - data_bit_start % 8;
            w.pb.put_bits(n as i32, u64::from(byte(pos) & max_uint_bits(n)));
            pos += 1;
        }
        if w.put_bits_count() % 8 == 0 {
            w.pb.flush_put_bits();
            let src: Vec<u8> = (pos..pos + rest).map(byte).collect();
            // put_bytes_at_ptr models memcpy + skip_put_bytes.
            w.pb.put_bytes_at_ptr(&src);
            return Ok(());
        }
        while rest > 4 {
            w.pb.put_bits32(crate::rb32(&data[pos..]));
            rest -= 4;
            pos += 4;
        }
        while rest > 1 {
            w.pb.put_bits(8, u64::from(byte(pos)));
            rest -= 1;
            pos += 1;
        }
    }

    // rbsp_stop_one_bit:
    let first = byte(pos);
    let temp = if !stop_one_bit {
        first
    } else {
        first & max_uint_bits(8 - data_bit_start % 8)
    };
    if temp == 0 {
        // C: av_assert0(temp);
        return Err(AVERROR_INVALIDDATA);
    }
    let i = first.trailing_zeros();
    let temp = temp >> i;
    let i = if !stop_one_bit {
        8 - i
    } else {
        8 - i - (data_bit_start % 8) as u32
    };
    w.pb.put_bits(i as i32, u64::from(temp));
    if w.put_bits_count() % 8 != 0 {
        let pad = 8 - w.put_bits_count() % 8;
        w.pb.put_bits(pad, 0);
    }
    Ok(())
}

/// `MAX_UINT_BITS(width)`.
fn max_uint_bits(width: usize) -> u8 {
    if width >= 8 {
        0xff
    } else {
        ((1u16 << width) - 1) as u8
    }
}

/// `cbs_h264_write_nal_unit` (libavcodec/cbs_h264.c).
fn write_unit(ctx: &mut H264CbsContext, unit: &CbsUnit) -> Result<Vec<u8>, i32> {
    let mut w = CbsWriter::new();
    match &unit.content {
        UnitContent::Sps(sps) => {
            write_sps(&mut w, sps)?;
            ctx.sps[sps.seq_parameter_set_id as usize] = Some((**sps).clone());
        }
        UnitContent::SpsExt(ext) => write_sps_extension(&mut w, ext)?,
        UnitContent::Pps(pps) => {
            write_pps(&mut w, pps, ctx.sps_list())?;
            ctx.pps[pps.pic_parameter_set_id as usize] = Some((**pps).clone());
        }
        UnitContent::Slice(slice) => {
            let H264CbsContext {
                sps,
                pps,
                last_slice_nal_unit_type,
                ..
            } = ctx;
            write_slice_header(&mut w, sps, pps, &slice.header, last_slice_nal_unit_type)?;
            write_slice_data(&mut w, &slice.data, slice.data.len(), slice.data_bit_start)?;
        }
        UnitContent::Aud(aud) => write_aud(&mut w, aud)?,
        UnitContent::Sei(sei) => write_sei(&mut w, &mut sei.clone())?,
        UnitContent::Filler(filler) => write_filler(&mut w, filler)?,
        UnitContent::EndOfSequence(h) => write_nal_unit_header(&mut w, h)?,
        UnitContent::EndOfStream(h) => write_nal_unit_header(&mut w, h)?,
    }
    Ok(w.into_bytes())
}

// ---------------------------------------------------------------------------
// Fragment read / write
// ---------------------------------------------------------------------------

impl H264CbsContext {
    /// `ff_cbs_read_packet` / `ff_cbs_read_extradata` (`cbs.c` +
    /// `cbs_h264_split_fragment` + `cbs_read_fragment_content`).
    fn read_fragment(&mut self, data: &[u8], header: bool) -> Result<Fragment, i32> {
        if data.is_empty() {
            return Ok(Fragment::default());
        }
        let nals = if header && data[0] != 0 {
            // AVCC header.
            self.mp4 = true;
            let mut nls = 0usize;
            let units = split_avcc_extradata(data, &mut nls)?;
            self.nal_length_size = nls;
            units
        } else {
            // Annex B, or later MP4 with already-known parameters.
            h2645_packet_split(data, self.nal_length_size, self.mp4)?
        };

        let mut units = Vec::with_capacity(nals.len());
        let mut sei_count = 0u32;
        for nal in nals {
            let content = read_unit(self, nal.type_, &nal.data, &mut sei_count)?;
            units.push(CbsUnit {
                type_: nal.type_,
                content,
            });
        }
        Ok(Fragment { units })
    }

    /// `ff_cbs_write_packet` / `ff_cbs_write_extradata`
    /// (`cbs_h264_write_nal_unit` + `ff_cbs_h2645_assemble_fragment`).
    fn write_fragment(&mut self, frag: &Fragment) -> Result<Vec<u8>, i32> {
        let mut nals = Vec::with_capacity(frag.units.len());
        for unit in &frag.units {
            let data = write_unit(self, unit)?;
            let ref_idc = data.first().map_or(0, |b| (b >> 5) & 3);
            nals.push(NalUnit {
                type_: unit.type_,
                ref_idc,
                data,
            });
        }
        Ok(h2645_assemble_fragment(&nals))
    }
}

// ---------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------

/// The `h264_redundant_pps` bitstream filter.
#[derive(Clone, Debug)]
pub struct H264RedundantPpsBsf {
    input: H264CbsContext,
    output: H264CbsContext,
    extradata_out: Vec<u8>,
}

impl Default for H264RedundantPpsBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl H264RedundantPpsBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            input: H264CbsContext::new(),
            output: H264CbsContext::new(),
            extradata_out: Vec::new(),
        }
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `h264_redundant_pps_update_fragment`.
    fn update_fragment(&mut self, frag: &mut Fragment) {
        for i in 0..frag.units.len() {
            if frag.units[i].type_ == H264_NAL_PPS {
                if let UnitContent::Pps(pps) = &mut frag.units[i].content {
                    // Overwrite pic_init_qp with the global value.
                    pps.pic_init_qp_minus26 = (NEW_GLOBAL_PIC_INIT_QP - 26) as i8;
                    // Some PPSs have this set, so it must be set in all of them.
                    pps.weighted_pred_flag = 1;
                }
            }
            if frag.units[i].type_ == H264_NAL_SLICE || frag.units[i].type_ == H264_NAL_IDR_SLICE {
                if let UnitContent::Slice(slice) = &mut frag.units[i].content {
                    // The input context still holds the PPS as read (the C
                    // fixup runs on a writable copy, not the context entry).
                    let pps = self
                        .input
                        .pps
                        .get(slice.header.pic_parameter_set_id as usize)
                        .and_then(Option::as_ref);
                    if let Some(pps) = pps {
                        slice.header.slice_qp_delta = slice.header.slice_qp_delta.wrapping_add(
                            pps.pic_init_qp_minus26
                                .wrapping_sub((NEW_GLOBAL_PIC_INIT_QP - 26) as i8),
                        );
                    }
                }
            }
        }
    }

    /// `cbs_bsf_update_side_data` + the packet path of
    /// `ff_cbs_bsf_generic_filter`.
    fn filter_packet(&mut self, packet: &AVPacket) -> Result<AVPacket, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data
        if let Some(sd) = get_side_data(&pkt, AV_PKT_DATA_NEW_EXTRADATA) {
            let sd = sd.to_vec();
            let mut frag = self.input.read_fragment(&sd, true)?;
            self.update_fragment(&mut frag);
            let out = self.output.write_fragment(&frag)?;
            match pkt
                .side_data
                .iter_mut()
                .find(|(t, _)| *t == AV_PKT_DATA_NEW_EXTRADATA)
            {
                Some((_, d)) => *d = out,
                None => pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, out)),
            }
        }

        let mut frag = self.input.read_fragment(pkt.data(), false)?;
        if frag.units.is_empty() {
            // "No NAL unit found in packet."
            return Err(AVERROR_INVALIDDATA);
        }
        self.update_fragment(&mut frag);
        let out = self.output.write_fragment(&frag)?;
        Ok(packet_with_data(&pkt, out))
    }
}

impl BitstreamFilter for H264RedundantPpsBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !par.extradata.is_empty() {
            let mut frag = self.input.read_fragment(&par.extradata, true)?;
            self.update_fragment(&mut frag);
            self.extradata_out = self.output.write_fragment(&frag)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.filter_packet(packet).map(Some)
    }

    fn flush(&mut self) {
        // av_bsf_flush() -> cbs_bsf flush: both CBS contexts are flushed.
        self.input.flush();
        self.output.flush();
    }

    fn name(&self) -> &'static str {
        "h264_redundant_pps"
    }
}
